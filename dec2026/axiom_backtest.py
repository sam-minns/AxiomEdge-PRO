#!/usr/bin/env python3
"""axiom_backtest.py - V210 Updated Multi-Symbol Backtester, PerformanceAnalyzer, Regime & Macro."""

import json
import math
import os
import random
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from axiom_config import ConfigModel, logger
from axiom_models import GeneticProgrammer, TrainedBundle


class Backtester:
    def __init__(self, config: ConfigModel):
        self.config = config
        self.use_tp_ladder = bool(self.config.USE_TP_LADDER)
        if self.use_tp_ladder:
            if len(self.config.TP_LADDER_LEVELS_PCT) != len(self.config.TP_LADDER_RISK_MULTIPLIERS) or not np.isclose(sum(self.config.TP_LADDER_LEVELS_PCT), 1.0):
                logger.warning("TP Ladder config invalid; disabling TP Ladder.")
                self.use_tp_ladder = False

    def _get_tiered_risk_params(self, equity: float) -> Tuple[float, int]:
        for tier_cap in sorted(self.config.TIERED_RISK_CONFIG.keys()):
            if equity <= tier_cap:
                prof = self.config.TIERED_RISK_CONFIG[tier_cap].get(self.config.RISK_PROFILE, self.config.TIERED_RISK_CONFIG[tier_cap]["Medium"])
                return float(prof["risk_pct"]), int(prof["pairs"])
        highest = self.config.TIERED_RISK_CONFIG[max(self.config.TIERED_RISK_CONFIG.keys())]
        prof = highest.get(self.config.RISK_PROFILE, highest["Medium"])
        return float(prof["risk_pct"]), int(prof["pairs"])

    def _unit_value_usd(self, symbol: str, price: float) -> float:
        sym = symbol.upper()
        if "XAU" in sym or "GOLD" in sym:
            return 100.0
        if any(idx in sym for idx in ("US30", "NDX100", "NAS100", "SP500", "GER40", "UK100")):
            return 1.0
        if sym.endswith("JPY"):
            return self.config.CONTRACT_SIZE / max(price, 1e-6)
        return self.config.CONTRACT_SIZE

    def _calculate_realistic_costs(self, candle: Dict, on_exit: bool = False) -> Tuple[float, float]:
        symbol = candle["Symbol"]
        base_sym = re.sub(r"[^A-Z0-9]", "", symbol.upper().split("_")[0])
        is_idx_or_metal = any(k in base_sym for k in ("US30", "NDX100", "NAS100", "SP500", "XAU"))
        point_size = 0.01 if (is_idx_or_metal or "JPY" in base_sym) else 0.0001

        spread_cost = 0.0
        if not on_exit:
            spread_info = self.config.SPREAD_CONFIG.get(symbol) or self.config.SPREAD_CONFIG.get(base_sym) or self.config.SPREAD_CONFIG["default"]
            vol_rank = float(candle.get("market_volatility_index", 0.5))
            spread_pips = spread_info["volatile_pips"] if vol_rank > 0.8 else spread_info["normal_pips"]
            spread_cost = spread_pips * point_size

        slip_cost = 0.0
        if self.config.USE_VARIABLE_SLIPPAGE:
            atr = float(candle.get("ATR", 0.0) or 0.0)
            vol_rank = float(candle.get("market_volatility_index", 0.5))
            slip_cost = atr * vol_rank * random.uniform(0.05, 0.35 if on_exit else 0.25) * self.config.SLIPPAGE_VOLATILITY_FACTOR

        return spread_cost, slip_cost

    def _calculate_latency_cost(self, prev_ts: pd.Timestamp, cur_ts: pd.Timestamp, atr: float) -> float:
        if not self.config.SIMULATE_LATENCY or pd.isna(atr) or atr <= 0:
            return 0.0
        bar_sec = (pd.Timestamp(cur_ts) - pd.Timestamp(prev_ts)).total_seconds()
        if bar_sec <= 0:
            return 0.0
        delay_sec = random.uniform(50, self.config.EXECUTION_LATENCY_MS) / 1000.0
        return atr * (delay_sec / bar_sec)

    def run_backtest_chunk(
        self,
        df_chunk_in: pd.DataFrame,
        bundle: TrainedBundle,
        confidence_threshold: Optional[float],
        initial_equity: float,
        run_peak_equity: float,
        trade_lockout_until: Optional[pd.Timestamp] = None,
    ) -> Tuple[pd.DataFrame, pd.Series, bool, Optional[Dict], Dict]:
        if df_chunk_in.empty or "primary" not in bundle.pipelines:
            return pd.DataFrame(), pd.Series([initial_equity]), False, None, {}

        df = df_chunk_in.sort_index().copy()
        for col in bundle.feature_list:
            if col not in df.columns:
                df[col] = 0.0

        # Batch inference once before candle loop
        probs = bundle.pipelines["primary"].predict_proba(df[bundle.feature_list].fillna(0.0).to_numpy())
        if bundle.is_meta_model and bundle.gp_rules:
            df["p_meta"] = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
            l_sig = GeneticProgrammer._parse_and_eval_rule(bundle.gp_rules[0], df)
            s_sig = GeneticProgrammer._parse_and_eval_rule(bundle.gp_rules[1], df)
            df["p_long"] = np.where(l_sig & ~s_sig, df["p_meta"], 0.0)
            df["p_short"] = np.where(s_sig & ~l_sig, df["p_meta"], 0.0)
        elif probs.shape[1] == 3:
            df["p_short"], df["p_long"] = probs[:, 0], probs[:, 2]
        else:
            df["p_short"], df["p_long"] = 0.0, probs[:, 1]

        # Causal anomaly scores using training-fit IsolationForest
        if bundle.anomaly_detector is not None and bundle.anomaly_features:
            anom_df = df[bundle.anomaly_features].fillna(0.0)
            df["anomaly_score"] = bundle.anomaly_detector.predict(anom_df)
        else:
            df["anomaly_score"] = 1

        gate_th = float(confidence_threshold if confidence_threshold is not None else bundle.threshold)
        trades, equity, eq_curve = [], initial_equity, [initial_equity]
        open_pos: Dict[str, Dict] = {}
        prev_bar_by_sym: Dict[str, Dict] = {}
        chunk_peak = initial_equity
        breaker_tripped, breaker_ctx = False, None
        daily_dd: Dict[str, Dict[str, float]] = {}
        cur_day, day_start, day_peak = None, initial_equity, initial_equity

        def close_lots(pos: Dict, exit_px: float, lots_to_close: float, reason: str, ts: pd.Timestamp) -> None:
            nonlocal equity
            pnl = (exit_px - pos["entry_price"]) * pos["direction"] * lots_to_close * pos["unit_val"]
            net_pnl = pnl - self.config.COMMISSION_PER_LOT * lots_to_close * 2.0
            equity += net_pnl
            mae = abs(pos["mae_price"] - pos["entry_price"])
            mfe = abs(pos["mfe_price"] - pos["entry_price"])
            trades.append({
                "ExecTime": ts, "Symbol": pos["symbol"], "PNL": net_pnl, "Equity": equity,
                "Confidence": pos["confidence"], "Direction": pos["direction"], "ExitReason": reason,
                "MAE": round(mae, 5), "MFE": round(mfe, 5),
            })
            eq_curve.append(equity)

        for ts, ts_df in df.groupby(level=0, sort=True):
            d = pd.Timestamp(ts).date()
            if cur_day is not None and d != cur_day:
                dd_pct = ((day_peak - equity) / day_peak * 100.0) if day_peak > 0 else 0.0
                daily_dd[cur_day.isoformat()] = {"pnl": round(equity - day_start, 2), "drawdown_pct": round(dd_pct, 2)}
                day_start, day_peak = equity, equity
            cur_day = d
            day_peak, chunk_peak = max(day_peak, equity), max(chunk_peak, equity)

            if not breaker_tripped and chunk_peak > 0 and (chunk_peak - equity) / chunk_peak > self.config.MAX_DD_PER_CYCLE:
                breaker_tripped = True
                breaker_ctx = {"num_trades_before_trip": len(trades), "pnl_before_trip": equity - initial_equity}
                for sym, pos in list(open_pos.items()):
                    sub = ts_df[ts_df["Symbol"] == sym]
                    px = float(sub["Open"].iloc[0]) if not sub.empty else pos["entry_price"]
                    close_lots(pos, px, pos["remaining_lots"], "Circuit Breaker", ts)
                    del open_pos[sym]
                break

            if equity <= 0:
                break

            for row in ts_df.to_dict("records"):
                sym = row["Symbol"]
                # 1. Manage existing open position ONLY on matching Symbol
                if sym in open_pos:
                    pos = open_pos[sym]
                    pos["mfe_price"] = max(pos["mfe_price"], float(row["High"])) if pos["direction"] == 1 else min(pos["mfe_price"], float(row["Low"]))
                    pos["mae_price"] = min(pos["mae_price"], float(row["Low"])) if pos["direction"] == 1 else max(pos["mae_price"], float(row["High"]))

                    sl_hit = (pos["direction"] == 1 and row["Low"] <= pos["sl"]) or (pos["direction"] == -1 and row["High"] >= pos["sl"])
                    if sl_hit:
                        close_lots(pos, pos["sl"], pos["remaining_lots"], "Stop Loss", ts)
                        del open_pos[sym]
                    elif pos.get("ladder"):
                        for rung in pos["ladder"]:
                            if rung["hit"]:
                                continue
                            hit = (pos["direction"] == 1 and row["High"] >= rung["tp"]) or (pos["direction"] == -1 and row["Low"] <= rung["tp"])
                            if hit:
                                qty = min(rung["lots"], pos["remaining_lots"])
                                if qty > 0:
                                    close_lots(pos, rung["tp"], qty, "Take Profit", ts)
                                    pos["remaining_lots"] = round(pos["remaining_lots"] - qty, 6)
                                rung["hit"] = True
                        if pos["remaining_lots"] <= 1e-6:
                            del open_pos[sym]
                    else:
                        tp_hit = (pos["direction"] == 1 and row["High"] >= pos["tp"]) or (pos["direction"] == -1 and row["Low"] <= pos["tp"])
                        if tp_hit:
                            close_lots(pos, pos["tp"], pos["remaining_lots"], "Take Profit", ts)
                            del open_pos[sym]

                # 2. Evaluate new entry using ONLY prev_bar_by_sym[sym]
                prev = prev_bar_by_sym.get(sym)
                base_risk_pct, max_conc = self._get_tiered_risk_params(equity) if self.config.USE_TIERED_RISK else (self.config.BASE_RISK_PER_TRADE_PCT, self.config.MAX_CONCURRENT_TRADES)
                locked = bool(trade_lockout_until and pd.Timestamp(ts) < trade_lockout_until)

                if prev is not None and not breaker_tripped and not locked and sym not in open_pos and len(open_pos) < max_conc:
                    atr, vol_idx = prev["ATR"], prev["vol_idx"]
                    if prev["anomaly"] != -1 and atr > 1e-9 and (self.config.MIN_VOLATILITY_RANK <= vol_idx <= self.config.MAX_VOLATILITY_RANK):
                        spread_cost, slip_cost = self._calculate_realistic_costs(prev["candle"])
                        lat_cost = self._calculate_latency_cost(prev["ts"], ts, atr)
                        spread_atr = spread_cost / atr

                        ev_long = prev["p_long"] * bundle.tp_atr - (1.0 - prev["p_long"]) * bundle.sl_atr - spread_atr
                        ev_short = prev["p_short"] * bundle.tp_atr - (1.0 - prev["p_short"]) * bundle.sl_atr - spread_atr

                        direction, conf = 0, 0.0
                        if ev_long > bundle.min_ev_atr and prev["p_long"] >= gate_th and ev_long >= ev_short:
                            direction, conf = 1, prev["p_long"]
                        elif ev_short > bundle.min_ev_atr and prev["p_short"] >= gate_th:
                            direction, conf = -1, prev["p_short"]

                        if direction != 0:
                            sl_dist = atr * bundle.sl_atr
                            unit_val = self._unit_value_usd(sym, float(row["Open"]))
                            risk_usd = min(equity * base_risk_pct, self.config.RISK_CAP_PER_TRADE_USD)
                            lots = math.floor((risk_usd / (sl_dist * unit_val)) / self.config.LOT_STEP) * self.config.LOT_STEP
                            if lots >= self.config.MIN_LOT_SIZE:
                                margin_req = (lots * unit_val * float(row["Open"])) / self.config.LEVERAGE
                                used_margin = sum(p.get("margin_used", 0.0) for p in open_pos.values())
                                if (equity - used_margin) >= margin_req:
                                    entry_px = float(row["Open"]) + (spread_cost + slip_cost + lat_cost) * direction
                                    sl_px = entry_px - sl_dist * direction
                                    tp_px = entry_px + (atr * bundle.tp_atr) * direction
                                    ladder = []
                                    if self.use_tp_ladder:
                                        rem = lots
                                        for idx_r, (pct, mult) in enumerate(zip(self.config.TP_LADDER_LEVELS_PCT, self.config.TP_LADDER_RISK_MULTIPLIERS)):
                                            rl = rem if idx_r == len(self.config.TP_LADDER_LEVELS_PCT) - 1 else round((lots * pct) / self.config.LOT_STEP) * self.config.LOT_STEP
                                            rl = min(rl, rem)
                                            if rl > 0:
                                                ladder.append({"lots": rl, "tp": entry_px + (sl_dist * mult) * direction, "hit": False})
                                                rem = round(rem - rl, 6)
                                    open_pos[sym] = {
                                        "symbol": sym, "direction": direction, "entry_price": entry_px,
                                        "sl": sl_px, "tp": tp_px, "confidence": conf,
                                        "lot_size": round(lots, 4), "remaining_lots": round(lots, 4),
                                        "unit_val": unit_val, "margin_used": margin_req,
                                        "mfe_price": entry_px, "mae_price": entry_px, "ladder": ladder,
                                    }

                prev_bar_by_sym[sym] = {
                    "ts": ts, "ATR": float(row["ATR"]), "vol_idx": float(row.get("market_volatility_index", 0.5)),
                    "p_long": float(row["p_long"]), "p_short": float(row["p_short"]),
                    "anomaly": int(row.get("anomaly_score", 1)), "candle": row,
                }

        if cur_day is not None:
            dd_pct = ((day_peak - equity) / day_peak * 100.0) if day_peak > 0 else 0.0
            daily_dd[cur_day.isoformat()] = {"pnl": round(equity - day_start, 2), "drawdown_pct": round(dd_pct, 2)}

        return pd.DataFrame(trades), pd.Series(eq_curve), breaker_tripped, breaker_ctx, daily_dd


class PerformanceAnalyzer:
    def __init__(self, config: ConfigModel):
        self.config = config

    def generate_full_report(self, trades_df: Optional[pd.DataFrame], equity_curve: Optional[pd.Series],
                             cycle_metrics: List[Dict], aggregated_shap: Optional[pd.DataFrame] = None,
                             framework_memory: Optional[Dict] = None, aggregated_daily_dd: Optional[List[Dict]] = None,
                             last_classification_report: str = "N/A") -> Dict[str, Any]:
        logger.info("-> Stage 4: Generating Final Performance Report...")
        if equity_curve is not None and len(equity_curve) > 1:
            self.plot_equity_curve(equity_curve)
        if aggregated_shap is not None and not aggregated_shap.empty:
            self.plot_shap_summary(aggregated_shap)
        metrics = self._calculate_metrics(trades_df, equity_curve) if trades_df is not None and not trades_df.empty else {}
        self.generate_text_report(metrics, cycle_metrics, aggregated_shap, framework_memory, aggregated_daily_dd, last_classification_report)
        return metrics

    def plot_equity_curve(self, equity_curve: pd.Series) -> None:
        plt.figure(figsize=(16, 8))
        plt.plot(equity_curve.values, color="dodgerblue", linewidth=2)
        plt.title(f"{self.config.nickname or self.config.REPORT_LABEL} - Walk-Forward Equity Curve", fontsize=16, weight="bold")
        plt.xlabel("Trade Event Number", fontsize=12)
        plt.ylabel("Equity ($)", fontsize=12)
        plt.grid(True, which="both", linestyle=":")
        plt.savefig(self.config.PLOT_SAVE_PATH)
        plt.close()

    def plot_shap_summary(self, shap_summary: pd.DataFrame) -> None:
        if shap_summary.empty:
            return
        plt.figure(figsize=(12, 10))
        shap_summary.head(20).sort_values(by="SHAP_Importance").plot(kind="barh", legend=False, color="mediumseagreen")
        plt.title(f"{self.config.nickname or self.config.REPORT_LABEL} ({self.config.strategy_name}) - Feature Importance", fontsize=14, weight="bold")
        plt.xlabel("Mean |SHAP|")
        plt.tight_layout()
        plt.savefig(self.config.SHAP_PLOT_PATH)
        plt.close()

    def _calculate_metrics(self, trades_df: pd.DataFrame, equity_curve: pd.Series) -> Dict[str, Any]:
        m: Dict[str, Any] = {}
        m["initial_capital"] = self.config.INITIAL_CAPITAL
        m["ending_capital"] = float(equity_curve.iloc[-1])
        m["total_net_profit"] = m["ending_capital"] - m["initial_capital"]
        m["net_profit_pct"] = (m["total_net_profit"] / m["initial_capital"]) if m["initial_capital"] > 0 else 0.0

        returns = trades_df["PNL"] / m["initial_capital"]
        wins, losses = trades_df[trades_df["PNL"] > 0], trades_df[trades_df["PNL"] < 0]
        m["gross_profit"], m["gross_loss"] = float(wins["PNL"].sum()), float(abs(losses["PNL"].sum()))
        m["profit_factor"] = m["gross_profit"] / m["gross_loss"] if m["gross_loss"] > 0 else np.inf
        m["total_trade_events"] = len(trades_df)

        final_exits = trades_df[trades_df["ExitReason"].str.contains("Stop Loss|Take Profit|Circuit Breaker", na=False)]
        m["total_trades"] = len(final_exits)
        m["winning_trades"] = int((final_exits["PNL"] > 0).sum())
        m["losing_trades"] = int((final_exits["PNL"] < 0).sum())
        m["win_rate"] = m["winning_trades"] / m["total_trades"] if m["total_trades"] > 0 else 0.0
        m["avg_win_amount"] = float(wins["PNL"].mean()) if len(wins) else 0.0
        m["avg_loss_amount"] = float(abs(losses["PNL"].mean())) if len(losses) else 0.0

        avg_fw = float(final_exits[final_exits["PNL"] > 0]["PNL"].mean()) if m["winning_trades"] else 0.0
        avg_fl = float(abs(final_exits[final_exits["PNL"] < 0]["PNL"].mean())) if m["losing_trades"] else 0.0
        m["payoff_ratio"] = avg_fw / avg_fl if avg_fl > 0 else np.inf
        m["expected_payoff"] = (m["win_rate"] * avg_fw) - ((1.0 - m["win_rate"]) * avg_fl) if m["total_trades"] > 0 else 0.0

        run_max = equity_curve.cummax()
        dd_abs = run_max - equity_curve
        m["max_drawdown_abs"] = float(dd_abs.max()) if not dd_abs.empty else 0.0
        m["max_drawdown_pct"] = float(((dd_abs / run_max).replace([np.inf, -np.inf], 0).max()) * 100.0)

        exec_times = pd.to_datetime(trades_df["ExecTime"]).dt.tz_localize(None)
        years = max(((exec_times.max() - exec_times.min()).days / 365.25) if not trades_df.empty else 1.0, 1.0 / 365.25)
        m["cagr"] = (((m["ending_capital"] / m["initial_capital"]) ** (1.0 / years)) - 1.0) if m["ending_capital"] > 0 else -1.0

        pnl_std = float(returns.std())
        m["sharpe_ratio"] = float((returns.mean() / pnl_std) * np.sqrt(252 * 24 * 4)) if pnl_std > 0 else 0.0
        ds = float(returns[returns < 0].std())
        m["sortino_ratio"] = float((returns.mean() / ds) * np.sqrt(252 * 24 * 4)) if ds > 0 else np.inf
        m["calmar_ratio"] = float(m["cagr"] / (m["max_drawdown_pct"] / 100.0)) if m["max_drawdown_pct"] > 0 else np.inf
        m["mar_ratio"] = m["calmar_ratio"]
        m["recovery_factor"] = m["total_net_profit"] / m["max_drawdown_abs"] if m["max_drawdown_abs"] > 0 else np.inf

        ps = final_exits["PNL"]
        m["longest_win_streak"] = int((ps > 0).astype(int).groupby((ps <= 0).cumsum()).cumsum().max()) if not ps.empty else 0
        m["longest_loss_streak"] = int((ps < 0).astype(int).groupby((ps >= 0).cumsum()).cumsum().max()) if not ps.empty else 0
        return m

    def _get_comparison_block(self, metrics: Dict, memory: Dict, ledger: Dict, width: int) -> str:
        champ = memory.get("champion_config")
        runs = memory.get("historical_runs", [])
        prev = runs[-1] if runs else None

        def gval(src, k, pct=False):
            if not src: return "N/A"
            v = src.get(k) if k in src else src.get("final_metrics", {}).get(k)
            if not isinstance(v, (int, float)) or not np.isfinite(v): return "N/A"
            return f"{v:.2f}%" if pct else f"{v:.2f}"

        def ginfo(src, k):
            if not src: return "N/A"
            return str(getattr(src, k, "N/A") if hasattr(src, k) else src.get(k, "N/A"))

        def gnick(src):
            if not src: return "N/A"
            ver = ginfo(src, "REPORT_LABEL" if hasattr(src, "REPORT_LABEL") else "script_version")
            return str(ledger.get(ver, getattr(src, "nickname", src.get("nickname", "N/A")) if isinstance(src, dict) or hasattr(src, "nickname") else "N/A"))

        cw = (width - 5) // 4
        hdr = f"| {'Metric'.ljust(cw - 1)}|{'Current Run'.center(cw)}|{'Previous Run'.center(cw)}|{'All-Time Champion'.center(cw)}|"
        sep = f"+{'-' * cw}+{'-' * cw}+{'-' * cw}+{'-' * cw}+"
        rows = [
            f"| {'Run Nickname'.ljust(cw - 1)}|{gnick(self.config).center(cw)}|{gnick(prev).center(cw)}|{gnick(champ).center(cw)}|",
            f"| {'Strategy'.ljust(cw - 1)}|{ginfo(self.config, 'strategy_name').center(cw)}|{ginfo(prev, 'strategy_name').center(cw)}|{ginfo(champ, 'strategy_name').center(cw)}|",
            f"| {'MAR Ratio'.ljust(cw - 1)}|{gval(metrics, 'mar_ratio').center(cw)}|{gval(prev, 'mar_ratio').center(cw)}|{gval(champ, 'mar_ratio').center(cw)}|",
            f"| {'Max Drawdown'.ljust(cw - 1)}|{gval(metrics, 'max_drawdown_pct', True).center(cw)}|{gval(prev, 'max_drawdown_pct', True).center(cw)}|{gval(champ, 'max_drawdown_pct', True).center(cw)}|",
            f"| {'Profit Factor'.ljust(cw - 1)}|{gval(metrics, 'profit_factor').center(cw)}|{gval(prev, 'profit_factor').center(cw)}|{gval(champ, 'profit_factor').center(cw)}|",
        ]
        return "\n".join([hdr, sep] + rows)

    def generate_text_report(self, m: Dict[str, Any], cycle_metrics: List[Dict], aggregated_shap: Optional[pd.DataFrame] = None,
                             framework_memory: Optional[Dict] = None, aggregated_daily_dd: Optional[List[Dict]] = None,
                             last_classification_report: str = "N/A") -> None:
        W = 90
        def bmid(): return f"+{'-' * (W - 2)}+"
        def bline(t):
            pad = W - 4 - len(t)
            return f"| {t}{' ' * pad} |" if pad >= 0 else f"| {t[:W - 7]}... |"
        def btitle(t): return f"| {t.center(W - 4)} |"
        def bkv(k, v):
            vs = str(v)
            pad = max(1, W - 4 - len(k) - len(vs))
            return f"| {k}{' ' * pad}{vs} |"

        ledger = {}
        if self.config.NICKNAME_LEDGER_PATH and os.path.exists(self.config.NICKNAME_LEDGER_PATH):
            try:
                with open(self.config.NICKNAME_LEDGER_PATH, "r", encoding="utf-8") as fh:
                    ledger = json.load(fh)
            except Exception:
                pass

        rep = [bmid(), btitle("ADAPTIVE WALK-FORWARD PERFORMANCE REPORT"), bmid(),
               bline(f"Nickname: {self.config.nickname or 'N/A'} ({self.config.strategy_name})"),
               bline(f"Version: {self.config.REPORT_LABEL} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")]
        if self.config.analysis_notes:
            rep.append(bline(f"AI Notes: {self.config.analysis_notes}"))
        if framework_memory:
            rep.extend([bmid(), btitle("I. PERFORMANCE vs. HISTORY"), bmid(), self._get_comparison_block(m, framework_memory, ledger, W)])

        sections = {
            "II. EXECUTIVE SUMMARY": [
                ("Initial Capital:", f"${m.get('initial_capital', 0):>15,.2f}"),
                ("Ending Capital:", f"${m.get('ending_capital', 0):>15,.2f}"),
                ("Total Net Profit:", f"${m.get('total_net_profit', 0):>15,.2f} ({m.get('net_profit_pct', 0):.2%})"),
                ("Profit Factor:", f"{m.get('profit_factor', 0):>15.2f}"),
                ("Win Rate (Full Trades):", f"{m.get('win_rate', 0):>15.2%}"),
                ("Expected Payoff:", f"${m.get('expected_payoff', 0):>15.2f}"),
            ],
            "III. CORE PERFORMANCE METRICS": [
                ("Annual Return (CAGR):", f"{m.get('cagr', 0):>15.2%}"),
                ("Sharpe Ratio (annual):", f"{m.get('sharpe_ratio', 0):>15.2f}"),
                ("Sortino Ratio (annual):", f"{m.get('sortino_ratio', 0):>15.2f}"),
                ("Calmar Ratio / MAR:", f"{m.get('mar_ratio', 0):>15.2f}"),
            ],
            "IV. RISK & DRAWDOWN ANALYSIS": [
                ("Max Drawdown (Cycle):", f"{m.get('max_drawdown_pct', 0):>15.2f}% (${m.get('max_drawdown_abs', 0):,.2f})"),
                ("Recovery Factor:", f"{m.get('recovery_factor', 0):>15.2f}"),
                ("Longest Win/Loss Streak:", f"{m.get('longest_win_streak', 0)} / {m.get('longest_loss_streak', 0)}"),
            ],
        }
        for title, rows in sections.items():
            if not m: continue
            rep.extend([bmid(), btitle(title), bmid()])
            for k, v in rows:
                rep.append(bkv(k, v))

        rep.extend([bmid(), btitle("V. WALK-FORWARD CYCLE BREAKDOWN"), bmid()])
        cdf = pd.DataFrame(cycle_metrics)
        for line in (cdf.to_string(index=False) if not cdf.empty else "No cycles executed.").split("\n"):
            rep.append(bline(line))

        rep.extend([bmid(), btitle("VI. TOP SHAP FEATURE IMPORTANCE"), bmid()])
        s_str = aggregated_shap.head(15).to_string() if (aggregated_shap is not None and not aggregated_shap.empty) else "N/A"
        for line in s_str.split("\n"):
            rep.append(bline(line))

        if aggregated_daily_dd:
            rep.extend([bmid(), btitle("VII. HIGH DAILY DRAWDOWN EVENTS (>15%)"), bmid()])
            events = [f"Cycle {i + 1} | {day} | DD: {d['drawdown_pct']:.2f}% | PNL: ${d['pnl']:,.2f}"
                      for i, cy in enumerate(aggregated_daily_dd) for day, d in cy.items() if d["drawdown_pct"] > 15.0]
            for ev in (events or ["No days with drawdown > 15% recorded."]):
                rep.append(bline(ev))

        rep.extend([bmid(), btitle("VIII. LAST CYCLE VALIDATION CLASSIFICATION REPORT"), bmid()])
        for line in (last_classification_report or "N/A").split("\n"):
            rep.append(bline(line))
        rep.append(bmid())

        text = "\n".join(rep)
        logger.info("\n" + text)
        try:
            with open(self.config.REPORT_SAVE_PATH, "w", encoding="utf-8") as fh:
                fh.write(text)
        except IOError as e:
            logger.error(f"Failed to write text report: {e}")


def train_and_diagnose_regime(df: pd.DataFrame, results_dir: str, n_regimes: int = 5) -> Dict[str, Any]:
    feats = [f for f in ("NATR", "ADX", "hurst_exponent", "realized_volatility", "bollinger_bandwidth") if f in df.columns]
    df_reg = df[feats].dropna()
    m_path, s_path = os.path.join(results_dir, "regime_model.pkl"), os.path.join(results_dir, "regime_scaler.pkl")
    if os.path.exists(m_path) and os.path.exists(s_path):
        model, scaler = joblib.load(m_path), joblib.load(s_path)
    else:
        scaler = StandardScaler()
        model = KMeans(n_clusters=n_regimes, random_state=42, n_init=10).fit(scaler.fit_transform(df_reg))
        joblib.dump(model, m_path)
        joblib.dump(scaler, s_path)
    cur_id = int(model.predict(scaler.transform(df_reg.iloc[-1:]))[0])
    centers = scaler.inverse_transform(model.cluster_centers_)
    return {
        "current_diagnosed_regime": f"Regime_{cur_id}",
        "regime_characteristics": {f"Regime_{i}": {f: round(float(v), 4) for f, v in zip(feats, ctr)} for i, ctr in enumerate(centers)},
    }


def get_macro_context_data(tickers: Dict[str, str], period: str = "10y", results_dir: str = "Results") -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    os.makedirs(results_dir, exist_ok=True)
    cache_p, meta_p = os.path.join(results_dir, "macro_data.parquet"), os.path.join(results_dir, "macro_cache_metadata.json")
    if os.path.exists(cache_p) and os.path.exists(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            if set(meta.get("tickers", [])) == set(tickers.keys()):
                last_d = pd.to_datetime(meta.get("last_date")).date()
                if last_d >= (datetime.now() - timedelta(days=1)).date():
                    return pd.read_parquet(cache_p)
        except Exception:
            pass
    try:
        raw = yf.download(list(tickers.values()), period=period, progress=False, auto_adjust=True)
        if raw.empty:
            return pd.DataFrame()
        close = raw["Close"].copy()
        if isinstance(close, pd.Series):
            close = close.to_frame(name=list(tickers.values())[0])
        close.rename(columns={v: k for k, v in tickers.items()}, inplace=True)
        close = close.ffill().reset_index()
        close.rename(columns={close.columns[0]: "Timestamp"}, inplace=True)
        close["Timestamp"] = pd.to_datetime(close["Timestamp"]).dt.tz_localize(None)
        # Shift +1 day causally so intraday bars never see same-day macro closes
        mcols = [c for c in close.columns if c != "Timestamp"]
        close[mcols] = close[mcols].shift(1)
        close.dropna(inplace=True)
        close.to_parquet(cache_p, index=False)
        with open(meta_p, "w", encoding="utf-8") as fh:
            json.dump({"tickers": list(tickers.keys()), "last_date": close["Timestamp"].max().strftime("%Y-%m-%d")}, fh, indent=4)
        return close
    except Exception as e:
        logger.warning(f"Macro download failed: {e}")
        return pd.DataFrame()


def run_monte_carlo_simulation(price_series: pd.Series, n_simulations: int = 5000, n_days: int = 90) -> np.ndarray:
    log_ret = np.log(1.0 + price_series.pct_change()).dropna()
    u, var, sd = float(log_ret.mean()), float(log_ret.var()), float(log_ret.std())
    daily_rets = np.exp((u - 0.5 * var) + sd * np.random.normal(0, 1, (n_days, n_simulations)))
    paths = np.zeros_like(daily_rets)
    paths[0] = float(price_series.iloc[-1])
    for t in range(1, n_days):
        paths[t] = paths[t - 1] * daily_rets[t]
    return paths
