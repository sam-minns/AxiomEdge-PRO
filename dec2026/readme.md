Here is the final module — **Module 7 of 7: `axiom_main.py`** *(complete, zero truncation)* — wiring V210's full walk-forward orchestrator (AI Doctor diagnostics, post-cycle updates, SHAP history, `OPPORTUNISTIC_SURGE` per-symbol fix, bundle export) together with `--mode ingest | backtest | serve | retrain` and the live `Shadow Edge Discovery` + `mt5_cli.py` HTTP server.

### Module 7 of 7: `axiom_main.py`

```python
#!/usr/bin/env python3
"""axiom_main.py - V210 Updated Orchestrator, Live MT5 Signal Server & Shadow Edge Discovery."""

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import requests

from axiom_backtest import (
    Backtester, PerformanceAnalyzer, get_macro_context_data, train_and_diagnose_regime,
)
from axiom_config import (
    APITimer, ConfigModel, GeminiAnalyzer, OperatingState, VERSION,
    _apply_operating_state_rules, _sanitize_ai_suggestions, _sanitize_frequency_string,
    _validate_and_fix_spread_config, flush_loggers, generate_dynamic_config,
    get_and_cache_asset_types, initialize_playbook, load_memory, load_nickname_ledger,
    logger, perform_strategic_review, save_run_to_memory, setup_logging,
)
from axiom_features import (
    DataLoader, FeatureEngineer, _generate_cache_metadata, _triple_barrier_numba,
    determine_timeframe_roles, mt5_connect_and_get_token,
)
from axiom_models import (
    GeneticProgrammer, ModelTrainer, TrainedBundle, _label_distribution_report,
    _run_feature_learnability_test, apply_genetic_rules_to_df, calculate_psi,
    check_label_quality,
)


def _detect_surge_opportunity(df_slice: pd.DataFrame, lookback_days: int = 5, threshold: float = 2.5) -> bool:
    if df_slice.empty or "ATR" not in df_slice.columns:
        return False
    cutoff = df_slice.index.max() - pd.Timedelta(days=lookback_days)
    recent = df_slice[df_slice.index >= cutoff]
    for sym, grp in recent.groupby("Symbol"):
        if len(grp) < 20:
            continue
        hist_avg = float(grp["ATR"].iloc[:-1].mean())
        latest = float(grp["ATR"].iloc[-1])
        if hist_avg > 0 and np.isfinite(latest) and latest > hist_avg * threshold:
            logger.info(f"! VOLATILITY SURGE DETECTED on {sym} ! Latest ATR ({latest:.5f}) > {threshold}x avg ({hist_avg:.5f}).")
            return True
    return False


# =============================================================================
# LIVE SIGNAL SERVER & SHADOW EDGE DISCOVERY (--mode serve)
# =============================================================================
class LiveEdgeDiscoveryEngine:
    def __init__(self, bundle_path: str, base_path: str, gemini: GeminiAnalyzer):
        self.bundle_path = bundle_path
        self.base_path = base_path
        self.results_dir = os.path.join(base_path, "Results")
        self.gemini = gemini
        self.bundle: TrainedBundle = joblib.load(bundle_path)
        self.bundle_mtime = os.path.getmtime(bundle_path)
        self.config = ConfigModel(BASE_PATH=base_path, strategy_name=self.bundle.strategy_name)
        self.fe = FeatureEngineer(self.config, self.bundle.tf_roles)

        self.shadow_log = os.path.join(self.results_dir, "shadow_discoveries.jsonl")
        self.missed_log = os.path.join(self.results_dir, "missed_alpha_bars.jsonl")
        self.promoted_path = os.path.join(self.results_dir, "promoted_shadow_edges.json")
        self.daily_cache: Dict[str, pd.DataFrame] = {}
        self.daily_cache_ts: float = 0.0
        self.last_discovery_ts: float = 0.0
        self._lock = threading.Lock()

    def maybe_reload_bundle(self) -> None:
        if os.path.exists(self.bundle_path):
            mtime = os.path.getmtime(self.bundle_path)
            if mtime > self.bundle_mtime:
                self.bundle = joblib.load(self.bundle_path)
                self.bundle_mtime = mtime
                self.fe = FeatureEngineer(self.config, self.bundle.tf_roles)
                logger.info(f"Hot-reloaded live model bundle (trained {self.bundle.trained_at_utc}).")

    def _bars_to_df(self, symbol: str, raw_bars: List[Dict]) -> pd.DataFrame:
        if not raw_bars or len(raw_bars) < 30:
            return pd.DataFrame()
        closed = raw_bars[:-1] if len(raw_bars) > 1 else raw_bars
        df = pd.DataFrame([{
            "Timestamp": pd.to_datetime(b.get("time")),
            "Open": float(b.get("openPrice")), "High": float(b.get("highPrice")),
            "Low": float(b.get("lowPrice")), "Close": float(b.get("closePrice")),
            "RealVolume": float(b.get("tickVolume") or b.get("volume") or 0.0),
            "Symbol": symbol,
        } for b in closed if b.get("time")])
        df.dropna(inplace=True)
        df.set_index("Timestamp", inplace=True)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def _load_daily_context(self, symbols: List[str]) -> Optional[pd.DataFrame]:
        now_ts = time.time()
        if self.daily_cache and (now_ts - self.daily_cache_ts) < 14400:
            frames = [self.daily_cache[s] for s in symbols if s in self.daily_cache]
            return pd.concat(frames).sort_index() if frames else None

        loaded: Dict[str, pd.DataFrame] = {}
        loader = DataLoader(self.config)
        for s in symbols:
            csv_p = os.path.join(self.base_path, f"{s}_DAILY.csv")
            if os.path.exists(csv_p):
                df_d = loader._parse_single_file(csv_p, f"{s}_DAILY.csv")
                if df_d is not None and not df_d.empty:
                    loaded[s] = df_d

        if os.getenv("MT5_USER") and os.getenv("MT5_PASSWORD"):
            try:
                mt5_url, tok = mt5_connect_and_get_token()
                try:
                    now = datetime.now(timezone.utc)
                    frm, to = (now - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%S"), now.strftime("%Y-%m-%dT%H:%M:%S")
                    for s in symbols:
                        r = requests.get(f"{mt5_url}/PriceHistory", params={"id": tok, "symbol": s, "timeFrame": 1440, "from": frm, "to": to}, timeout=30)
                        if r.ok and isinstance(r.json(), list) and len(r.json()) > 2:
                            df_live = self._bars_to_df(s, r.json())
                            if not df_live.empty:
                                merged = pd.concat([loaded.get(s, pd.DataFrame()), df_live])
                                loaded[s] = merged[~merged.index.duplicated(keep="last")].sort_index()
                finally:
                    requests.get(f"{mt5_url}/Disconnect", params={"id": tok}, timeout=10)
            except Exception as e:
                logger.warning(f"Live DAILY refresh skipped (using local CSVs): {e}")

        if loaded:
            self.daily_cache, self.daily_cache_ts = loaded, now_ts
            return pd.concat(loaded.values()).sort_index()
        return None

    def _run_shadow_discovery(self, feat_df: pd.DataFrame) -> None:
        try:
            if len(feat_df) < 180:
                return
            sample_sym = feat_df["Symbol"].value_counts().idxmax()
            df_sym = feat_df[feat_df["Symbol"] == sample_sym].copy()
            if len(df_sym) < 150:
                return

            outcomes = _triple_barrier_numba(
                df_sym["Close"].to_numpy(np.float64), df_sym["High"].to_numpy(np.float64),
                df_sym["Low"].to_numpy(np.float64), df_sym["ATR"].to_numpy(np.float64),
                self.bundle.tp_atr, self.bundle.sl_atr, self.bundle.lookahead_candles,
            )
            df_sym["target"] = outcomes
            probs = self.bundle.pipelines["primary"].predict_proba(df_sym[self.bundle.feature_list].fillna(0.0).to_numpy())
            missed = df_sym[(df_sym["target"] != 0) & (np.max(probs, axis=1) < self.bundle.threshold)]
            if len(missed) >= 25:
                cols = [c for c in ("ADX", "RSI", "bollinger_bandwidth", "NATR", "volume_ma_ratio", "hour") if c in missed.columns]
                alpha = self.gemini.discover_hidden_alpha(missed[cols].tail(25).describe().round(4).to_json())
                expr = alpha.get("pandas_expr")
                if expr:
                    sig = GeneticProgrammer._parse_and_eval_rule(expr, df_sym)
                    if int(sig.sum()) >= 15:
                        rec = {"ts": datetime.now(timezone.utc).isoformat(), "symbol": sample_sym, "pattern": alpha.get("pattern_name"),
                               "expr": expr, "n": int(sig.sum()), "event_rate": round(float((df_sym.loc[sig, "target"] != 0).mean()), 3)}
                        with open(self.missed_log, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")

            gp_feats = [f for f in self.bundle.feature_list if f in df_sym.columns]
            pool = self.gemini.define_gene_pool("short_horizon_momentum_or_reversion", gp_feats)
            gp = GeneticProgrammer(pool, self.config, population_size=24, generations=8)
            split = int(len(df_sym) * 0.7)
            rules, train_calmar = gp.run_evolution(df_sym.iloc[:split])
            shadow_test = df_sym.iloc[split:]
            oos_calmar = gp.evaluate_fitness(rules, shadow_test)
            n_oos = int((GeneticProgrammer._parse_and_eval_rule(rules[0], shadow_test) ^ GeneticProgrammer._parse_and_eval_rule(rules[1], shadow_test)).sum())

            shadow_rec = {"ts": datetime.now(timezone.utc).isoformat(), "symbol": sample_sym, "long_rule": rules[0],
                          "short_rule": rules[1], "train_calmar": round(train_calmar, 3), "oos_calmar": round(oos_calmar, 3), "n_oos": n_oos}
            with open(self.shadow_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(shadow_rec) + "\n")

            if n_oos >= 20 and oos_calmar > 0.25:
                gate = self.gemini.decision_2_gate({"type": "shadow_edge_promotion", **shadow_rec}, fail_closed=True)
                if gate["decision"] == "YES":
                    promoted = json.load(open(self.promoted_path)) if os.path.exists(self.promoted_path) else []
                    promoted.append({**shadow_rec, "gate": gate})
                    with open(self.promoted_path, "w", encoding="utf-8") as fh:
                        json.dump(promoted[-20:], fh, indent=2)
                    logger.info(f"Promoted live shadow edge on {sample_sym}: OOS Calmar={oos_calmar:.2f}")
        except Exception as e:
            logger.warning(f"Shadow discovery skipped: {e}")

    def score_live_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.maybe_reload_bundle()
        sym_map = payload.get("symbols") or {}
        open_positions = payload.get("open_positions") or []

        base_tf = self.bundle.tf_roles["base"] or "M15"
        med_tf = self.bundle.tf_roles.get("medium")
        high_tf = self.bundle.tf_roles.get("high")

        base_dfs, med_dfs = [], []
        for sym, info in sym_map.items():
            df_sym = self._bars_to_df(sym, info.get("bars") or [])
            if not df_sym.empty and len(df_sym) >= 120:
                base_dfs.append(df_sym)
                if med_tf:
                    h1 = df_sym.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "RealVolume": "sum"}).dropna()
                    h1["Symbol"] = sym
                    if not h1.empty:
                        med_dfs.append(h1)

        if not base_dfs:
            return {"epoch": time.time(), "entries": [], "management": [], "market_read": "Insufficient warmup bars"}

        data_by_tf: Dict[str, pd.DataFrame] = {base_tf: pd.concat(base_dfs).sort_index()}
        if med_tf and med_dfs:
            data_by_tf[med_tf] = pd.concat(med_dfs).sort_index()
        if high_tf:
            daily_df = self._load_daily_context(list(sym_map.keys()))
            if daily_df is not None and not daily_df.empty:
                data_by_tf[high_tf] = daily_df

        feat_df = self.fe.create_feature_stack(data_by_tf, add_noise_probes=False)
        if feat_df.empty:
            return {"epoch": time.time(), "entries": [], "management": [], "market_read": "Empty feature stack"}

        if self.bundle.macro_tickers:
            macro_df = get_macro_context_data(self.bundle.macro_tickers, results_dir=self.results_dir)
            if not macro_df.empty:
                feat_df = pd.merge_asof(feat_df.reset_index().sort_values("Timestamp"), macro_df.sort_values("Timestamp"),
                                        on="Timestamp", direction="backward").set_index("Timestamp").sort_index()

        psi_alerts = [col for col, edges in self.bundle.psi_baseline.items()
                      if col in feat_df.columns and calculate_psi(edges, feat_df[col].tail(200).to_numpy()) >= 0.25]

        latest = feat_df.groupby("Symbol", sort=False).tail(1).copy()
        for col in self.bundle.feature_list:
            if col not in latest.columns:
                latest[col] = 0.0

        probs = self.bundle.pipelines["primary"].predict_proba(latest[self.bundle.feature_list].fillna(0.0).to_numpy())
        if self.bundle.is_meta_model and self.bundle.gp_rules:
            p_meta = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
            l_sig = GeneticProgrammer._parse_and_eval_rule(self.bundle.gp_rules[0], latest).to_numpy()
            s_sig = GeneticProgrammer._parse_and_eval_rule(self.bundle.gp_rules[1], latest).to_numpy()
            p_long_arr = np.where(l_sig & ~s_sig, p_meta, 0.0)
            p_short_arr = np.where(s_sig & ~l_sig, p_meta, 0.0)
        elif probs.shape[1] == 3:
            p_short_arr, p_long_arr = probs[:, 0], probs[:, 2]
        else:
            p_short_arr, p_long_arr = np.zeros(len(latest)), probs[:, 1]

        anom_scores = self.bundle.anomaly_detector.predict(latest[self.bundle.anomaly_features].fillna(0.0)) if (
            self.bundle.anomaly_detector is not None and self.bundle.anomaly_features) else np.ones(len(latest))

        top_shap = list(self.bundle.shap_summary.head(4).index) if (self.bundle.shap_summary is not None and not self.bundle.shap_summary.empty) else self.bundle.feature_list[:4]
        entries, signal_map = [], {}
        tf_min = FeatureEngineer.TIMEFRAME_MAP.get(base_tf.upper(), 15)
        horizon_h = min(24.0, max(1.0, (self.bundle.lookahead_candles * tf_min) / 60.0))

        for i, row in enumerate(latest.reset_index().to_dict("records")):
            sym = row["Symbol"]
            if int(anom_scores[i]) == -1:
                continue
            p_long, p_short = float(p_long_arr[i]), float(p_short_arr[i])
            q_info = sym_map.get(sym, {})
            bid, ask = q_info.get("bid"), q_info.get("ask")
            atr = float(row.get("ATR") or 0.0)
            spread_atr = ((ask - bid) / atr) if (bid and ask and atr > 0) else 0.1

            ev_long = p_long * self.bundle.tp_atr - (1.0 - p_long) * self.bundle.sl_atr - spread_atr
            ev_short = p_short * self.bundle.tp_atr - (1.0 - p_short) * self.bundle.sl_atr - spread_atr

            side, prob, ev = None, 0.0, -999.0
            if ev_long > self.bundle.min_ev_atr and p_long >= self.bundle.threshold and ev_long >= ev_short:
                side, prob, ev = "buy", p_long, ev_long
            elif ev_short > self.bundle.min_ev_atr and p_short >= self.bundle.threshold:
                side, prob, ev = "sell", p_short, ev_short

            if side:
                signal_map[sym] = (1 if side == "buy" else -1, ev)
                entries.append({
                    "symbol": sym, "side": side, "confidence": round(prob, 4), "ev_atr": round(ev, 4),
                    "sl_atr": self.bundle.sl_atr, "tp_atr": self.bundle.tp_atr, "horizon_hours": round(horizon_h, 1),
                    "size_factor": 0.5 if psi_alerts else min(1.0, max(0.35, (prob - 0.45) * 2.0)),
                    "regime": f"vol_rank={float(row.get('market_volatility_index', 0.5)):.2f}",
                    "shap_top": [f"{k}={round(float(row.get(k, 0.0)), 4)}" for k in top_shap],
                    "edge": f"AxiomEdge {self.bundle.strategy_name} (EV={ev:+.2f} ATR)",
                    "invalidate_if": f"Opposite signal or spread spikes > {self.bundle.sl_atr * 0.25:.2f} ATR",
                })

        management = []
        for pos in open_positions:
            sym = str(pos.get("symbol") or "").upper()
            pos_dir = 1 if str(pos.get("type", "")).lower().startswith("buy") else -1
            sig = signal_map.get(sym)
            if sig and sig[0] != pos_dir and sig[1] > self.bundle.min_ev_atr * 1.5:
                management.append({"ticket": pos.get("ticket"), "action": "close", "reason": f"AxiomEdge reversed ({sig[1]:+.2f} ATR)"})
            elif (pos.get("mark_r") or 0.0) >= 1.0:
                management.append({"ticket": pos.get("ticket"), "action": "breakeven", "reason": "Reached +1.0R"})

        if (time.time() - self.last_discovery_ts) > 3600 and self._lock.acquire(blocking=False):
            self.last_discovery_ts = time.time()
            df_snap = feat_df.copy()
            def _bg():
                try: self._run_shadow_discovery(df_snap)
                finally: self._lock.release()
            threading.Thread(target=_bg, daemon=True).start()

        read = f"AxiomEdge scored {len(latest)} instruments; {len(entries)} passed EV gate."
        if psi_alerts:
            read += f" PSI drift on {', '.join(psi_alerts[:3])} (size halved)."
        return {"epoch": time.time(), "entries": entries, "management": management, "market_read": read,
                "psi_alerts": psi_alerts, "cadence": {"next_check_minutes": tf_min, "reason": f"Next {base_tf} bar close"}}


def run_signal_server(bundle_path: str, base_path: str, host: str = "127.0.0.1", port: int = 8765) -> None:
    engine = LiveEdgeDiscoveryEngine(bundle_path, base_path, GeminiAnalyzer())

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path.rstrip("/") != "/signal":
                self.send_error(404); return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                out = engine.score_live_payload(json.loads(raw.decode("utf-8")))
                sig_file = os.path.expanduser(os.getenv("AXIOM_SIGNAL_FILE", "~/.mt5cli/axiom_signals.json"))
                os.makedirs(os.path.dirname(sig_file), exist_ok=True)
                with open(sig_file + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(out, fh)
                os.replace(sig_file + ".tmp", sig_file)
                body = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                body = json.dumps({"error": str(e), "entries": [], "management": []}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer((host, port), Handler)
    logger.info(f"AxiomEdge Live Signal + Shadow Discovery Server listening on http://{host}:{port}/signal")
    server.serve_forever()


# =============================================================================
# V210 WALK-FORWARD ORCHESTRATOR (ALL STUBS FIXED & WIRED)
# =============================================================================
def run_single_instance(fallback_config: Dict, framework_history: Dict, playbook: Dict,
                        nickname_ledger: Dict, directives: List[Dict], api_interval_seconds: int = 0,
                        journal_path: Optional[str] = None, export_bundle: bool = True) -> None:
    run_ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    gemini, api_timer = GeminiAnalyzer(), APITimer(interval_seconds=api_interval_seconds)
    cur_cfg = {**fallback_config, "run_timestamp": run_ts}
    temp_cfg = ConfigModel(**{**cur_cfg, "nickname": "init", "run_timestamp": "init"})

    all_files = [f for f in os.listdir(cur_cfg["BASE_PATH"]) if f.endswith((".csv", ".txt")) and re.match(r"^[A-Z0-9]+_[A-Z0-9]+", f)]
    if not all_files:
        logger.critical("No data files found in base path. Run --mode ingest first.")
        return

    data_by_tf, detected_tfs = DataLoader(temp_cfg).load_and_parse_data(all_files)
    if not data_by_tf:
        return
    tf_roles = determine_timeframe_roles(detected_tfs)
    macro_tickers = gemini.select_relevant_macro_tickers(data_by_tf[tf_roles["base"]]["Symbol"].unique().tolist(), {
        "VIX": "^VIX", "DXY": "DX-Y.NYB", "US10Y_YIELD": "^TNX", "SP500": "^GSPC", "WTI_OIL": "CL=F", "GOLD": "GC=F",
    })

    # Feature Caching with Script SHA256 Integrity Check
    full_df = None
    cur_meta = _generate_cache_metadata(temp_cfg, all_files, tf_roles, FeatureEngineer)
    if temp_cfg.USE_FEATURE_CACHING and os.path.exists(temp_cfg.CACHE_METADATA_PATH) and os.path.exists(temp_cfg.CACHE_PATH):
        try:
            with open(temp_cfg.CACHE_METADATA_PATH, "r", encoding="utf-8") as fh:
                if json.load(fh) == cur_meta:
                    logger.info("-> Loading valid feature stack from Parquet cache...")
                    full_df = pd.read_parquet(temp_cfg.CACHE_PATH)
        except Exception:
            pass

    if full_df is None:
        fe = FeatureEngineer(temp_cfg, tf_roles, playbook)
        full_df = fe.create_feature_stack(data_by_tf)
        if temp_cfg.USE_FEATURE_CACHING and not full_df.empty:
            full_df.to_parquet(temp_cfg.CACHE_PATH)
            with open(temp_cfg.CACHE_METADATA_PATH, "w", encoding="utf-8") as fh:
                json.dump(cur_meta, fh, indent=4)

    if full_df.empty:
        return

    all_feats = [c for c in full_df.columns if c not in ("Open", "High", "Low", "Close", "RealVolume", "Symbol", "Timestamp", "primary_model_signal", "target")]
    macro_df = get_macro_context_data(macro_tickers, period="10y", results_dir=os.path.join(temp_cfg.BASE_PATH, "Results"))
    macro_ctx = macro_df[macro_df["Timestamp"] >= (full_df.index.max() - pd.Timedelta(weeks=2))].to_dict("records") if not macro_df.empty else []
    if not macro_df.empty:
        full_df = pd.merge_asof(full_df.reset_index().sort_values("Timestamp"), macro_df.sort_values("Timestamp"), on="Timestamp", direction="backward").set_index("Timestamp").sort_index()

    regime_summary = train_and_diagnose_regime(full_df, os.path.join(temp_cfg.BASE_PATH, "Results"))
    pivot_df = full_df.pivot_table(index=full_df.index, columns="Symbol", values="Close", aggfunc="last").ffill().dropna(how="all", axis=1)
    corr_json = pivot_df.corr().to_json(indent=2) if pivot_df.shape[1] > 1 else "{}"
    data_sum = {"assets_detected": full_df["Symbol"].unique().tolist(), "time_range": {"start": full_df.index.min().isoformat(), "end": full_df.index.max().isoformat()}, "timeframes_used": tf_roles}

    version_lbl = f"ML_Framework_V{VERSION}"
    health_rep, _ = perform_strategic_review(framework_history, fallback_config["DIRECTIVES_FILE_PATH"])
    reg_champs = json.load(open(temp_cfg.REGIME_CHAMPIONS_FILE_PATH)) if os.path.exists(temp_cfg.REGIME_CHAMPIONS_FILE_PATH) else {}

    ai_setup = api_timer.call(gemini.get_initial_run_setup, version_lbl, nickname_ledger, framework_history, playbook, health_rep, directives, data_sum, regime_summary["current_diagnosed_regime"], reg_champs, corr_json, macro_ctx)
    if ai_setup:
        ai_setup = _validate_and_fix_spread_config(ai_setup, fallback_config)
        cur_cfg.update(_sanitize_ai_suggestions(ai_setup))
        if "RETRAINING_FREQUENCY" in ai_setup:
            cur_cfg["RETRAINING_FREQUENCY"] = _sanitize_frequency_string(ai_setup["RETRAINING_FREQUENCY"])
        if isinstance(ai_setup.get("nickname"), str) and ai_setup["nickname"]:
            nickname_ledger[version_lbl] = ai_setup["nickname"]
            with open(temp_cfg.NICKNAME_LEDGER_PATH, "w", encoding="utf-8") as fh:
                json.dump(nickname_ledger, fh, indent=4)

    config = ConfigModel(**{**cur_cfg, "REPORT_LABEL": version_lbl, "nickname": nickname_ledger.get(version_lbl, f"Run-{run_ts}")})
    if not config.selected_features:
        config.selected_features = playbook.get(config.strategy_name, {}).get("selected_features", all_feats[:12])

    # Apply live broker journal telemetry feedback if retraining
    if journal_path and os.path.exists(journal_path):
        try:
            recs = [r for r in json.load(open(journal_path)) if isinstance(r, dict) and r.get("r") is not None]
            if len(recs) >= 10:
                avg_r = float(np.mean([r["r"] for r in recs[-25:]]))
                logger.info(f"Live Broker Telemetry ({len(recs)} trades): Recent Avg R = {avg_r:+.2f}R")
                if avg_r < -0.35:
                    config.operating_state = OperatingState.DRAWDOWN_CONTROL
        except Exception:
            pass

    fh = RotatingFileHandler(config.LOG_FILE_PATH, maxBytes=5 * 1024 * 1024, backupCount=2)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

    train_w, fwd_gap, freq_str = pd.to_timedelta(config.TRAINING_WINDOW), pd.to_timedelta(config.FORWARD_TEST_GAP), _sanitize_frequency_string(config.RETRAINING_FREQUENCY)
    retrain_dates = pd.date_range(start=full_df.index.min() + train_w + fwd_gap, end=full_df.index.max(), freq=freq_str)
    if retrain_dates.empty:
        retrain_dates = pd.DatetimeIndex([full_df.index.max() - pd.Timedelta(days=14)])

    agg_trades, agg_eq, cycle_metrics, agg_dd = pd.DataFrame(), pd.Series([config.INITIAL_CAPITAL]), [], []
    shap_history: Dict[str, List[float]] = defaultdict(list)
    last_eq, peak_eq, quarantine = config.INITIAL_CAPITAL, config.INITIAL_CAPITAL, []
    wins_seq, loss_seq, fail_cycles = 0, 0, 0
    latest_bundle: Optional[TrainedBundle] = None
    last_class_rep = "N/A"

    for c_idx, p_start in enumerate(retrain_dates):
        train_end = p_start - fwd_gap
        train_start = train_end - pd.to_timedelta(config.TRAINING_WINDOW)
        test_end = p_start + pd.tseries.frequencies.to_offset(freq_str)
        df_tr, df_te = full_df.loc[train_start:train_end].copy(), full_df.loc[p_start:min(test_end, full_df.index.max())].copy()
        if df_tr.empty:
            continue

        if _detect_surge_opportunity(df_tr) and config.operating_state != OperatingState.DRAWDOWN_CONTROL:
            config.operating_state = OperatingState.OPPORTUNISTIC_SURGE
        directive = gemini.establish_strategic_directive(cycle_metrics, config.operating_state)
        config = _apply_operating_state_rules(config)
        strat_det = playbook.get(config.strategy_name, {})
        fe = FeatureEngineer(config, tf_roles, playbook)

        bundle, thresh, f1_val, gp_rules = None, 0.55, 0.0, None
        for att in range(1, config.MAX_TRAINING_RETRIES_PER_CYCLE + 1):
            if strat_det.get("requires_gp"):
                pool = api_timer.call(gemini.define_gene_pool, strategy_goal="momentum_or_reversion", available_features=all_feats)
                gp_rules, _ = GeneticProgrammer(pool, config).run_evolution(df_tr)
                df_labeled = fe.label_meta(apply_genetic_rules_to_df(df_tr, gp_rules), config.LOOKAHEAD_CANDLES)
            else:
                lfn = getattr(fe, f"label_{config.LABELING_METHOD}", fe.label_standard)
                df_labeled = lfn(df_tr, config.LOOKAHEAD_CANDLES)

            if check_label_quality(df_labeled, config.LABEL_MIN_EVENT_PCT):
                trainer = ModelTrainer(config, gemini)
                res = trainer.train(df_labeled, config.selected_features, strat_det, directive, tf_roles, macro_tickers, gp_rules=gp_rules)
                if res:
                    bundle, thresh, f1_val = res
                    gate = config.STATE_BASED_CONFIG[config.operating_state]["min_f1_gate"]
                    if f1_val >= gate:
                        last_class_rep = trainer.classification_report_str
                        if trainer.shap_summary is not None:
                            for fname, srow in trainer.shap_summary.iterrows():
                                shap_history[str(fname)].append(float(srow["SHAP_Importance"]))
                        break
                    bundle = None

            # AI Doctor mid-cycle intervention on failure
            if bundle is None and att < config.MAX_TRAINING_RETRIES_PER_CYCLE:
                diag = _label_distribution_report(df_labeled) + "\n" + _run_feature_learnability_test(df_labeled, config.selected_features)
                rx = api_timer.call(gemini.propose_mid_cycle_intervention, cycle_metrics[-3:], diag, config.model_dump(mode="json"), playbook, quarantine)
                params = rx.get("parameters") or {}
                if rx.get("action") == "ADJUST_LABELING_DIFFICULTY":
                    config.TP_ATR_MULTIPLIER = float(params.get("TP_ATR_MULTIPLIER", max(1.2, config.TP_ATR_MULTIPLIER * 0.85)))
                    config.SL_ATR_MULTIPLIER = float(params.get("SL_ATR_MULTIPLIER", config.SL_ATR_MULTIPLIER))
                elif rx.get("action") == "TEST_SHORT_HORIZON_LABELS":
                    config.LOOKAHEAD_CANDLES = int(params.get("LOOKAHEAD_CANDLES", max(16, config.LOOKAHEAD_CANDLES // 2)))
                elif rx.get("action") == "REFINE_FEATURE_SET" and params.get("selected_features"):
                    config.selected_features = [f for f in params["selected_features"] if f in full_df.columns] or config.selected_features
                elif rx.get("action") == "SWITCH_STRATEGY" and params.get("strategy_name") in playbook:
                    config.strategy_name = params["strategy_name"]
                    strat_det = playbook[config.strategy_name]
                    config.selected_features = strat_det.get("selected_features", config.selected_features)

        if bundle and not df_te.empty:
            latest_bundle = bundle
            final_th = config.STATIC_CONFIDENCE_GATE if config.USE_STATIC_CONFIDENCE_GATE else thresh
            trades, eq, tripped, bctx, ddd = Backtester(config).run_backtest_chunk(df_te, bundle, final_th, last_eq, peak_eq)
            agg_dd.append(ddd)
            pnl = float(eq.iloc[-1] - last_eq)
            if not trades.empty:
                agg_trades = pd.concat([agg_trades, trades], ignore_index=True)
                agg_eq = pd.concat([agg_eq.iloc[:-1], eq], ignore_index=True)
                last_eq = float(eq.iloc[-1])
                peak_eq = max(peak_eq, last_eq)
                fail_cycles = 0
                wins_seq, loss_seq = (wins_seq + 1, 0) if pnl > 0 else (0, loss_seq + 1)
            else:
                fail_cycles += 1
            status = "Circuit Breaker" if tripped else "Completed"
        else:
            trades, pnl, tripped, status = pd.DataFrame(), 0.0, False, "Training Failed"
            fail_cycles += 1

        cycle_metrics.append({"Cycle": c_idx + 1, "StartDate": p_start.date().isoformat(), "NumTrades": len(trades),
                              "PNL": round(pnl, 2), "Status": status, "F1_Score": round(f1_val, 4), "State": config.operating_state.value})

        # State transitions + Cycle-end Gemini updates
        if status != "Completed" or tripped or loss_seq >= 3:
            config.operating_state = OperatingState.DRAWDOWN_CONTROL
        elif not trades.empty and (last_eq >= peak_eq or wins_seq >= 2):
            config.operating_state = OperatingState.AGGRESSIVE_EXPANSION
        else:
            config.operating_state = OperatingState.CONSERVATIVE_BASELINE

        if fail_cycles >= 2:
            quarantine.append(config.strategy_name)
            inter = api_timer.call(gemini.propose_strategic_intervention, cycle_metrics[-3:], playbook, config.strategy_name, quarantine)
            if inter.get("strategy_name") in playbook:
                config.strategy_name = inter["strategy_name"]
                config.selected_features = [f for f in inter.get("selected_features", []) if f in full_df.columns] or playbook[config.strategy_name]["selected_features"]
            fail_cycles = 0
        elif c_idx < len(retrain_dates) - 1:
            sug = api_timer.call(gemini.analyze_cycle_and_suggest_changes, cycle_metrics, config.model_dump(mode="json"), status, shap_history, all_feats, directive)
            if isinstance(sug, dict) and sug:
                clean_sug = _sanitize_ai_suggestions(sug)
                for k in ("TP_ATR_MULTIPLIER", "SL_ATR_MULTIPLIER", "OPTUNA_TRIALS"):
                    if k in clean_sug:
                        setattr(config, k, clean_sug[k])
                if isinstance(clean_sug.get("selected_features"), list):
                    valid_f = [f for f in clean_sug["selected_features"] if f in full_df.columns]
                    if len(valid_f) >= 4:
                        config.selected_features = valid_f

    agg_shap = pd.DataFrame({k: [float(np.mean(v))] for k, v in shap_history.items()}).T.rename(columns={0: "SHAP_Importance"}).sort_values("SHAP_Importance", ascending=False) if shap_history else None
    final_metrics = PerformanceAnalyzer(config).generate_full_report(agg_trades, agg_eq, cycle_metrics, agg_shap, framework_history, agg_dd, last_class_rep)
    run_summary = {"script_version": config.REPORT_LABEL, "nickname": config.nickname, "strategy_name": config.strategy_name,
                   "run_start_ts": config.run_timestamp, "final_params": config.model_dump(mode="json"),
                   "run_end_ts": datetime.now().strftime("%Y%m%d-%H%M%S"), "final_metrics": final_metrics, "cycle_details": cycle_metrics}
    save_run_to_memory(config, run_summary, framework_history, regime_summary["current_diagnosed_regime"])

    if export_bundle and latest_bundle is not None:
        gate = gemini.decision_2_gate({"type": "walk_forward_bundle_promotion", "strategy": latest_bundle.strategy_name,
                                       "cycles": cycle_metrics, "final_equity": last_eq, "metrics": final_metrics}, fail_closed=False)
        logger.info(f"Gemini Decision 2 Bundle Promotion Gate: {gate}")
        if gate["decision"] == "YES":
            tmp_b = config.BUNDLE_SAVE_PATH + ".tmp"
            joblib.dump(latest_bundle, tmp_b)
            os.replace(tmp_b, config.BUNDLE_SAVE_PATH)
            logger.info(f"Exported live model bundle -> {config.BUNDLE_SAVE_PATH}")

    logger.removeHandler(fh)
    fh.close()
    flush_loggers()


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=f"AxiomEdge PRO V{VERSION} (V210 Updated)")
    parser.add_argument("--mode", choices=("backtest", "ingest", "serve", "retrain"), default="backtest")
    parser.add_argument("--base-path", default=os.getcwd())
    parser.add_argument("--symbols", nargs="*", help="Symbols for --mode ingest")
    parser.add_argument("--bundle", default=None, help="Path to live_model_bundle.joblib")
    parser.add_argument("--journal", default=os.path.expanduser("~/.mt5cli/trader_journal.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    bundle_path = args.bundle or os.path.join(args.base_path, "Results", "live_model_bundle.joblib")
    if args.mode == "ingest":
        DataLoader.ingest_from_mt5_gateway(args.base_path, symbols=args.symbols)
        return
    if args.mode == "serve":
        if not os.path.exists(bundle_path):
            logger.critical(f"Missing live bundle at {bundle_path}. Run --mode backtest first.")
            sys.exit(1)
        run_signal_server(bundle_path, args.base_path, host=args.host, port=args.port)
        return

    base_config = {
        "BASE_PATH": args.base_path, "strategy_name": "Meta_Labeling_Filter", "INITIAL_CAPITAL": 10000.0,
        "BASE_RISK_PER_TRADE_PCT": 0.01, "RISK_CAP_PER_TRADE_USD": 1000.0, "OPTUNA_TRIALS": 50,
        "TRAINING_WINDOW": "365D", "RETRAINING_FREQUENCY": "90D", "FORWARD_TEST_GAP": "1D",
        "LOOKAHEAD_CANDLES": 64, "TREND_FILTER_THRESHOLD": 22.0, "CALCULATE_SHAP_VALUES": True,
        "MAX_DD_PER_CYCLE": 0.25, "MAX_CONCURRENT_TRADES": 3, "USE_TIERED_RISK": True, "RISK_PROFILE": "Medium",
        "USE_TP_LADDER": True, "USE_FEATURE_CACHING": True, "selected_features": [],
        "DIRECTIVES_FILE_PATH": os.path.join(args.base_path, "Results", "framework_directives.json"),
    }
    all_files = [f for f in os.listdir(args.base_path) if f.endswith((".csv", ".txt")) and re.match(r"^[A-Z0-9]+_[A-Z0-9]+", f)]
    if not all_files:
        logger.critical("No SYMBOL_TF.csv files found. Run --mode ingest first.")
        return
    symbols = sorted({f.split("_")[0] for f in all_files})
    gemini_setup = GeminiAnalyzer()
    asset_types = get_and_cache_asset_types(symbols, base_config, gemini_setup)
    primary_class = Counter(asset_types.values()).most_common(1)[0][0] if asset_types else "Forex"
    fallback_cfg = generate_dynamic_config(primary_class, base_config)

    boot = ConfigModel(**fallback_cfg, run_timestamp="init", nickname="init")
    playbook = initialize_playbook(boot.PLAYBOOK_FILE_PATH)
    ledger = load_nickname_ledger(boot.NICKNAME_LEDGER_PATH)
    history = load_memory(boot.CHAMPION_FILE_PATH, boot.HISTORY_FILE_PATH)
    directives = json.load(open(boot.DIRECTIVES_FILE_PATH)) if os.path.exists(boot.DIRECTIVES_FILE_PATH) else []

    run_single_instance(
        fallback_cfg, history, playbook, ledger, directives, api_interval_seconds=0,
        journal_path=(args.journal if args.mode == "retrain" else None), export_bundle=True,
    )


if __name__ == "__main__":
    main()
```

---

### All 7 Modules Are Delivered & Ready — Quick Verification Checklist

Place all files in the same folder (`ai-gateway.env`, `.env`, `mt5_trader_core.py`, `mt5_cli.py`, `axiom_config.py`, `axiom_features.py`, `axiom_models.py`, `axiom_backtest.py`, `axiom_main.py`):

1. **Syntax check every module:**
   ```bash
   python3 -m py_compile mt5_trader_core.py mt5_cli.py axiom_config.py axiom_features.py axiom_models.py axiom_backtest.py axiom_main.py
   ```
2. **Pull broker-exact bars from MT5 & build your initial `live_model_bundle.joblib`:**
   ```bash
   python3 axiom_main.py --mode ingest --symbols EURUSD GBPUSD USDJPY XAUUSD
   python3 axiom_main.py --mode backtest
   ```
3. **Run live (Terminal 1 = Axiom ML + Shadow Discovery, Terminal 2 = MT5 + Gemini Decision 2):**
   ```bash
   # Terminal 1:
   python3 axiom_main.py --mode serve

   # Terminal 2 (start in Paper mode, then --demo, then --live):
   python3 mt5_cli.py trader
   python3 mt5_cli.py trader --demo
   ```
4. **Watch live status or emergency-halt anytime:**
   ```bash
   python3 mt5_cli.py trader --watch
   python3 mt5_cli.py trader --halt
   ```
5. **Retrain with broker `OrderHistory` telemetry:**
   ```bash
   python3 axiom_main.py --mode retrain --journal ~/.mt5cli/trader_journal.json
   ```
