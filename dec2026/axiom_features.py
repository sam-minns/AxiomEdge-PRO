#!/usr/bin/env python3
"""axiom_features.py - V210 Updated DataLoader, MT5 Gateway Ingest, Causal FeatureEngineer & Labelers."""

import hashlib
import inspect
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import hilbert

from axiom_config import ConfigModel, HURST_AVAILABLE, compute_Hc, logger, njit


def mt5_connect_and_get_token() -> Tuple[str, str]:
    mt5_url = (os.getenv("MT5_API_URL") or "https://mt5.mtapi.io").rstrip("/")
    user, pwd = os.getenv("MT5_USER"), os.getenv("MT5_PASSWORD")
    server, host, port = os.getenv("MT5_SERVER"), os.getenv("MT5_HOST"), os.getenv("MT5_PORT", "443")
    if not user or not pwd:
        raise RuntimeError("MT5_USER and MT5_PASSWORD must be set in .env for MT5 gateway access")
    for attempt in range(1, 4):
        try:
            if server:
                r = requests.get(f"{mt5_url}/ConnectEx", params={"user": user, "password": pwd, "server": server}, timeout=60)
            else:
                r = requests.get(f"{mt5_url}/Connect", params={"user": user, "password": pwd, "host": host, "port": port}, timeout=60)
            r.raise_for_status()
            tok = r.json() if r.text.strip().startswith('"') else r.text.strip()
            if isinstance(tok, str) and len(tok) >= 8:
                return mt5_url, tok
            raise RuntimeError(f"Unexpected Connect response: {r.text[:200]}")
        except Exception as e:
            logger.warning(f"MT5 connect attempt {attempt}/3 failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError("Failed to connect to MT5 gateway after 3 attempts")


@njit(cache=True)
def _triple_barrier_numba(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, atr: np.ndarray,
                          tp_mult: float, sl_mult: float, lookahead: int) -> np.ndarray:
    n = len(closes)
    outcomes = np.zeros(n, dtype=np.int8)
    for i in range(n - lookahead):
        a = atr[i]
        if np.isnan(a) or a <= 1e-9:
            continue
        tp_dist, sl_dist, c = a * tp_mult, a * sl_mult, closes[i]
        tp_l, sl_l = c + tp_dist, c - sl_dist
        tp_s, sl_s = c - tp_dist, c + sl_dist
        ft_l, fs_l, ft_s, fs_s = lookahead + 1, lookahead + 1, lookahead + 1, lookahead + 1
        for j in range(1, lookahead + 1):
            h, l = highs[i + j], lows[i + j]
            if ft_l > lookahead and h >= tp_l: ft_l = j
            if fs_l > lookahead and l <= sl_l: fs_l = j
            if ft_s > lookahead and l <= tp_s: ft_s = j
            if fs_s > lookahead and h >= sl_s: fs_s = j
        long_win = ft_l < fs_l and ft_l <= lookahead
        short_win = ft_s < fs_s and ft_s <= lookahead
        if long_win and not short_win:
            outcomes[i] = 1
        elif short_win and not long_win:
            outcomes[i] = -1
    return outcomes


@njit(cache=True)
def _triple_barrier_meta_numba(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, atr: np.ndarray,
                               primary_sig: np.ndarray, tp_mult: float, sl_mult: float,
                               lookahead: int, min_ret: float) -> np.ndarray:
    n = len(closes)
    outcomes = np.zeros(n, dtype=np.int8)
    for i in range(n - lookahead):
        sig = primary_sig[i]
        if sig == 0:
            continue
        a = atr[i]
        c = closes[i]
        if np.isnan(a) or a <= 1e-9 or c <= 1e-9:
            continue
        tp_dist, sl_dist = a * tp_mult, a * sl_mult
        if (tp_dist / c) <= min_ret:
            continue
        ft, fs = lookahead + 1, lookahead + 1
        if sig > 0:
            tp_lvl, sl_lvl = c + tp_dist, c - sl_dist
            for j in range(1, lookahead + 1):
                if ft > lookahead and highs[i + j] >= tp_lvl: ft = j
                if fs > lookahead and lows[i + j] <= sl_lvl: fs = j
        else:
            tp_lvl, sl_lvl = c - tp_dist, c + sl_dist
            for j in range(1, lookahead + 1):
                if ft > lookahead and lows[i + j] <= tp_lvl: ft = j
                if fs > lookahead and highs[i + j] >= sl_lvl: fs = j
        if ft < fs and ft <= lookahead:
            outcomes[i] = 1
    return outcomes


@njit(cache=True)
def _hurst_rs_numba(prices: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    n = len(prices)
    h_out, c_out = np.full(n, np.nan), np.full(n, np.nan)
    lags = np.array([4, 8, 16, 32])
    for i in range(window - 1, n):
        sub = prices[i - window + 1 : i + 1]
        if np.any(np.isnan(sub)):
            continue
        rs_vals = np.empty(len(lags))
        valid = True
        for li in range(len(lags)):
            lag = lags[li]
            if lag >= window:
                valid = False
                break
            n_chunks, rs_sum, cnt = window // lag, 0.0, 0
            for ci in range(n_chunks):
                chunk = sub[ci * lag : (ci + 1) * lag]
                cum = np.cumsum(chunk - np.mean(chunk))
                r = np.max(cum) - np.min(cum)
                s = np.std(chunk)
                if s > 1e-12 and r > 0.0:
                    rs_sum += r / s
                    cnt += 1
            if cnt == 0 or rs_sum <= 0.0:
                valid = False
                break
            rs_vals[li] = np.log(rs_sum / cnt)
        if not valid:
            continue
        x = np.log(lags.astype(np.float64))
        xm, ym = np.mean(x), np.mean(rs_vals)
        denom = np.sum((x - xm) ** 2)
        if denom > 1e-12:
            slope = np.sum((x - xm) * (rs_vals - ym)) / denom
            h_out[i] = slope
            c_out[i] = np.exp(ym - slope * xm)
    return h_out, c_out


class DataLoader:
    def __init__(self, config: ConfigModel):
        self.config = config

    def _parse_single_file(self, file_path: str, filename: str) -> Optional[pd.DataFrame]:
        try:
            symbol = filename.split("_")[0]
            with open(file_path, encoding="utf-8") as fh:
                first_line = fh.readline()
            df = pd.read_csv(file_path, delimiter="\t" if "\t" in first_line else ",")
            df.columns = [c.upper().replace("<", "").replace(">", "") for c in df.columns]
            date_col = next((c for c in df.columns if "DATE" in c or "TIMESTAMP" in c), None)
            time_col = next((c for c in df.columns if c == "TIME"), None)
            if date_col and time_col:
                df["Timestamp"] = pd.to_datetime(df[date_col] + " " + df[time_col], errors="coerce")
            elif date_col:
                df["Timestamp"] = pd.to_datetime(df[date_col], errors="coerce")
            else:
                return None
            df.dropna(subset=["Timestamp"], inplace=True)
            df.set_index("Timestamp", inplace=True)
            col_map = {c: c.capitalize() for c in df.columns if c.lower() in ["open", "high", "low", "close", "tickvol", "volume", "spread"]}
            df.rename(columns=col_map, inplace=True)
            vol_col = "Volume" if "Volume" in df.columns else "Tickvol"
            df.rename(columns={vol_col: "RealVolume"}, inplace=True, errors="ignore")
            df["Symbol"] = symbol
            if "RealVolume" not in df.columns:
                df["RealVolume"] = 0
            df["RealVolume"] = pd.to_numeric(df["RealVolume"], errors="coerce").fillna(0).astype("int32")
            for col in ("Open", "High", "Low", "Close"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
            df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
            return df[~df.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            logger.error(f"Failed to load {filename}: {e}")
            return None

    def load_and_parse_data(self, filenames: List[str]) -> Tuple[Optional[Dict[str, pd.DataFrame]], List[str]]:
        logger.info("-> Stage 1: Loading and Preparing Multi-Timeframe Data...")
        data_by_tf = defaultdict(list)
        for filename in filenames:
            path = os.path.join(self.config.BASE_PATH, filename)
            if os.path.exists(path):
                df = self._parse_single_file(path, filename)
                if df is not None and not df.empty:
                    tf = filename.split("_")[1].split(".")[0].upper()
                    data_by_tf[tf].append(df)
        processed = {tf: pd.concat(dfs).sort_index() for tf, dfs in data_by_tf.items() if dfs}
        return (processed, list(processed.keys())) if processed else (None, [])

    @staticmethod
    def ingest_from_mt5_gateway(base_path: str, symbols: Optional[List[str]] = None,
                                days_m15: int = 180, days_h1: int = 365, days_daily: int = 730) -> None:
        mt5_url, token = mt5_connect_and_get_token()
        try:
            if not symbols:
                all_syms = requests.get(f"{mt5_url}/SymbolList", params={"id": token}, timeout=30).json()
                symbols = [s for s in all_syms if s in ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "XAUUSD", "US30")][:10] or all_syms[:6]
            tf_specs = [("M15", 15, days_m15, 30), ("H1", 60, days_h1, 90), ("DAILY", 1440, days_daily, 365)]
            now = datetime.now(timezone.utc)
            for sym in symbols:
                for tf_name, tf_min, lookback, chunk_days in tf_specs:
                    chunks, cursor = [], now - timedelta(days=lookback)
                    while cursor < now:
                        nxt = min(now, cursor + timedelta(days=chunk_days))
                        r = requests.get(f"{mt5_url}/PriceHistory", params={
                            "id": token, "symbol": sym, "timeFrame": tf_min,
                            "from": cursor.strftime("%Y-%m-%dT%H:%M:%S"), "to": nxt.strftime("%Y-%m-%dT%H:%M:%S")
                        }, timeout=60)
                        bars = r.json() if r.ok else []
                        if isinstance(bars, list) and bars:
                            chunks.extend(bars)
                        cursor = nxt
                    if len(chunks) < 20:
                        continue
                    chunks = chunks[:-1]  # Drop forming bar
                    out_df = pd.DataFrame([{
                        "Timestamp": b.get("time"), "Open": b.get("openPrice"), "High": b.get("highPrice"),
                        "Low": b.get("lowPrice"), "Close": b.get("closePrice"),
                        "Tickvol": b.get("tickVolume") or b.get("volume") or 0,
                    } for b in chunks if b.get("time")]).drop_duplicates(subset=["Timestamp"]).sort_values("Timestamp")
                    out_path = os.path.join(base_path, f"{sym}_{tf_name}.csv")
                    out_df.to_csv(out_path, index=False)
                    logger.info(f"Ingested {len(out_df)} bars -> {out_path}")
        finally:
            try:
                requests.get(f"{mt5_url}/Disconnect", params={"id": token}, timeout=10)
            except Exception:
                pass


class FeatureEngineer:
    TIMEFRAME_MAP = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440, "DAILY": 1440}

    def __init__(self, config: ConfigModel, timeframe_roles: Dict[str, Optional[str]], playbook: Optional[Dict] = None):
        self.config = config
        self.roles = timeframe_roles
        self.playbook = playbook or {}

    @staticmethod
    def _apply_kalman_filter(series: pd.Series, q: float = 1e-4, r: float = 1e-2) -> pd.Series:
        """Causal 1D forward Kalman filter (replaces two-pass future-leaking kf.smooth)."""
        arr = series.ffill().to_numpy(dtype=np.float64)
        out = np.full(len(arr), np.nan)
        x, p = np.nan, 1.0
        for i, z in enumerate(arr):
            if np.isnan(z):
                continue
            if np.isnan(x):
                x = z; out[i] = x; continue
            p_pred = p + q
            k = p_pred / (p_pred + r)
            x = x + k * (z - x)
            p = (1.0 - k) * p_pred
            out[i] = x
        return pd.Series(out, index=series.index)

    @staticmethod
    def _calc_rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
        return 100.0 - (100.0 / (1.0 + gain / loss.replace(0, 1e-9)))

    @staticmethod
    def _calculate_kama_manual(series: pd.Series, n: int = 10, pow1: int = 2, pow2: int = 30) -> pd.Series:
        change = (series - series.shift(n)).abs()
        vol = series.diff().abs().rolling(n).sum()
        er = (change / vol.replace(0, np.nan)).fillna(0.0)
        sc = (er * (2.0 / (pow1 + 1) - 2.0 / (pow2 + 1)) + 2.0 / (pow2 + 1)) ** 2
        vals, sc_vals = series.to_numpy(dtype=np.float64), sc.to_numpy(dtype=np.float64)
        kama = np.full(len(vals), np.nan)
        first = series.first_valid_index()
        if first is None:
            return pd.Series(kama, index=series.index)
        pos = series.index.get_loc(first)
        kama[pos] = vals[pos]
        for i in range(pos + 1, len(vals)):
            kama[i] = kama[i - 1] if np.isnan(vals[i]) else kama[i - 1] + sc_vals[i] * (vals[i] - kama[i - 1])
        return pd.Series(kama, index=series.index)

    def _add_higher_tf_context(self, base_df: pd.DataFrame, higher_tf_df: Optional[pd.DataFrame], tf_name: str) -> pd.DataFrame:
        """Strictly causal higher-TF merge: shifts completed higher-TF bar by +1 bar before merge_asof."""
        if higher_tf_df is None or higher_tf_df.empty:
            return base_df
        htf = higher_tf_df.sort_index().copy()
        tr = pd.concat([htf["High"] - htf["Low"], (htf["High"] - htf["Close"].shift(1)).abs(), (htf["Low"] - htf["Close"].shift(1)).abs()], axis=1).max(axis=1)
        htf["ATR"] = tr.ewm(alpha=1.0 / 14, adjust=False).mean()
        htf["RSI"] = self._calc_rsi_series(htf["Close"], 14)

        shifted = pd.DataFrame({
            f"{tf_name}_ctx_Close": htf["Close"].shift(1),
            f"{tf_name}_ctx_High": htf["High"].shift(1),
            f"{tf_name}_ctx_Low": htf["Low"].shift(1),
            f"{tf_name}_ctx_ATR": htf["ATR"].shift(1),
            f"{tf_name}_ctx_ATR_pct": (htf["ATR"] / htf["Close"].replace(0, np.nan)).shift(1),
            f"{tf_name}_ctx_RSI": htf["RSI"].shift(1),
            f"{tf_name}_ctx_Trend": np.sign(htf["Close"].diff(2)).shift(1).fillna(0.0),
        }, index=htf.index).dropna(how="all")
        if shifted.empty:
            return base_df
        merged = pd.merge_asof(base_df.reset_index().sort_values("Timestamp"), shifted.reset_index().sort_values("Timestamp"), on="Timestamp", direction="backward")
        return merged.set_index("Timestamp")

    def _calculate_dynamic_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes dynamic Bollinger & RSI on contiguous bars first, then maps by regime."""
        vol_reg = pd.cut(df["market_volatility_index"], bins=[-0.1, 0.3, 0.7, 1.1], labels=["LowVolatility", "Default", "HighVolatility"]).astype(str).fillna("Default")
        trd_reg = pd.cut(df["hurst_exponent"], bins=[-0.1, 0.4, 0.6, 1.1], labels=["Ranging", "Default", "Trending"]).astype(str).fillna("Default")
        df["market_regime_str"] = vol_reg + "_" + trd_reg
        df["market_regime"] = pd.factorize(df["market_regime_str"])[0]

        bb_up = pd.Series(np.nan, index=df.index)
        bb_lo = pd.Series(np.nan, index=df.index)
        bb_w = pd.Series(np.nan, index=df.index)
        bb_pos = pd.Series(np.nan, index=df.index)
        rsi_dyn = pd.Series(np.nan, index=df.index)

        for name, p in self.config.DYNAMIC_INDICATOR_PARAMS.items():
            ma = df["Close"].rolling(p["bollinger_period"]).mean()
            std = df["Close"].rolling(p["bollinger_period"]).std()
            up, lo = ma + std * p["bollinger_std_dev"], ma - std * p["bollinger_std_dev"]
            w = (up - lo) / ma.replace(0, np.nan)
            pos = (df["Close"] - lo) / (up - lo).replace(0, np.nan)
            r = self._calc_rsi_series(df["Close"], p["rsi_period"])
            mask = (df["market_regime_str"] == name) if name != "Default" else bb_w.isna()
            bb_up, bb_lo, bb_w, bb_pos, rsi_dyn = bb_up.where(~mask, up), bb_lo.where(~mask, lo), bb_w.where(~mask, w), bb_pos.where(~mask, pos), rsi_dyn.where(~mask, r)

        df["bollinger_upper"], df["bollinger_lower"] = bb_up, bb_lo
        df["bollinger_bandwidth"], df["bollinger_pos"], df["RSI"] = bb_w, bb_pos, rsi_dyn
        return df

    def _process_single_symbol_stack(self, symbol_data_by_tf: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        base_df = symbol_data_by_tf.get(self.roles["base"])
        if base_df is None or base_df.empty or len(base_df) < 120:
            return pd.DataFrame()

        df = base_df.copy()
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.duplicated(keep="last")].sort_index()

        # ATR & Dimensionless NATR
        tr = pd.concat([df["High"] - df["Low"], (df["High"] - df["Close"].shift(1)).abs(), (df["Low"] - df["Close"].shift(1)).abs()], axis=1).max(axis=1)
        df["ATR"] = tr.ewm(alpha=1.0 / 14, adjust=False).mean()
        df["NATR"] = df["ATR"] / df["Close"].replace(0, np.nan)

        # Trailing volatility rank (causal) & Numba Hurst
        df["realized_volatility"] = df["Close"].pct_change().rolling(14).std() * np.sqrt(252 * 24 * 4)
        df["market_volatility_index"] = df["realized_volatility"].rolling(500, min_periods=30).rank(pct=True).fillna(0.5)
        h_arr, c_arr = _hurst_rs_numba(df["Close"].to_numpy(dtype=np.float64), 100)
        df["hurst_exponent"] = pd.Series(h_arr, index=df.index).fillna(0.5)
        df["hurst_intercept"] = pd.Series(c_arr, index=df.index).fillna(1.0)

        # EMAs & Corrected Wilder ADX
        df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
        df["dist_ema20_atr"] = (df["Close"] - df["EMA_20"]) / df["ATR"].replace(0, np.nan)
        df["ema_spread_atr"] = (df["EMA_20"] - df["EMA_50"]) / df["ATR"].replace(0, np.nan)

        up_m, dn_m = df["High"].diff(), -df["Low"].diff()
        plus_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df.index)
        plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14, adjust=False).mean() / df["ATR"].replace(0, np.nan))
        minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14, adjust=False).mean() / df["ATR"].replace(0, np.nan))
        df["ADX"] = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).ewm(alpha=1.0 / 14, adjust=False).mean()
        df["market_trend_strength"] = (df["ADX"] / 50.0).clip(0.0, 1.0)

        # MACD & Stochastic & Momentum
        macd = df["Close"].ewm(span=12, adjust=False).mean() - df["Close"].ewm(span=26, adjust=False).mean()
        macd_sig = macd.ewm(span=9, adjust=False).mean()
        df["MACD"], df["MACD_signal"], df["MACD_hist"] = macd, macd_sig, macd - macd_sig
        df["MACD_atr"] = macd / df["ATR"].replace(0, np.nan)
        df["MACD_hist_atr"] = df["MACD_hist"] / df["ATR"].replace(0, np.nan)

        lk, hk = df["Low"].rolling(self.config.STOCHASTIC_PERIOD).min(), df["High"].rolling(self.config.STOCHASTIC_PERIOD).max()
        df["stoch_k"] = 100.0 * ((df["Close"] - lk) / (hk - lk).replace(0, np.nan))
        df["momentum_10"] = df["Close"].pct_change(10)
        df["momentum_20"] = df["Close"].pct_change(20)

        # Contiguous Dynamic Indicators & Causal Kalman Smoothing
        df = self._calculate_dynamic_indicators(df)
        df["RSI_kalman"] = self._apply_kalman_filter(df["RSI"])
        df["ADX_kalman"] = self._apply_kalman_filter(df["ADX"])
        df["stoch_k_kalman"] = self._apply_kalman_filter(df["stoch_k"])

        # Pullbacks & Divergence
        df["is_bullish_pullback"] = ((df["ADX"] > 20) & (df["EMA_20"] > df["EMA_50"]) & (df["Close"] < df["EMA_20"]) & (df["RSI"] < 60)).astype(np.int8)
        df["is_bearish_pullback"] = ((df["ADX"] > 20) & (df["EMA_20"] < df["EMA_50"]) & (df["Close"] > df["EMA_20"]) & (df["RSI"] > 40)).astype(np.int8)
        df["is_bearish_divergence"] = ((df["Close"] == df["Close"].rolling(14).max()) & (df["RSI"] < df["RSI"].rolling(14).max())).astype(np.int8)
        df["is_bullish_divergence"] = ((df["Close"] == df["Close"].rolling(14).min()) & (df["RSI"] > df["RSI"].rolling(14).min())).astype(np.int8)

        # Microstructure, Gaps, KAMA, Parkinson Vol
        cr = (df["High"] - df["Low"]).abs()
        disp_th = cr.rolling(self.config.DISPLACEMENT_PERIOD).std() * self.config.DISPLACEMENT_STRENGTH
        df["green_displacement"] = ((cr > disp_th) & (df["Close"] > df["Open"])).astype(np.int8)
        df["red_displacement"] = ((cr > disp_th) & (df["Close"] < df["Open"])).astype(np.int8)
        df["is_bullish_gap"] = (df["High"].shift(self.config.GAP_DETECTION_LOOKBACK) < df["Low"]).astype(np.int8)
        df["is_bearish_gap"] = (df["High"] < df["Low"].shift(self.config.GAP_DETECTION_LOOKBACK)).astype(np.int8)
        df["candle_way"] = np.sign(df["Close"] - df["Open"]).fillna(0)
        df["filling_ratio"] = ((df["Close"] - df["Open"]).abs() / cr.replace(0, np.nan)).fillna(0.0)

        fk = self._calculate_kama_manual(df["Close"], n=self.config.KAMA_REGIME_FAST)
        sk = self._calculate_kama_manual(df["Close"], n=self.config.KAMA_REGIME_SLOW)
        df["kama_trend"] = np.sign(fk - sk).fillna(0.0)
        df["kama_spread_atr"] = (fk - sk) / df["ATR"].replace(0, np.nan)
        df["volatility_parkinson"] = np.sqrt((np.log(df["High"] / df["Low"].replace(0, np.nan)) ** 2).fillna(0.0).rolling(self.config.PARKINSON_VOLATILITY_WINDOW).sum() / (4 * self.config.PARKINSON_VOLATILITY_WINDOW * np.log(2)))

        # Higher-TF Context (Strictly Shifted)
        if self.roles.get("medium"):
            df = self._add_higher_tf_context(df, symbol_data_by_tf.get(self.roles["medium"]), "H1")
        if self.roles.get("high"):
            df = self._add_higher_tf_context(df, symbol_data_by_tf.get(self.roles["high"]), "DAILY")

        # Normalized & Classic Contextual Features
        df["pct_change"] = df["Close"].pct_change()
        df["overnight_gap_pct"] = df["Open"].pct_change()
        df["candle_body_size"] = (df["Close"] - df["Open"]).abs()
        df["candle_body_size_vs_atr"] = df["candle_body_size"] / df["ATR"].replace(0, np.nan)
        if "DAILY_ctx_ATR" in df.columns:
            df["atr_vs_daily_atr"] = df["ATR"] / df["DAILY_ctx_ATR"].replace(0, np.nan)
            df["atr_ratio_short_long"] = df["atr_vs_daily_atr"]
        df["RSI_zscore"] = (df["RSI"] - df["RSI"].rolling(20).mean()) / df["RSI"].rolling(20).std().replace(0, np.nan)
        vol_ma = df["RealVolume"].rolling(20).mean().replace(0, np.nan)
        df["volume_ma_ratio"] = (df["RealVolume"] / vol_ma).fillna(1.0)
        df["Close_velocity"] = df["Close"].diff() / df["ATR"].replace(0, np.nan)
        df["Close_acceleration"] = df["Close_velocity"].diff()
        df["volume_velocity"] = df["RealVolume"].diff() / vol_ma
        df["volume_acceleration"] = df["volume_velocity"].diff()

        log_ret = np.log(df["Close"] / df["Close"].shift(1).replace(0, np.nan))
        df["returns_skew"] = log_ret.rolling(20).skew()
        df["returns_kurtosis"] = log_ret.rolling(20).kurt()
        df["return_q25"], df["return_q75"] = log_ret.rolling(50).quantile(0.25), log_ret.rolling(50).quantile(0.75)
        df["return_iqr"] = df["return_q75"] - df["return_q25"]

        df["ohlc_range"] = cr
        df["close_to_high"] = (df["High"] - df["Close"]) / cr.replace(0, np.nan)
        df["close_to_low"] = (df["Close"] - df["Low"]) / cr.replace(0, np.nan)
        clv = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / cr.replace(0, np.nan)).fillna(0.0)
        df["AD_line"] = (clv * df["RealVolume"]).cumsum()
        df["AD_line_slope"] = df["AD_line"].diff(5) / (vol_ma * 5).replace(0, np.nan)
        df["price_vol_corr"] = df["pct_change"].rolling(20).corr(df["RealVolume"]).fillna(0.0)
        df["mad"] = (df["Close"] - df["Close"].rolling(20).mean()).abs().rolling(20).mean() / df["ATR"].replace(0, np.nan)

        # Vectorized OLS Slope & FFT & Entropy
        arr_c = df["Close"].to_numpy(dtype=np.float64)
        beta_arr, f_arr, a_arr = np.full(len(arr_c), np.nan), np.full(len(arr_c), np.nan), np.full(len(arr_c), np.nan)
        if len(arr_c) >= 20:
            x = np.arange(20, dtype=np.float64); xm = x.mean(); den = np.sum((x - xm) ** 2)
            wv = sliding_window_view(arr_c, 20)
            beta_arr[19:] = (np.sum((wv - wv.mean(axis=1, keepdims=True)) * (x - xm), axis=1) / den) / np.maximum(arr_c[19:], 1e-9)
        if len(arr_c) >= 50:
            wv = sliding_window_view(arr_c, 50)
            fv = np.abs(np.fft.rfft(wv - wv.mean(axis=1, keepdims=True), axis=1))
            fv[:, 0] = 0.0
            idx = np.argmax(fv, axis=1)
            f_arr[49:] = np.fft.rfftfreq(50)[idx]
            a_arr[49:] = fv[np.arange(len(idx)), idx] / (50.0 * np.maximum(arr_c[49:], 1e-9))
        df["rolling_beta"], df["fft_dom_freq"], df["fft_dom_amp"] = beta_arr, f_arr, a_arr

        r_arr = df["pct_change"].fillna(0.0).to_numpy(dtype=np.float64)
        ent = np.full(len(r_arr), np.nan)
        if len(r_arr) >= 30:
            wv = sliding_window_view(r_arr, 30)
            for k in range(len(wv)):
                h, _ = np.histogram(wv[k], bins=10)
                p = h[h > 0] / 30.0
                ent[k + 29] = -np.sum(p * np.log2(p))
        df["shannon_entropy"] = ent

        # Hawkes, Liquidity (Corwin-Schultz), Order Flow, Depth, Time, CUSUM
        df["volatility_hawkes"] = (df["ATR"].diff().clip(lower=0) / df["ATR"].replace(0, np.nan)).ewm(alpha=1.0 - self.config.HAWKES_KAPPA, adjust=False).mean()
        safe = df[df["High"] >= df["Low"]]
        beta_cs = (np.log(safe["High"] / safe["Low"].replace(0, np.nan)) ** 2).rolling(2).sum()
        gamma_cs = np.log(safe["High"].rolling(2).max() / safe["Low"].rolling(2).min().replace(0, np.nan)) ** 2
        den_cs = 3.0 - 2.0 * np.sqrt(2.0)
        alpha_cs = (np.sqrt(2.0 * beta_cs) - np.sqrt(beta_cs)) / den_cs - np.sqrt(gamma_cs / den_cs)
        df["estimated_spread"] = (2.0 * (np.exp(alpha_cs) - 1.0) / (1.0 + np.exp(alpha_cs))).reindex(df.index).fillna(0.0)
        df["illiquidity_ratio"] = df["estimated_spread"] / df["ATR"].replace(0, np.nan)

        df["tick_rule_direction"] = np.sign(df["Close"].diff()).replace(0, np.nan).ffill().fillna(0.0)
        sv = df["tick_rule_direction"] * df["RealVolume"]
        df["volume_imbalance_5"] = (sv.rolling(5).sum() / (vol_ma * 5).replace(0, np.nan)).fillna(0.0)
        df["volume_imbalance_20"] = (sv.rolling(20).sum() / (vol_ma * 20).replace(0, np.nan)).fillna(0.0)
        df["depth_proxy_filling_ratio"] = df["filling_ratio"]
        df["upper_shadow_pressure"] = (df["High"] - df[["Close", "Open"]].max(axis=1)) / cr.replace(0, np.nan)
        df["lower_shadow_pressure"] = (df[["Close", "Open"]].min(axis=1) - df["Low"]) / cr.replace(0, np.nan)
        df["wick_to_body_ratio"] = ((df["High"] - df[["Close", "Open"]].max(axis=1)) + (df[["Close", "Open"]].min(axis=1) - df["Low"])) / df["candle_body_size"].replace(0, np.nan)

        df["hour"], df["day_of_week"] = df.index.hour, df.index.dayofweek
        df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * df["hour"] / 24.0), np.cos(2 * np.pi * df["hour"] / 24.0)
        df["is_asian_session"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(np.int8)
        df["is_london_session"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(np.int8)
        df["is_ny_session"] = ((df["hour"] >= 16) | (df["hour"] < 0)).astype(np.int8)

        # Rolling causal CUSUM
        std_r = (log_ret - log_ret.rolling(100).mean()) / log_ret.rolling(100).std().replace(0, np.nan)
        cusum_arr = std_r.fillna(0.0).to_numpy(dtype=np.float64)
        cb = np.zeros(len(cusum_arr), dtype=np.int8)
        if len(cusum_arr) >= 100:
            wv = sliding_window_view(cusum_arr, 100)
            cs = np.cumsum(wv, axis=1)
            cb[99:] = ((np.max(cs, axis=1) - np.min(cs, axis=1)) > 5.0).astype(np.int8)
        df["structural_break_cusum"] = cb

        # Meta interaction features
        df["rsi_x_bolli"] = df["RSI"] * df["bollinger_bandwidth"]
        df["adx_x_vol_rank"] = df["ADX"] * df["market_volatility_index"]
        df["hurst_x_adx"] = df["hurst_exponent"] * df["ADX"]
        df["hurst_intercept_x_adx"] = df["hurst_intercept"] * df["ADX"]
        df["hurst_intercept_x_atr"] = df["hurst_intercept"] * df["NATR"]
        df.drop(columns=["market_regime_str"], errors="ignore", inplace=True)
        return df

    def create_feature_stack(self, data_by_tf: Dict[str, pd.DataFrame], add_noise_probes: bool = True) -> pd.DataFrame:
        logger.info("-> Stage 2: Engineering Causal Multi-Timeframe Features...")
        base_tf = self.roles["base"]
        if base_tf not in data_by_tf:
            return pd.DataFrame()
        dfs = []
        for sym in data_by_tf[base_tf]["Symbol"].unique():
            sym_dict = {tf: df[df["Symbol"] == sym].copy() for tf, df in data_by_tf.items()}
            proc = self._process_single_symbol_stack(sym_dict)
            if not proc.empty:
                dfs.append(proc.reset_index())
        if not dfs:
            return pd.DataFrame()

        final_df = pd.concat(dfs, ignore_index=True)
        final_df.drop_duplicates(subset=["Timestamp", "Symbol"], keep="last", inplace=True)
        final_df.sort_values(["Timestamp", "Symbol"], inplace=True)
        final_df["relative_performance"] = final_df["pct_change"] - final_df.groupby("Timestamp")["pct_change"].transform("mean")

        if add_noise_probes:
            rng = np.random.default_rng(42)
            final_df["noise_1"] = rng.normal(0.0, 1.0, len(final_df))
            final_df["noise_2"] = rng.uniform(-1.0, 1.0, len(final_df))

        final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        final_df.dropna(subset=["ATR", "RSI", "ADX"], inplace=True)
        final_df.set_index("Timestamp", inplace=True)
        final_df.sort_index(inplace=True)
        logger.info(f"[SUCCESS] Causal feature stack built: {final_df.shape}")
        return final_df

    def apply_discovered_features(self, df: pd.DataFrame, discovered_patterns: List[Dict]) -> pd.DataFrame:
        if not discovered_patterns:
            return df
        df_copy = df.copy()
        for i, pat in enumerate(discovered_patterns):
            name = pat.get("pattern_name", f"alpha_pattern_{i + 1}")
            expr = pat.get("pandas_expr")
            if expr and re.match(r"^[A-Za-z0-9_\s\.\+\-\*/&\|<>=\(\)!]+$", expr) and "__" not in expr:
                try:
                    df_copy[name] = df_copy.eval(expr, engine="python").fillna(False).astype(np.int8)
                    continue
                except Exception:
                    pass
            df_copy[name] = 0
        return df_copy

    # --- All V210 Labeling Methods (Numba-accelerated & Fixed) ---
    def generate_labels(self, df: pd.DataFrame, labeling_params: Dict[str, Any]) -> pd.DataFrame:
        tp = float(labeling_params.get("tp_multiplier", self.config.TP_ATR_MULTIPLIER))
        sl = float(labeling_params.get("sl_multiplier", self.config.SL_ATR_MULTIPLIER))
        lk = int(labeling_params.get("lookahead_candles", self.config.LOOKAHEAD_CANDLES))
        groups = []
        for _, grp in df.groupby("Symbol", sort=False):
            g = grp.copy()
            g["target"] = _triple_barrier_numba(g["Close"].to_numpy(np.float64), g["High"].to_numpy(np.float64), g["Low"].to_numpy(np.float64), g["ATR"].to_numpy(np.float64), tp, sl, lk) if len(g) >= lk + 5 else 0
            groups.append(g)
        return pd.concat(groups).sort_index() if groups else pd.DataFrame()

    def label_standard(self, df: pd.DataFrame, lookahead: int) -> pd.DataFrame:
        return self.generate_labels(df, {"tp_multiplier": self.config.TP_ATR_MULTIPLIER, "sl_multiplier": self.config.SL_ATR_MULTIPLIER, "lookahead_candles": lookahead})

    def label_meta(self, df: pd.DataFrame, lookahead: int) -> pd.DataFrame:
        groups = []
        for _, grp in df.groupby("Symbol", sort=False):
            g = grp.copy()
            if "primary_model_signal" not in g.columns or len(g) < lookahead + 5:
                g["target"] = 0
            else:
                g["target"] = _triple_barrier_meta_numba(
                    g["Close"].to_numpy(np.float64), g["High"].to_numpy(np.float64), g["Low"].to_numpy(np.float64),
                    g["ATR"].to_numpy(np.float64), g["primary_model_signal"].to_numpy(np.int8),
                    self.config.TP_ATR_MULTIPLIER, self.config.SL_ATR_MULTIPLIER, lookahead, self.config.LABEL_MIN_RETURN_PCT
                )
            groups.append(g)
        return pd.concat(groups).sort_index() if groups else pd.DataFrame()

    def label_volatility_adjusted(self, df: pd.DataFrame, lookahead: int) -> pd.DataFrame:
        groups = []
        for _, grp in df.groupby("Symbol", sort=False):
            g = grp.copy()
            if len(g) < lookahead + 5:
                g["target"] = 0; groups.append(g); continue
            c, h, l, a, vr = g["Close"].to_numpy(np.float64), g["High"].to_numpy(np.float64), g["Low"].to_numpy(np.float64), g["ATR"].to_numpy(np.float64), g["market_volatility_index"].to_numpy(np.float64)
            hi_t = _triple_barrier_numba(c, h, l, a, 1.5, 1.0, lookahead)
            lo_t = _triple_barrier_numba(c, h, l, a, 3.0, 2.0, lookahead)
            md_t = _triple_barrier_numba(c, h, l, a, 2.0, 1.5, lookahead)
            g["target"] = np.where(vr > 0.7, hi_t, np.where(vr < 0.3, lo_t, md_t))
            groups.append(g)
        return pd.concat(groups).sort_index() if groups else pd.DataFrame()

    def label_regime_aware(self, df: pd.DataFrame, lookahead: int) -> pd.DataFrame:
        labeled = self.label_standard(df, lookahead)
        valid = (labeled["market_trend_strength"] > 0.45) & (labeled["market_volatility_index"] < 0.85)
        labeled["target"] = np.where(valid, labeled["target"], 0)
        return labeled

    def label_signal_pressure(self, df: pd.DataFrame, lookahead: int, long_quantile: float = 0.90, short_quantile: float = 0.10) -> pd.DataFrame:
        groups = []
        for _, grp in df.groupby("Symbol", sort=False):
            g = grp.copy()
            fut_ret = np.log(g["Close"].shift(-lookahead) / g["Close"].replace(0, np.nan))
            vol_est = (g["ATR"] / g["Close"].replace(0, np.nan)) * np.sqrt(lookahead)
            g["signal_pressure"] = (fut_ret / vol_est.replace(0, np.nan)).fillna(0.0)
            nz = g["signal_pressure"][g["signal_pressure"] != 0]
            if len(nz) > 20:
                lt, st = nz.quantile(long_quantile), nz.quantile(short_quantile)
                g["target"] = np.where(g["signal_pressure"] >= lt, 1, np.where(g["signal_pressure"] <= st, -1, 0))
            else:
                g["target"] = 0
            groups.append(g)
        return pd.concat(groups).sort_index() if groups else pd.DataFrame()


def determine_timeframe_roles(detected_tfs: List[str]) -> Dict[str, Optional[str]]:
    if not detected_tfs:
        raise ValueError("No timeframes detected from data files.")
    ordered = sorted(detected_tfs, key=lambda t: FeatureEngineer.TIMEFRAME_MAP.get(t.upper(), 99999))
    roles: Dict[str, Optional[str]] = {"base": ordered[0], "medium": None, "high": None}
    if len(ordered) == 2:
        roles["high"] = ordered[1]
    elif len(ordered) >= 3:
        roles["medium"], roles["high"] = ordered[1], ordered[2]
    return roles


def _generate_cache_metadata(config: ConfigModel, files: List[str], tf_roles: Dict, feature_engineer_class: type) -> Dict:
    file_meta = {}
    for fn in sorted(files):
        p = os.path.join(config.BASE_PATH, fn)
        if os.path.exists(p):
            st = os.stat(p)
            file_meta[fn] = {"mtime": st.st_mtime, "size": st.st_size}
    try:
        fe_hash = hashlib.sha256(inspect.getsource(feature_engineer_class).encode("utf-8")).hexdigest()
    except Exception:
        fe_hash = ""
    return {
        "files": file_meta,
        "params": {
            "script_sha256_hash": fe_hash,
            "TREND_FILTER_THRESHOLD": config.TREND_FILTER_THRESHOLD,
            "STOCHASTIC_PERIOD": config.STOCHASTIC_PERIOD,
            "HAWKES_KAPPA": config.HAWKES_KAPPA,
            "tf_roles": tf_roles,
            "DYNAMIC_INDICATOR_PARAMS": config.DYNAMIC_INDICATOR_PARAMS,
        },
    }
