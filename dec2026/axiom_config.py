#!/usr/bin/env python3
"""axiom_config.py - V210 Updated Configuration, Operating States, Ledgers & Gemini Decision 2."""

import json
import logging
import os
import pathlib
import random
import re
import sys
import time
import warnings
from datetime import date, datetime, timedelta
from enum import Enum
from json import JSONDecoder, JSONDecodeError
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from dotenv import load_dotenv

load_dotenv()
load_dotenv("ai-gateway.env")

import numpy as np
import optuna
import pandas as pd
import requests
from pydantic import BaseModel, DirectoryPath, Field, confloat, conint

# --- Optional Library Probes ---
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def wrapper(fn):
            return fn
        return wrapper

try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False

try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False

try:
    from hurst import compute_Hc
    HURST_AVAILABLE = True
except ImportError:
    HURST_AVAILABLE = False

try:
    from trexselector import trex
    TREX_AVAILABLE = True
except ImportError:
    TREX_AVAILABLE = False

try:
    from sktime.transformations.panel.rocket import MiniRocket
    MINIROCKET_AVAILABLE = True
except ImportError:
    MINIROCKET_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv
    from torch.optim import Adam
    GNN_AVAILABLE = True
except ImportError:
    GNN_AVAILABLE = False
    torch = nn = F = Data = GCNConv = Adam = None

VERSION = "210.2"
LOG_ANOMALY_SKIPS = False
LOG_PARTIAL_PROFITS = True

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

logger = logging.getLogger("ML_Trading_Framework")


def flush_loggers() -> None:
    for h in logging.getLogger().handlers:
        h.flush()
    for h in logger.handlers:
        h.flush()


def setup_logging() -> None:
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(ch)
    optuna.logging.set_verbosity(optuna.logging.WARNING)


class OperatingState(Enum):
    CONSERVATIVE_BASELINE = "Conservative Baseline"
    AGGRESSIVE_EXPANSION = "Aggressive Expansion"
    DRAWDOWN_CONTROL = "Drawdown Control"
    OPPORTUNISTIC_SURGE = "Opportunistic Surge"
    MAINTENANCE_DORMANCY = "Maintenance Dormancy"


class EarlyInterventionConfig(BaseModel):
    enabled: bool = True
    attempt_threshold: conint(ge=2) = 2
    min_profitability_for_f1_override: confloat(ge=0) = 3.0
    max_f1_override_value: confloat(ge=0.4, le=0.6) = 0.50


class ConfigModel(BaseModel):
    BASE_PATH: DirectoryPath
    REPORT_LABEL: str = f"ML_Framework_V{VERSION}"
    INITIAL_CAPITAL: confloat(gt=0) = 10000.0
    operating_state: OperatingState = OperatingState.CONSERVATIVE_BASELINE
    FEATURE_SELECTION_METHOD: str = "trex"  # 'trex' | 'mutual_info'

    OPTUNA_TRIALS: conint(gt=0) = 50
    MAX_TRAINING_RETRIES_PER_CYCLE: conint(ge=0) = 3
    CALCULATE_SHAP_VALUES: bool = True

    USE_STATIC_CONFIDENCE_GATE: bool = False
    STATIC_CONFIDENCE_GATE: confloat(ge=0.4, le=0.95) = 0.60
    MIN_EV_ATR_GATE: confloat(ge=-1.0, le=5.0) = 0.05

    TP_ATR_MULTIPLIER: confloat(gt=0.5, le=10.0) = 2.0
    SL_ATR_MULTIPLIER: confloat(gt=0.5, le=10.0) = 1.5
    LOOKAHEAD_CANDLES: conint(gt=0) = 64
    LABELING_METHOD: str = "standard"
    MIN_F1_SCORE_GATE: confloat(ge=0.25, le=0.75) = 0.42
    LABEL_MIN_RETURN_PCT: confloat(ge=0.0) = 0.001
    LABEL_MIN_EVENT_PCT: confloat(ge=0.01, le=0.5) = 0.02

    TRAINING_WINDOW: str = "365D"
    RETRAINING_FREQUENCY: str = "90D"
    FORWARD_TEST_GAP: str = "1D"

    MAX_DD_PER_CYCLE: confloat(ge=0.05, lt=1.0) = 0.25
    RISK_CAP_PER_TRADE_USD: confloat(gt=0) = 1000.0
    BASE_RISK_PER_TRADE_PCT: confloat(gt=0, lt=1) = 0.01
    MAX_CONCURRENT_TRADES: conint(ge=1, le=20) = 3
    USE_TIERED_RISK: bool = True
    RISK_PROFILE: str = "Medium"
    TIERED_RISK_CONFIG: Dict[int, Dict[str, Dict[str, Union[float, int]]]] = Field(
        default_factory=lambda: {
            2000:   {"Low": {"risk_pct": 0.010, "pairs": 1}, "Medium": {"risk_pct": 0.010, "pairs": 1}, "High": {"risk_pct": 0.010, "pairs": 1}},
            5000:   {"Low": {"risk_pct": 0.008, "pairs": 1}, "Medium": {"risk_pct": 0.012, "pairs": 1}, "High": {"risk_pct": 0.012, "pairs": 2}},
            10000:  {"Low": {"risk_pct": 0.006, "pairs": 2}, "Medium": {"risk_pct": 0.008, "pairs": 2}, "High": {"risk_pct": 0.010, "pairs": 2}},
            15000:  {"Low": {"risk_pct": 0.007, "pairs": 2}, "Medium": {"risk_pct": 0.009, "pairs": 2}, "High": {"risk_pct": 0.012, "pairs": 2}},
            25000:  {"Low": {"risk_pct": 0.008, "pairs": 2}, "Medium": {"risk_pct": 0.012, "pairs": 2}, "High": {"risk_pct": 0.016, "pairs": 2}},
            50000:  {"Low": {"risk_pct": 0.008, "pairs": 3}, "Medium": {"risk_pct": 0.012, "pairs": 3}, "High": {"risk_pct": 0.016, "pairs": 3}},
            100000: {"Low": {"risk_pct": 0.007, "pairs": 4}, "Medium": {"risk_pct": 0.010, "pairs": 4}, "High": {"risk_pct": 0.014, "pairs": 4}},
            int(9e9): {"Low": {"risk_pct": 0.005, "pairs": 6}, "Medium": {"risk_pct": 0.0075, "pairs": 6}, "High": {"risk_pct": 0.010, "pairs": 6}},
        }
    )
    STATE_BASED_CONFIG: Dict[OperatingState, Dict[str, Any]] = Field(
        default_factory=lambda: {
            OperatingState.CONSERVATIVE_BASELINE: {"max_dd_per_cycle": 0.15, "base_risk_pct": 0.0075, "max_concurrent_trades": 2, "confidence_gate_modifier": 1.0, "optimization_objective": ["maximize_f1", "maximize_log_trades"], "min_f1_gate": 0.40},
            OperatingState.AGGRESSIVE_EXPANSION:  {"max_dd_per_cycle": 0.30, "base_risk_pct": 0.0150, "max_concurrent_trades": 5, "confidence_gate_modifier": 1.0, "optimization_objective": ["maximize_pnl", "maximize_log_trades"], "min_f1_gate": 0.42},
            OperatingState.DRAWDOWN_CONTROL:      {"max_dd_per_cycle": 0.10, "base_risk_pct": 0.0050, "max_concurrent_trades": 1, "confidence_gate_modifier": 1.0, "optimization_objective": ["maximize_sortino", "minimize_trades"], "min_f1_gate": 0.38},
            OperatingState.OPPORTUNISTIC_SURGE:   {"max_dd_per_cycle": 0.20, "base_risk_pct": 0.0125, "max_concurrent_trades": 3, "confidence_gate_modifier": 1.0, "optimization_objective": ["maximize_pnl", "minimize_trades"], "min_f1_gate": 0.40},
            OperatingState.MAINTENANCE_DORMANCY:  {"max_dd_per_cycle": 0.05, "base_risk_pct": 0.0000, "max_concurrent_trades": 0, "confidence_gate_modifier": 999, "optimization_objective": ["maximize_f1", "minimize_trades"], "min_f1_gate": 0.99},
        }
    )
    CONFIDENCE_TIERS: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "ultra_high": {"min": 0.80, "risk_mult": 1.2, "rr": 2.5},
            "high":       {"min": 0.70, "risk_mult": 1.0, "rr": 2.0},
            "standard":   {"min": 0.60, "risk_mult": 0.8, "rr": 1.5},
        }
    )
    USE_TP_LADDER: bool = True
    TP_LADDER_LEVELS_PCT: List[confloat(gt=0, lt=1)] = Field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    TP_LADDER_RISK_MULTIPLIERS: List[confloat(gt=0)] = Field(default_factory=lambda: [1.0, 2.0, 3.0, 4.0])
    USE_PARTIAL_PROFIT: bool = False
    PARTIAL_PROFIT_TRIGGER_R: confloat(gt=0.1, le=10.0) = 1.5
    PARTIAL_PROFIT_TAKE_PCT: confloat(gt=0.05, lt=0.95) = 0.5

    COMMISSION_PER_LOT: confloat(ge=0.0) = 3.5
    USE_REALISTIC_EXECUTION: bool = True
    SIMULATE_LATENCY: bool = True
    EXECUTION_LATENCY_MS: conint(ge=50, le=500) = 150
    USE_VARIABLE_SLIPPAGE: bool = True
    SLIPPAGE_VOLATILITY_FACTOR: confloat(ge=0.0, le=5.0) = 1.5
    SPREAD_CONFIG: Dict[str, Dict[str, float]] = Field(
        default_factory=lambda: {
            "default": {"normal_pips": 1.8, "volatile_pips": 5.5},
            "EURUSD":  {"normal_pips": 1.2, "volatile_pips": 4.0},
            "GBPUSD":  {"normal_pips": 1.6, "volatile_pips": 5.0},
            "AUDUSD":  {"normal_pips": 1.4, "volatile_pips": 4.8},
            "USDCAD":  {"normal_pips": 1.7, "volatile_pips": 5.5},
            "USDJPY":  {"normal_pips": 1.3, "volatile_pips": 4.5},
            "AUDCAD":  {"normal_pips": 1.9, "volatile_pips": 6.0},
            "AUDNZD":  {"normal_pips": 2.2, "volatile_pips": 7.0},
            "NZDJPY":  {"normal_pips": 2.0, "volatile_pips": 6.5},
            "XAUUSD":  {"normal_pips": 25.0, "volatile_pips": 80.0},
            "US30":    {"normal_pips": 50.0, "volatile_pips": 150.0},
            "NDX100":  {"normal_pips": 20.0, "volatile_pips": 60.0},
        }
    )
    CONTRACT_SIZE: confloat(gt=0) = 100000.0
    LEVERAGE: conint(gt=0) = 30
    MIN_LOT_SIZE: confloat(gt=0) = 0.01
    LOT_STEP: confloat(gt=0) = 0.01

    DYNAMIC_INDICATOR_PARAMS: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "HighVolatility_Trending": {"bollinger_period": 15, "bollinger_std_dev": 2.5, "rsi_period": 10},
            "HighVolatility_Ranging":  {"bollinger_period": 20, "bollinger_std_dev": 2.8, "rsi_period": 12},
            "HighVolatility_Default":  {"bollinger_period": 18, "bollinger_std_dev": 2.5, "rsi_period": 11},
            "LowVolatility_Trending":  {"bollinger_period": 30, "bollinger_std_dev": 1.8, "rsi_period": 20},
            "LowVolatility_Ranging":   {"bollinger_period": 35, "bollinger_std_dev": 1.5, "rsi_period": 25},
            "LowVolatility_Default":   {"bollinger_period": 30, "bollinger_std_dev": 1.8, "rsi_period": 22},
            "Default_Trending":        {"bollinger_period": 20, "bollinger_std_dev": 2.0, "rsi_period": 14},
            "Default_Ranging":         {"bollinger_period": 25, "bollinger_std_dev": 2.2, "rsi_period": 18},
            "Default":                 {"bollinger_period": 20, "bollinger_std_dev": 2.0, "rsi_period": 14},
        }
    )

    TREND_FILTER_THRESHOLD: confloat(gt=0) = 25.0
    BOLLINGER_PERIOD: conint(gt=0) = 20
    STOCHASTIC_PERIOD: conint(gt=0) = 14
    MIN_VOLATILITY_RANK: confloat(ge=0.0, le=1.0) = 0.05
    MAX_VOLATILITY_RANK: confloat(ge=0.0, le=1.0) = 0.95
    HAWKES_KAPPA: confloat(gt=0) = 0.5
    anomaly_contamination_factor: confloat(ge=0.001, le=0.1) = 0.01
    USE_PCA_REDUCTION: bool = True
    PCA_N_COMPONENTS: conint(gt=1, le=10) = 3
    RSI_PERIODS_FOR_PCA: List[conint(gt=1)] = Field(default_factory=lambda: [5, 10, 15, 20, 25])
    DISPLACEMENT_STRENGTH: int = 3
    DISPLACEMENT_PERIOD: conint(gt=1) = 50
    GAP_DETECTION_LOOKBACK: conint(gt=1) = 2
    PARKINSON_VOLATILITY_WINDOW: conint(gt=1) = 30
    YANG_ZHANG_VOLATILITY_WINDOW: conint(gt=1) = 30
    KAMA_REGIME_FAST: conint(gt=1) = 10
    KAMA_REGIME_SLOW: conint(gt=1) = 66
    AUTOCORR_LAG: conint(gt=0) = 10
    GNN_EMBEDDING_DIM: conint(gt=0) = 8
    GNN_EPOCHS: conint(gt=0) = 50
    USE_FEATURE_CACHING: bool = True

    selected_features: List[str] = Field(default_factory=list)
    run_timestamp: str = ""
    strategy_name: str = "ADXMomentum"
    nickname: str = ""
    analysis_notes: str = ""

    MODEL_SAVE_PATH: str = Field(default="", repr=False)
    BUNDLE_SAVE_PATH: str = Field(default="", repr=False)
    PLOT_SAVE_PATH: str = Field(default="", repr=False)
    REPORT_SAVE_PATH: str = Field(default="", repr=False)
    SHAP_PLOT_PATH: str = Field(default="", repr=False)
    LOG_FILE_PATH: str = Field(default="", repr=False)
    CHAMPION_FILE_PATH: str = Field(default="", repr=False)
    HISTORY_FILE_PATH: str = Field(default="", repr=False)
    PLAYBOOK_FILE_PATH: str = Field(default="", repr=False)
    DIRECTIVES_FILE_PATH: str = Field(default="", repr=False)
    NICKNAME_LEDGER_PATH: str = Field(default="", repr=False)
    REGIME_CHAMPIONS_FILE_PATH: str = Field(default="", repr=False)
    CACHE_PATH: str = Field(default="", repr=False)
    CACHE_METADATA_PATH: str = Field(default="", repr=False)

    def __init__(self, **data: Any):
        super().__init__(**data)
        results_dir = os.path.join(self.BASE_PATH, "Results")
        os.makedirs(results_dir, exist_ok=True)
        vmatch = re.search(r"V(\d+)", self.REPORT_LABEL)
        vstr = f"_V{vmatch.group(1)}" if vmatch else ""
        folder_name = f"{self.nickname}{vstr}" if (self.nickname and self.nickname != "init" and vstr) else self.REPORT_LABEL
        run_id = f"{folder_name}_{self.strategy_name}_{self.run_timestamp}"
        res_folder = os.path.join(results_dir, folder_name)
        if self.nickname and self.nickname != "init":
            os.makedirs(res_folder, exist_ok=True)

        self.MODEL_SAVE_PATH = os.path.join(res_folder, f"{run_id}_model.joblib")
        self.BUNDLE_SAVE_PATH = os.path.join(results_dir, "live_model_bundle.joblib")
        self.PLOT_SAVE_PATH = os.path.join(res_folder, f"{run_id}_equity_curve.png")
        self.REPORT_SAVE_PATH = os.path.join(res_folder, f"{run_id}_report.txt")
        self.SHAP_PLOT_PATH = os.path.join(res_folder, f"{run_id}_shap_summary.png")
        self.LOG_FILE_PATH = os.path.join(res_folder, f"{run_id}_run.log")

        self.CHAMPION_FILE_PATH = os.path.join(results_dir, "champion.json")
        self.HISTORY_FILE_PATH = os.path.join(results_dir, "historical_runs.jsonl")
        self.PLAYBOOK_FILE_PATH = os.path.join(results_dir, "strategy_playbook.json")
        self.DIRECTIVES_FILE_PATH = os.path.join(results_dir, "framework_directives.json")
        self.NICKNAME_LEDGER_PATH = os.path.join(results_dir, "nickname_ledger.json")
        self.REGIME_CHAMPIONS_FILE_PATH = os.path.join(results_dir, "regime_champions.json")

        cache_dir = os.path.join(self.BASE_PATH, "Cache")
        os.makedirs(cache_dir, exist_ok=True)
        self.CACHE_PATH = os.path.join(cache_dir, "feature_cache.parquet")
        self.CACHE_METADATA_PATH = os.path.join(cache_dir, "feature_cache_metadata.json")


class APITimer:
    """Rate-limit helper (defaults to 0s cooldown; HTTP 429 retries handle throttling)."""
    def __init__(self, interval_seconds: int = 0):
        self.interval = timedelta(seconds=interval_seconds)
        self.last_call_time: Optional[datetime] = None

    def call(self, api_function: Callable, *args, **kwargs) -> Any:
        if self.interval.total_seconds() > 0 and self.last_call_time is not None:
            wait_s = (self.interval - (datetime.now() - self.last_call_time)).total_seconds()
            if wait_s > 0:
                flush_loggers()
                time.sleep(wait_s)
        self.last_call_time = datetime.now()
        return api_function(*args, **kwargs)


class GeminiAnalyzer:
    """Unified Vercel AI Gateway client for AxiomEdge setup, AI Doctor & Gemini Decision 2 (YES/NO)."""

    def __init__(self):
        self.api_key = (os.getenv("AI_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        self.base_url = (os.getenv("AI_BASE_URL") or "https://ai-gateway.vercel.sh/v1").strip().rstrip("/")
        self.primary_model = (os.getenv("DECISION_MODEL") or os.getenv("AI_MODEL") or "google/gemini-3.7-flash").strip()
        self.backup_model = (os.getenv("AI_MODEL") or "openai/gpt-5-mini").strip()
        self.team_id = (os.getenv("AI_TEAM") or "").strip()
        self.api_key_valid = bool(self.api_key)
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        if self.team_id:
            self.headers["x-vercel-team-id"] = self.team_id
        if not self.api_key_valid:
            logger.warning("AI_API_KEY / GEMINI_API_KEY not set. AI prompts & Decision 2 will use deterministic fallbacks.")

    def _sanitize_dict(self, data: Any) -> Any:
        if isinstance(data, dict):
            return {k: self._sanitize_dict(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self._sanitize_dict(x) for x in data]
        if isinstance(data, pathlib.Path):
            return str(data)
        if isinstance(data, (np.int64, np.int32)):
            return int(data)
        if isinstance(data, (np.float64, np.float32)):
            return None if (np.isnan(data) or np.isinf(data)) else float(data)
        if isinstance(data, (pd.Timestamp, datetime, date)):
            return data.isoformat()
        return data

    def _call_gemini(self, prompt: str, temperature: float = 0.1, max_tokens: int = 1600, timeout: float = 60.0) -> str:
        if not self.api_key_valid:
            return "{}"
        url = f"{self.base_url}/chat/completions"
        models = [self.primary_model] + ([self.backup_model] if self.backup_model != self.primary_model else [])
        for model in models:
            payload = {"model": model, "messages": [{"role": "user", "content": prompt[:28000]}],
                       "temperature": temperature, "max_completion_tokens": max_tokens}
            for delay in (0, 3, 10):
                if delay:
                    time.sleep(delay)
                try:
                    resp = requests.post(url, headers=self.headers, json=payload, timeout=timeout)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        continue
                    resp.raise_for_status()
                    msg = (resp.json().get("choices") or [{}])[0].get("message", {})
                    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                    if text:
                        return text
                except requests.RequestException as e:
                    logger.warning(f"AI Gateway error ({model}): {e}")
                    break
        return "{}"

    def _extract_json_from_response(self, response_text: str) -> dict:
        decoder, pos = JSONDecoder(), 0
        while pos < len(response_text):
            brace = response_text.find("{", pos)
            if brace == -1:
                break
            try:
                obj, end_pos = decoder.raw_decode(response_text, brace)
                if isinstance(obj, dict):
                    if isinstance(obj.get("current_params"), dict):
                        obj.update(obj.pop("current_params"))
                    return obj
                pos = end_pos
            except JSONDecodeError:
                pos = brace + 1
        return {}

    def decision_2_gate(self, payload: Dict[str, Any], fail_closed: bool = True) -> Dict[str, Any]:
        if not self.api_key_valid:
            return {"decision": "NO" if fail_closed else "YES", "size_multiplier": 0.0 if fail_closed else 1.0, "reason": "No AI key"}
        prompt = (
            "You are Gemini Decision 2, a strict YES/NO quantitative risk gatekeeper.\n"
            'Respond ONLY with JSON: {"decision": "YES" | "NO", "size_multiplier": 0.5..1.0, "reason": "<=15 words"}\n'
            f"DATA:\n{json.dumps(self._sanitize_dict(payload))}"
        )
        res = self._extract_json_from_response(self._call_gemini(prompt, temperature=0.0, max_tokens=200, timeout=12.0))
        verdict = str(res.get("decision", "")).strip().upper()
        if verdict not in ("YES", "NO"):
            verdict = "NO" if fail_closed else "YES"
        try:
            mult = max(0.25, min(1.0, float(res.get("size_multiplier", 1.0))))
        except (TypeError, ValueError):
            mult = 1.0
        return {"decision": verdict, "size_multiplier": mult if verdict == "YES" else 0.0, "reason": str(res.get("reason", "Fallback"))[:120]}

    def classify_asset_symbols(self, symbols: List[str]) -> Dict[str, str]:
        if not self.api_key_valid:
            return {}
        prompt = f"Classify each symbol into Forex, Indices, Commodities, Stocks, or Crypto.\nSYMBOLS: {json.dumps(symbols)}\nRespond ONLY with JSON mapping symbol -> class."
        out = self._extract_json_from_response(self._call_gemini(prompt, temperature=0.0, max_tokens=400))
        return {s: str(out.get(s, "Unknown")) for s in symbols} if out else {}

    def select_relevant_macro_tickers(self, asset_list: List[str], master: Dict[str, str]) -> Dict[str, str]:
        if not self.api_key_valid:
            return {"VIX": "^VIX", "DXY": "DX-Y.NYB", "US10Y_YIELD": "^TNX"}
        prompt = f"Select relevant macro tickers for {asset_list} from {json.dumps(master)}. Always include VIX, DXY, US10Y_YIELD. Respond ONLY with JSON dict."
        out = self._extract_json_from_response(self._call_gemini(prompt, temperature=0.0, max_tokens=400))
        valid = {k: master[k] for k in out if k in master} if out else {}
        return valid or {"VIX": "^VIX", "DXY": "DX-Y.NYB", "US10Y_YIELD": "^TNX"}

    def establish_strategic_directive(self, historical_results: List[Dict], current_state: OperatingState) -> str:
        if current_state == OperatingState.DRAWDOWN_CONTROL:
            return "PHASE 3 (DRAWDOWN CONTROL): Aggressively reduce risk; prioritize capital preservation."
        if len(historical_results) >= 2 and all(c.get("Status") == "Completed" for c in historical_results[-2:]) and any(c.get("NumTrades", 0) > 0 for c in historical_results[-2:]):
            return "PHASE 2 (PERFORMANCE OPTIMIZATION): Refine features and maximize Sortino/MAR."
        return "PHASE 1 (BASELINE ESTABLISHMENT): Find a stable baseline model that executes trades."

    def get_initial_run_setup(self, script_version: str, ledger: Dict, memory: Dict, playbook: Dict,
                              health_report: Dict, directives: List[Dict], data_summary: Dict,
                              diagnosed_regime: str, regime_champions: Dict, correlation_summary: str,
                              macro_context: List[Dict]) -> Dict:
        if not self.api_key_valid:
            return {}
        prompt = (
            "Configure the initial Conservative Baseline run using internal context and playbook.\n"
            f"Regime: {diagnosed_regime}\nAssets: {data_summary.get('assets_detected')}\n"
            f"Playbook: {json.dumps(self._sanitize_dict(playbook))}\n"
            f"Health: {json.dumps(self._sanitize_dict(health_report))}\nDirectives: {json.dumps(self._sanitize_dict(directives))}\n"
            'Respond ONLY with JSON containing: strategy_name, selected_features, analysis_notes, COMMISSION_PER_LOT, '
            'SPREAD_CONFIG (symbol -> {"normal_pips": float, "volatile_pips": float}), TP_ATR_MULTIPLIER, '
            'SL_ATR_MULTIPLIER, LOOKAHEAD_CANDLES, OPTUNA_TRIALS, nickname.'
        )
        res = self._extract_json_from_response(self._call_gemini(prompt, temperature=0.1, max_tokens=1200))
        return res if "strategy_name" in res else {}

    def analyze_cycle_and_suggest_changes(self, historical_results: List[Dict], strategy_details: Dict,
                                          cycle_status: str, shap_history: Dict, available_features: List[str],
                                          strategic_directive: str) -> Dict:
        if not self.api_key_valid:
            return {}
        prompt = (
            f"Directive: {strategic_directive}\nStatus: {cycle_status}\n"
            f"History: {json.dumps(self._sanitize_dict(historical_results[-4:]))}\n"
            f"Top SHAP: {json.dumps(self._sanitize_dict({k: round(float(np.mean(v)), 5) for k, v in list(shap_history.items())[:15]}))}\n"
            f"Available features: {json.dumps(available_features[:40])}\n"
            'Propose parameter adjustments (e.g. SL_ATR_MULTIPLIER, TP_ATR_MULTIPLIER, selected_features, OPTUNA_TRIALS) '
            'or {"action": "EXPLORE_NEW_STRATEGY"} or {}. Respond ONLY with JSON including analysis_notes.'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.1, max_tokens=700))

    def select_best_tradeoff(self, best_trials: List[optuna.trial.FrozenTrial], risk_profile: str, strategic_directive: str) -> int:
        if not self.api_key_valid or len(best_trials) == 1:
            return max(best_trials, key=lambda t: t.values[0]).number
        summary = "\n".join(f"Trial {t.number}: Obj1={t.values[0]:.4f}, Obj2={t.values[1]:.4f}" for t in best_trials)
        prompt = f"Directive: {strategic_directive}\nRisk: {risk_profile}\n{summary}\nRespond ONLY with JSON: {{\"selected_trial_number\": int, \"analysis_notes\": str}}"
        res = self._extract_json_from_response(self._call_gemini(prompt, temperature=0.0, max_tokens=250))
        num = res.get("selected_trial_number")
        return num if isinstance(num, int) and num in {t.number for t in best_trials} else max(best_trials, key=lambda t: t.values[0]).number

    def propose_strategic_intervention(self, failure_history: List[Dict], playbook: Dict, last_failed: str, quarantine: List[str]) -> Dict:
        if not self.api_key_valid:
            return {}
        avail = {k: v for k, v in playbook.items() if k not in quarantine and not v.get("retired") and (GNN_AVAILABLE or not v.get("requires_gnn"))}
        prompt = (
            f"Strategy '{last_failed}' failed repeatedly. Quarantine: {quarantine}.\n"
            f"Available Playbook: {json.dumps(self._sanitize_dict(avail))}\n"
            'Respond ONLY with JSON choosing a non-quarantined strategy_name, selected_features (4-6 features), or {"action": "invent_new_strategy"}.'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.1, max_tokens=700))

    def propose_playbook_amendment(self, quarantined_strategy: str, history: Dict, playbook: Dict) -> Dict:
        if not self.api_key_valid:
            return {}
        prompt = (
            f"Review chronically failing strategy '{quarantined_strategy}' for playbook amendment.\n"
            f"Def: {json.dumps(self._sanitize_dict(playbook.get(quarantined_strategy, {})))}\n"
            'Respond ONLY with JSON: {"action": "retire"|"rework"|"no_change", "new_config": dict, "analysis_notes": str}'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.1, max_tokens=500))

    def propose_regime_based_strategy_switch(self, regime_data: Dict, playbook: Dict, current_strat: str, quarantine: List[str]) -> Dict:
        if not self.api_key_valid:
            return {}
        avail = {k: v for k, v in playbook.items() if k not in quarantine and not v.get("retired")}
        prompt = (
            f"Current strategy: {current_strat}. Recent regime stats: {json.dumps(self._sanitize_dict(regime_data))}.\n"
            f"Playbook: {json.dumps(self._sanitize_dict(avail))}\n"
            'Return {} if current strategy remains best, else JSON with {"strategy_name": str, "selected_features": [str]}.'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.0, max_tokens=500))

    def propose_mid_cycle_intervention(self, failure_history: List[Dict], pre_analysis_summary: str, current_config: Dict, playbook: Dict, quarantine: List[str]) -> Dict:
        if not self.api_key_valid:
            return {}
        avail = {k: v for k, v in playbook.items() if k not in quarantine and not v.get("retired")}
        prompt = (
            f"AI Doctor Diagnostics:\n{pre_analysis_summary}\nFailures: {json.dumps(self._sanitize_dict(failure_history))}\n"
            f"Current strategy: {current_config.get('strategy_name')} | Playbook keys: {list(avail.keys())}\n"
            'Choose ONE action: "ADJUST_LABELING_DIFFICULTY", "TEST_SHORT_HORIZON_LABELS", "REFINE_FEATURE_SET", or "SWITCH_STRATEGY".\n'
            'Respond ONLY with JSON: {"action": str, "parameters": dict, "analysis_notes": str}'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.1, max_tokens=600))

    def discover_hidden_alpha(self, misprediction_json: str) -> Dict:
        if not self.api_key_valid:
            return {}
        prompt = (
            "Find an interaction pattern in these missed high-Sharpe HOLD bars.\n"
            "Propose ONE safe vectorized pandas boolean expression using only column names, numbers, &, |, <, >, <=, >=, (, ).\n"
            f"DATA:\n{misprediction_json}\n"
            'Respond ONLY with JSON: {"pattern_name": str, "pattern_description": str, "pandas_expr": str}'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.2, max_tokens=400))

    def propose_new_playbook_strategy(self, failed_name: str, playbook: Dict, history: Dict) -> Dict:
        if not self.api_key_valid:
            return {}
        prompt = (
            f"Invent a novel strategy replacing '{failed_name}'.\n"
            'Respond ONLY with JSON: {"NewStrategyName": {"description": str, "complexity": "medium", "selected_features": [str]}}'
        )
        return self._extract_json_from_response(self._call_gemini(prompt, temperature=0.3, max_tokens=600))

    def define_gene_pool(self, strategy_goal: str, available_features: List[str]) -> Dict:
        if not self.api_key_valid:
            return {"indicators": available_features[:min(10, len(available_features))], "operators": [">", "<"], "constants": [0.0, 20.0, 30.0, 50.0, 70.0]}
        prompt = (
            f"Select 8-12 indicators from available_features for a '{strategy_goal}' GP rule.\n"
            f"Features: {json.dumps(available_features)}\n"
            'Respond ONLY with JSON: {"indicators": [str], "operators": [">", "<"], "constants": [float]}'
        )
        pool = self._extract_json_from_response(self._call_gemini(prompt, temperature=0.1, max_tokens=500))
        inds = [f for f in pool.get("indicators", []) if f in available_features]
        return {
            "indicators": inds or available_features[:min(10, len(available_features))],
            "operators": [op for op in pool.get("operators", [">", "<"]) if op in (">", "<", ">=", "<=")] or [">", "<"],
            "constants": [float(c) for c in pool.get("constants", [0, 25, 50, 75]) if isinstance(c, (int, float))] or [0.0, 25.0, 50.0],
        }


# =============================================================================
# LEDGERS, SANITIZERS, & PLAYBOOK MANAGEMENT
# =============================================================================
def _recursive_sanitize(data: Any) -> Any:
    if isinstance(data, dict):
        return {k: _recursive_sanitize(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_recursive_sanitize(x) for x in data]
    if isinstance(data, Enum):
        return data.value
    if isinstance(data, (np.int64, np.int32)):
        return int(data)
    if isinstance(data, (np.float64, np.float32)):
        return None if (np.isnan(data) or np.isinf(data)) else float(data)
    if isinstance(data, (pd.Timestamp, datetime, date)):
        return data.isoformat()
    if isinstance(data, pathlib.Path):
        return str(data)
    return data


def _sanitize_ai_suggestions(suggestions: Dict[str, Any]) -> Dict[str, Any]:
    sanitized = suggestions.copy()
    bounds = {
        "MAX_DD_PER_CYCLE": (0.05, 0.99), "MAX_CONCURRENT_TRADES": (1, 20),
        "PARTIAL_PROFIT_TRIGGER_R": (0.1, 10.0), "PARTIAL_PROFIT_TAKE_PCT": (0.1, 0.9),
        "OPTUNA_TRIALS": (25, 200), "LOOKAHEAD_CANDLES": (10, 500),
        "TP_ATR_MULTIPLIER": (0.5, 10.0), "SL_ATR_MULTIPLIER": (0.5, 10.0),
        "anomaly_contamination_factor": (0.001, 0.1),
    }
    int_keys = {"MAX_CONCURRENT_TRADES", "OPTUNA_TRIALS", "LOOKAHEAD_CANDLES"}
    for key, (lo, hi) in bounds.items():
        if key in sanitized and isinstance(sanitized.get(key), (int, float)):
            val = max(lo, min(sanitized[key], hi))
            sanitized[key] = int(round(val)) if key in int_keys else float(val)
    return sanitized


def _sanitize_frequency_string(freq_str: Any, default: str = "90D") -> str:
    if isinstance(freq_str, int) or (isinstance(freq_str, str) and freq_str.isdigit()):
        return f"{freq_str}D"
    try:
        pd.tseries.frequencies.to_offset(str(freq_str))
        return str(freq_str)
    except Exception:
        m = re.search(r"(\d+)\s*([A-Za-z]+)", str(freq_str))
        if m:
            unit = {"day": "D", "days": "D", "week": "W", "weeks": "W", "month": "ME", "months": "ME"}.get(m.group(2).lower())
            if unit:
                return f"{m.group(1)}{unit}"
    return default


def _validate_and_fix_spread_config(ai_suggestions: Dict[str, Any], fallback_config: Dict[str, Any]) -> Dict[str, Any]:
    sc = ai_suggestions.get("SPREAD_CONFIG")
    if sc is None:
        return ai_suggestions
    valid = isinstance(sc, dict) and all(isinstance(v, dict) and "normal_pips" in v and "volatile_pips" in v for v in sc.values())
    if not valid:
        ai_suggestions["SPREAD_CONFIG"] = fallback_config.get("SPREAD_CONFIG", {})
    return ai_suggestions


def _apply_operating_state_rules(config: ConfigModel) -> ConfigModel:
    rules = config.STATE_BASED_CONFIG.get(config.operating_state)
    if rules:
        config.MAX_DD_PER_CYCLE = rules["max_dd_per_cycle"]
        config.BASE_RISK_PER_TRADE_PCT = rules["base_risk_pct"]
        config.MAX_CONCURRENT_TRADES = rules["max_concurrent_trades"]
    return config


def load_memory(champion_path: str, history_path: str) -> Dict:
    champ, runs = None, []
    if os.path.exists(champion_path):
        try:
            with open(champion_path, "r", encoding="utf-8") as fh:
                champ = json.load(fh)
        except Exception:
            pass
    if os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            runs.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        except Exception:
            pass
    return {"champion_config": champ, "historical_runs": runs}


def save_run_to_memory(config: ConfigModel, new_run: Dict, current_memory: Dict, diagnosed_regime: str) -> Optional[Dict]:
    try:
        with open(config.HISTORY_FILE_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_recursive_sanitize(new_run)) + "\n")
    except IOError as e:
        logger.error(f"Failed to append history: {e}")

    metrics = new_run.get("final_metrics", {})
    new_mar, n_trades = metrics.get("mar_ratio", -np.inf), metrics.get("total_trades", 0)
    cur_champ = current_memory.get("champion_config")
    cur_mar = cur_champ.get("final_metrics", {}).get("mar_ratio", -np.inf) if cur_champ else -np.inf
    qualifies = (n_trades >= 10 and new_mar is not None and np.isfinite(new_mar) and new_mar >= 0)
    champ_to_save = new_run if (qualifies and new_mar > cur_mar) else cur_champ

    if champ_to_save:
        try:
            with open(config.CHAMPION_FILE_PATH, "w", encoding="utf-8") as fh:
                json.dump(_recursive_sanitize(champ_to_save), fh, indent=4)
        except IOError:
            pass

    reg_champs = {}
    if os.path.exists(config.REGIME_CHAMPIONS_FILE_PATH):
        try:
            with open(config.REGIME_CHAMPIONS_FILE_PATH, "r", encoding="utf-8") as fh:
                reg_champs = json.load(fh)
        except Exception:
            pass
    reg_mar = reg_champs.get(diagnosed_regime, {}).get("final_metrics", {}).get("mar_ratio", -np.inf)
    if qualifies and new_mar > reg_mar:
        reg_champs[diagnosed_regime] = new_run
        try:
            with open(config.REGIME_CHAMPIONS_FILE_PATH, "w", encoding="utf-8") as fh:
                json.dump(_recursive_sanitize(reg_champs), fh, indent=4)
        except IOError:
            pass
    return champ_to_save


def load_nickname_ledger(ledger_path: str) -> Dict:
    if os.path.exists(ledger_path):
        try:
            with open(ledger_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
    return {}


def perform_strategic_review(history: Dict, directives_path: str) -> Tuple[Dict, List[Dict]]:
    health, directives, runs = {}, [], history.get("historical_runs", [])
    if len(runs) < 3:
        return health, directives
    for name in {r.get("strategy_name") for r in runs if r.get("strategy_name")}:
        sruns = [r for r in runs if r.get("strategy_name") == name]
        if len(sruns) < 3:
            continue
        fails = sum(1 for r in sruns if r.get("final_metrics", {}).get("mar_ratio", 0) < 0.1)
        tot_c = sum(len(r.get("cycle_details", [])) for r in sruns)
        brk = sum(sum(1 for c in r.get("cycle_details", []) if c.get("Status") == "Circuit Breaker") for r in sruns)
        health[name] = {"ChronicFailureRate": f"{fails / len(sruns):.0%}", "CircuitBreakerFrequency": f"{brk / tot_c if tot_c else 0:.0%}", "RunsAnalyzed": len(sruns)}
    recent = runs[-3:]
    if len({r.get("strategy_name") for r in recent}) == 1:
        mars = [r.get("final_metrics", {}).get("mar_ratio", 0) for r in recent]
        if mars[2] <= mars[1] <= mars[0]:
            directives.append({"action": "FORCE_EXPLORATION", "strategy": recent[0].get("strategy_name"), "reason": "No MAR improvement over last 3 runs"})
    try:
        with open(directives_path, "w", encoding="utf-8") as fh:
            json.dump(directives, fh, indent=4)
    except IOError:
        pass
    return health, directives


def initialize_playbook(playbook_path: str) -> Dict:
    DEFAULT_PLAYBOOK = {
        "EmaCrossoverRsiFilter": {"description": "[BASELINE/MOMENTUM] EMA crossover + RSI/ADX filter.", "style": "momentum", "selected_features": ["EMA_20", "EMA_50", "dist_ema20_atr", "RSI", "ADX", "ATR", "NATR"], "complexity": "low"},
        "MeanReversionBollinger": {"description": "[BASELINE/REVERSION] Mean reversion using Bollinger & RSI in low-ADX regimes.", "style": "mean_reversion", "selected_features": ["bollinger_bandwidth", "bollinger_pos", "RSI", "RSI_kalman", "ADX", "market_regime", "stoch_k"], "complexity": "low"},
        "BreakoutVolumeSpike": {"description": "[BASELINE/VOLATILITY] Breakouts with volume expansion.", "style": "volatility_breakout", "selected_features": ["NATR", "volume_ma_ratio", "bollinger_bandwidth", "ADX", "green_displacement", "red_displacement"], "complexity": "low"},
        "ADXMomentum": {"description": "[MOMENTUM] Strong ADX trend with MACD_hist_atr and MTF trend.", "style": "momentum", "selected_features": ["ADX", "ADX_kalman", "MACD_hist_atr", "momentum_20", "market_regime", "dist_ema20_atr", "H1_ctx_Trend", "DAILY_ctx_Trend"], "complexity": "medium"},
        "ClassicBollingerRSI": {"description": "[RANGING] Bollinger band mean-reversion filtered by low ADX.", "style": "mean_reversion", "selected_features": ["bollinger_bandwidth", "bollinger_pos", "RSI", "RSI_kalman", "ADX", "market_regime", "stoch_k_kalman"], "complexity": "low"},
        "VolatilityExpansionBreakout": {"description": "[BREAKOUT] Squeeze breakout using Parkinson volatility & MTF trend.", "style": "volatility_breakout", "selected_features": ["bollinger_bandwidth", "volatility_parkinson", "NATR", "market_volatility_index", "DAILY_ctx_Trend", "volume_ma_ratio"], "complexity": "medium"},
        "Meta_Labeling_Filter": {"description": "[SPECIALIZED] Secondary ML filter predicting profitability of GP primary signals.", "style": "filter", "requires_meta_labeling": True, "requires_gp": True, "selected_features": ["ADX", "NATR", "bollinger_bandwidth", "H1_ctx_Trend", "DAILY_ctx_Trend", "momentum_20", "relative_performance", "volume_imbalance_20"], "complexity": "specialized"},
    }
    if os.path.exists(playbook_path):
        try:
            with open(playbook_path, "r", encoding="utf-8") as fh:
                pb = json.load(fh)
            for k, v in DEFAULT_PLAYBOOK.items():
                pb.setdefault(k, v)
                if "selected_features" not in pb[k]:
                    pb[k]["selected_features"] = v["selected_features"]
            return pb
        except Exception:
            pass
    try:
        with open(playbook_path, "w", encoding="utf-8") as fh:
            json.dump(DEFAULT_PLAYBOOK, fh, indent=4)
    except IOError:
        pass
    return DEFAULT_PLAYBOOK


def get_and_cache_asset_types(symbols: List[str], config: Dict, gemini_analyzer: GeminiAnalyzer) -> Dict[str, str]:
    cache_path = os.path.join(config.get("BASE_PATH", "."), "Results", "asset_types_cache.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                c = json.load(fh)
            if set(c.get("symbols", [])) == set(symbols):
                return c.get("asset_types", {})
        except Exception:
            pass
    classified = gemini_analyzer.classify_asset_symbols(symbols)
    if classified:
        try:
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump({"symbols": symbols, "asset_types": classified}, fh, indent=4)
        except IOError:
            pass
    return classified


def generate_dynamic_config(primary_class: str, config: Dict) -> Dict:
    if primary_class == "Indices":
        config.update({"CONTRACT_SIZE": 1.0, "LEVERAGE": 20, "MIN_LOT_SIZE": 1.0, "LOT_STEP": 1.0, "COMMISSION_PER_LOT": 0.5})
    elif primary_class == "Commodities":
        config.update({"CONTRACT_SIZE": 100.0, "LEVERAGE": 20, "MIN_LOT_SIZE": 0.01, "LOT_STEP": 0.01, "COMMISSION_PER_LOT": 3.5})
    else:
        config.update({"CONTRACT_SIZE": 100000.0, "LEVERAGE": 30, "MIN_LOT_SIZE": 0.01, "LOT_STEP": 0.01, "COMMISSION_PER_LOT": 3.5})
    config["REPORT_LABEL"] = f"ML_Framework_V{VERSION}_Auto_{primary_class}"
    return config
