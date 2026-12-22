#!/usr/bin/env python3
"""mt5_trader_core - stdlib-only MT5 gateway, calendar, Gemini Decision 2 & risk core."""

import base64
import hashlib
import html
import http.client
import json
import math
import os
import re
import socket
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

try:
    import select as _select
except Exception:
    _select = None

DEFAULT_BASE = os.environ.get("MT5_API_URL", "https://mt5.mtapi.io")
CONFIG_DIR = os.environ.get("MT5CLI_HOME") or os.path.join(os.path.expanduser("~"), ".mt5cli")
SESSION_FILE = os.path.join(CONFIG_DIR, "session.json")
SETTINGS_FILE = os.path.join(CONFIG_DIR, "settings.json")
CATALOG_FILE = os.path.join(CONFIG_DIR, "symbols.json")
TRADER_STATE_FILE = os.path.join(CONFIG_DIR, "trader_state.json")
TRADER_JOURNAL_FILE = os.path.join(CONFIG_DIR, "trader_journal.json")
TRADER_HALT_FILE = os.path.join(CONFIG_DIR, "trader_halt")
CALENDAR_CACHE = os.path.join(CONFIG_DIR, "calendar.json")
AI_CACHE_DIR = os.path.join(CONFIG_DIR, "ai")
DEFAULT_TIMEOUT = float(os.environ.get("MT5CLI_TIMEOUT", "60"))

AXIOM_SIGNAL_FILE = os.path.expanduser(os.environ.get("AXIOM_SIGNAL_FILE") or os.path.join(CONFIG_DIR, "axiom_signals.json"))
AXIOM_SIGNAL_URL = os.environ.get("AXIOM_SIGNAL_URL", "http://127.0.0.1:8765/signal").strip()

SIDES = ("buy", "sell")
ORDER_TYPES = ("market", "limit", "stop", "stop-limit")
OPERATION_NAMES = {
    ("buy", "market"): "Buy", ("sell", "market"): "Sell",
    ("buy", "limit"): "BuyLimit", ("sell", "limit"): "SellLimit",
    ("buy", "stop"): "BuyStop", ("sell", "stop"): "SellStop",
    ("buy", "stop-limit"): "BuyStopLimit", ("sell", "stop-limit"): "SellStopLimit",
}

TRADER_DEFAULTS = {
    "risk_pct": 0.5, "basket_risk_pct": 1.5, "total_risk_pct": 2.0,
    "max_positions": 5, "max_positions_per_side": 4, "max_per_symbol": 1,
    "min_confidence": 0.55, "max_cost_ratio": 0.15, "daily_loss_pct": 2.0,
    "min_free_margin_pct": 30.0, "max_hold_hours": 24.0,
    "min_sl_atr": 1.0, "max_sl_atr": 3.0, "min_rr": 1.0,
    "news_blackout_min": 20.0, "news_min_score": 6.0,
    "timeframe": 15, "lookback_days": 5, "max_assets": 60, "chunk": 25,
    "interval": 900.0, "min_interval": 5.0,
    "size_by_confidence": True, "close_on_weekend": True, "universe": "all",
}
TRADER_ENV = {
    "AXIOM_RISK_PCT": "risk_pct", "AXIOM_BASKET_RISK_PCT": "basket_risk_pct",
    "AXIOM_TOTAL_RISK_PCT": "total_risk_pct", "AXIOM_MAX_POSITIONS": "max_positions",
    "AXIOM_MIN_CONFIDENCE": "min_confidence", "AXIOM_DAILY_LOSS_PCT": "daily_loss_pct",
    "AXIOM_MAX_HOLD_HOURS": "max_hold_hours", "AXIOM_MAX_ASSETS": "max_assets",
    "AXIOM_TIMEFRAME": "timeframe", "AXIOM_LOOKBACK_DAYS": "lookback_days",
    "AXIOM_MIN_INTERVAL": "min_interval", "AXIOM_INTERVAL": "interval",
    "DECISION_MODEL": "model", "AXIOM_UNIVERSE": "universe",
}
AI_ENV_KEYS = ("AI_API_KEY", "AI_BASE_URL", "AI_MODEL", "AI_MAX_TOKENS", "AI_TEAM",
               "DECISION_MODEL", "DECISION_TIMEOUT", "DECISION_FAIL_CLOSED", "AXIOM_SIGNAL_URL", "AXIOM_SIGNAL_FILE")
ENV_KEYS = ("MT5_API_URL", "MT5_USER", "MT5_PASSWORD", "MT5_SERVER", "MT5_HOST", "MT5_PORT", "MT5_TOKEN", "MT5_DRY_RUN") + AI_ENV_KEYS + tuple(sorted(k for k in TRADER_ENV if k not in AI_ENV_KEYS))
SECRET_ENV_KEYS = ("MT5_PASSWORD", "MT5_TOKEN", "AI_API_KEY")


class ApiError(Exception):
    def __init__(self, message, code=None, status=None, payload=None):
        super().__init__(message)
        self.message, self.code, self.status, self.payload = message, code, status, payload

    def __str__(self):
        return "{} ({})".format(self.message, self.code) if (self.code and self.code != "DONE") else self.message


class AiError(Exception):
    pass


def utcnow():
    return datetime.now(timezone.utc)


def utc_stamp():
    return utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _f(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _clamp(val, low, high):
    return low if val < low else (high if val > high else val)


def num(value, digits=2):
    try:
        text = "{:,.{}f}".format(float(value), digits)
    except (TypeError, ValueError):
        return str(value)
    if "." in text:
        w, _, f = text.rstrip("0").partition(".")
        text = w + "." + f.ljust(2, "0")
    return text


# --------------------------------------------------------------------------- #
# HTTP & WebSocket
# --------------------------------------------------------------------------- #
def _parse_body(text):
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _looks_like_error(parsed):
    return isinstance(parsed, dict) and "message" in parsed and ("stackTrace" in parsed or "code" in parsed)


def http_get(base, path, params=None, timeout=DEFAULT_TIMEOUT, headers=None):
    url = base.rstrip("/") + "/" + path.lstrip("/")
    if params:
        clean = {k: v for k, v in params.items() if v is not None}
        if clean:
            url += "?" + urllib.parse.urlencode(clean, doseq=True)
    req_headers = {"Accept": "application/json", "User-Agent": "mt5-cli/2.0", **(headers or {})}
    req = urllib.request.Request(url, headers=req_headers)
    status, text = None, ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, text = resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        raise ApiError("cannot reach {}: {}".format(base, exc), code="NETWORK") from None
    parsed = _parse_body(text)
    if _looks_like_error(parsed):
        raise ApiError(parsed.get("message", "unknown error"), parsed.get("code"), status, parsed)
    if status is not None and status >= 400:
        raise ApiError(text[:300] or "HTTP {}".format(status), code="HTTP_{}".format(status), status=status)
    return parsed if parsed is not None else text


def http_get_url(url, timeout=DEFAULT_TIMEOUT, headers=None):
    p = urllib.parse.urlsplit(url)
    path = (p.path or "/") + ("?" + p.query if p.query else "")
    return http_get("{}://{}".format(p.scheme, p.netloc), path, timeout=timeout, headers=headers)


def http_post(base, path, payload=None, headers=None, timeout=DEFAULT_TIMEOUT, body=None):
    url = base.rstrip("/") + ("/" + path.lstrip("/") if path else "")
    if body is None:
        body = json.dumps(payload or {})
    if isinstance(body, str):
        body = body.encode("utf-8")
    req_headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "mt5-cli/2.0", **(headers or {})}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    status, text = None, ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, text = resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
        raise ApiError("cannot reach {}: {}".format(url, exc), code="NETWORK") from None
    parsed = _parse_body(text)
    if status is not None and status >= 400:
        msg = None
        if isinstance(parsed, dict):
            err = parsed.get("error")
            msg = (err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else None)) or parsed.get("message")
        raise ApiError(msg or text[:300] or "HTTP {}".format(status), code="HTTP_{}".format(status), status=status, payload=parsed)
    if _looks_like_error(parsed):
        raise ApiError(parsed.get("message", "unknown error"), parsed.get("code"), status, parsed)
    return parsed if parsed is not None else text


class WSClient:
    def __init__(self, url, open_timeout=15.0):
        parts = urllib.parse.urlparse(url)
        secure = parts.scheme == "wss"
        host, port = parts.hostname, parts.port or (443 if secure else 80)
        res = (parts.path or "/") + ("?" + parts.query if parts.query else "")
        sock = socket.create_connection((host, port), timeout=open_timeout)
        if secure:
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        sock.sendall(("GET {} HTTP/1.1\r\nHost: {}:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {}\r\nSec-WebSocket-Version: 13\r\n\r\n".format(res, host, port, key)).encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise ApiError("websocket handshake failed", code="WS_HANDSHAKE")
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        if " 101" not in head.split(b"\r\n", 1)[0].decode("latin-1"):
            raise ApiError("websocket handshake rejected", code="WS_HANDSHAKE")
        self._sock, self._buf = sock, rest

    def _read_exact(self, n):
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ApiError("websocket closed", code="WS_CLOSED")
            self._buf += chunk
        data, self._buf = self._buf[:n], self._buf[n:]
        return data

    def _send_frame(self, payload, opcode=0x1):
        h = bytearray([0x80 | opcode])
        mask, n = os.urandom(4), len(payload)
        if n < 126:
            h.append(0x80 | n)
        elif n < 65536:
            h += bytearray([0x80 | 126]) + struct.pack(">H", n)
        else:
            h += bytearray([0x80 | 127]) + struct.pack(">Q", n)
        self._sock.sendall(bytes(h) + mask + bytes(payload[i] ^ mask[i % 4] for i in range(n)))

    def recv(self, timeout=None):
        if timeout is not None:
            self._sock.settimeout(timeout)
        try:
            if not self._buf:
                c = self._sock.recv(65536)
                if not c:
                    raise ApiError("websocket closed", code="WS_CLOSED")
                self._buf += c
        except (socket.timeout, TimeoutError, BlockingIOError):
            return None
        self._sock.settimeout(None)
        msg = b""
        while True:
            b1, b2 = self._read_exact(2)
            fin, op, masked, length = bool(b1 & 0x80), b1 & 0x0F, bool(b2 & 0x80), b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            pl = self._read_exact(length)
            if mask:
                pl = bytes(pl[i] ^ mask[i % 4] for i in range(length))
            if op == 0x9:
                self._send_frame(pl, 0xA); continue
            if op == 0xA:
                continue
            if op == 0x8:
                raise ApiError("websocket closed", code="WS_CLOSED")
            msg = pl if op in (0x1, 0x2) else (msg + pl)
            if fin:
                return msg

    def close(self):
        try:
            self._send_frame(b"", 0x8)
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Dual .env / Session / Settings
# --------------------------------------------------------------------------- #
def read_env_file(path):
    vals = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh.read().splitlines():
                line = raw.strip()
                if not line or line.startswith(("#", ";")) or "=" not in line:
                    continue
                if line.lower().startswith("export "):
                    line = line[7:].strip()
                k, _, v = line.partition("=")
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                vals[k.strip()] = v
    except OSError:
        pass
    return vals


def load_all_env_files(explicit=None):
    """Loads BOTH ai-gateway.env and .env so split credentials never miss."""
    candidates = [
        os.path.join(CONFIG_DIR, ".env"),
        os.path.join(os.getcwd(), "ai-gateway.env"),
        os.path.join(os.getcwd(), ".env"),
        os.environ.get("MT5_ENV_FILE"),
        explicit,
    ]
    loaded_paths = []
    for cand in candidates:
        if cand and os.path.isfile(cand):
            abs_p = os.path.abspath(cand)
            vals = read_env_file(abs_p)
            for k, v in vals.items():
                if k not in os.environ or cand == explicit:
                    os.environ[k] = v
            loaded_paths.append(abs_p)
    return loaded_paths[-1] if loaded_paths else None


def save_env_file(path, creds):
    wanted = {k: str(creds[k]) for k in ENV_KEYS if creds.get(k) not in (None, "")}
    lines, seen = [], set()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            orig = fh.read().splitlines()
    except OSError:
        orig = []
    for raw in orig:
        if "=" in raw and not raw.strip().startswith(("#", ";")):
            k = raw.split("=", 1)[0].strip()
            if k in wanted:
                lines.append("{}={}".format(k, wanted[k]))
                seen.add(k)
                continue
        lines.append(raw)
    for k in ENV_KEYS:
        if k in wanted and k not in seen:
            lines.append("{}={}".format(k, wanted[k]))
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip("\n") + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path


def env_credentials(path=None):
    if path:
        load_all_env_files(path)
    creds = {k: os.environ.get(k, "") for k in ENV_KEYS}
    creds["complete"] = bool(creds["MT5_USER"] and creds["MT5_PASSWORD"] and (creds["MT5_SERVER"] or creds["MT5_HOST"]))
    return creds


def load_session():
    try:
        with open(SESSION_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_session(data):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = SESSION_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, SESSION_FILE)


def clear_session():
    try:
        os.remove(SESSION_FILE)
    except OSError:
        pass


def connect_with_credentials(base, creds, timeout=DEFAULT_TIMEOUT):
    params = {"user": creds.get("MT5_USER"), "password": creds.get("MT5_PASSWORD")}
    if creds.get("MT5_SERVER"):
        ep, params["server"] = "ConnectEx", creds["MT5_SERVER"]
    elif creds.get("MT5_HOST"):
        ep, params["host"], params["port"] = "Connect", creds["MT5_HOST"], creds.get("MT5_PORT") or 443
    else:
        return None
    token = http_get(base, ep, params, timeout=timeout)
    if not isinstance(token, str) or len(token) < 8:
        return None
    save_session({"token": token, "base_url": base.rstrip("/"), "user": creds.get("MT5_USER"), "server": creds.get("MT5_SERVER"), "saved_at": utc_stamp()})
    return token


def load_settings():
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_settings(data):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Economic Calendar & Currency Mapping
# --------------------------------------------------------------------------- #
FF_FEEDS = {"thisweek": "https://nfs.faireconomy.media/ff_calendar_thisweek.json", "nextweek": "https://nfs.faireconomy.media/ff_calendar_nextweek.json"}
CALENDAR_SOURCES = ("auto", "forexfactory", "off")
IMPACT_WEIGHTS = {"high": 5.0, "medium": 3.0, "low": 1.2, "holiday": 0.8, "": 1.6}
CURRENCY_CODES = ("USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF", "CNH", "HKD", "SGD", "XAU", "XAG", "BTC", "ETH")
INDEX_CURRENCIES = {"US30": ("USD",), "US100": ("USD",), "US500": ("USD",), "NAS100": ("USD",), "GER40": ("EUR",), "UK100": ("GBP",), "JP225": ("JPY",), "AUS200": ("AUD",)}
STATIC_SYMBOLS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "EURGBP", "EURJPY", "GBPJPY", "XAUUSD", "US30", "NAS100", "GER40", "BTCUSD")
INVERTED_KEYWORDS = ("unemployment", "jobless", "claims", "inventories", "stockpiles", "deficit", "debt")
UNIT_SCALE = {"": 1.0, "%": 1.0, "k": 1.0e3, "m": 1.0e6, "b": 1.0e9, "t": 1.0e12}
NUM_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*([kKmMbBtT%]?)")


def symbol_currencies(symbol):
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(symbol or "").upper()) if p]
    if not parts:
        return set()
    head = parts[0]
    for cand in (head, re.sub(r"\d+$", "", head)):
        if cand in INDEX_CURRENCIES:
            return set(INDEX_CURRENCIES[cand])
    code = re.sub(r"[^A-Z]", "", head)
    for start in range(0, max(1, len(code) - 5)):
        b, q = code[start:start + 3], code[start + 3:start + 6]
        if b in CURRENCY_CODES and q in CURRENCY_CODES:
            return {b, q}
    return {code[i:i + 3] for i in range(max(0, len(code) - 8), len(code) - 2) if code[i:i + 3] in CURRENCY_CODES}


def build_currency_index(symbols):
    idx = {}
    for sym in symbols:
        for code in symbol_currencies(sym):
            idx.setdefault(code, []).append(sym)
    return idx


def parse_event_time(raw):
    try:
        dt = datetime.fromisoformat(str(raw).strip())
        return (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def fetch_calendar(timeout=15, source="auto"):
    if source == "off":
        return [], "off"
    fetched = {}
    def grab(name):
        try:
            fetched[name] = http_get_url(FF_FEEDS[name], timeout=timeout)
        except ApiError:
            fetched[name] = None
    threads = [threading.Thread(target=grab, args=(n,), daemon=True) for n in FF_FEEDS]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 3)
    events = []
    for n in FF_FEEDS:
        for row in (fetched.get(n) if isinstance(fetched.get(n), list) else []):
            title = html.unescape(str(row.get("title") or "")).strip()
            if title:
                events.append({
                    "title": title, "currency": str(row.get("country") or "").strip().upper(),
                    "time": parse_event_time(row.get("date")), "impact": str(row.get("impact") or "").strip().lower(),
                    "forecast": str(row.get("forecast") or "").strip(), "previous": str(row.get("previous") or "").strip(), "actual": "",
                })
    events.sort(key=lambda e: (e["time"] is None, e["time"] or utcnow()))
    return events, "ForexFactory"


def enrich_calendar(events, index, positions=(), account_currency=""):
    pos_set = set(positions or ())
    for ev in events:
        aff = index.get(ev.get("currency") or "", [])
        sc = IMPACT_WEIGHTS.get(ev.get("impact") or "", 1.6) + 0.9 * math.log10(1 + len(aff))
        if account_currency and ev.get("currency") == account_currency:
            sc += 0.6
        if set(aff) & pos_set:
            sc += 1.2
        ev["affected"] = aff
        ev["score"] = round(min(10.0, max(0.5, sc)), 1)
        ev["band"] = "critical" if sc >= 8.0 else ("high" if sc >= 6.0 else ("medium" if sc >= 3.5 else "low"))
    return events


def _measure(text):
    m = NUM_RE.search(str(text or ""))
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "")), (m.group(2) or "").lower()
    except ValueError:
        return None


def event_surprise(ev):
    act, fc = _measure(ev.get("actual")), _measure(ev.get("forecast"))
    if act is None or fc is None:
        return 0.0, 1
    mag, u = act
    base, bu = fc
    if u != bu and u and bu:
        mag *= UNIT_SCALE.get(u, 1.0)
        base *= UNIT_SCALE.get(bu, 1.0)
    surp = _clamp(((mag - base) / abs(base)) if base != 0 else (1.0 if mag > 0 else (-1.0 if mag < 0 else 0.0)), -8.0, 8.0)
    pol = -1 if any(k in (ev.get("title") or "").lower() for k in INVERTED_KEYWORDS) else 1
    return surp, pol


def news_features(events, symbol, now, horizon_h=24.0):
    needle = str(symbol or "").upper()
    up_score, minutes, title = 0.0, None, ""
    for ev in events or ():
        aff = {str(x).upper() for x in (ev.get("affected") or ())}
        if needle and aff and needle not in aff:
            continue
        when = ev.get("time")
        if when is None:
            continue
        delta = (when - now).total_seconds() / 60.0
        sc = float(ev.get("score") or 0.0)
        if 0.0 <= delta <= horizon_h * 60.0 and sc > up_score:
            up_score, minutes, title = sc, delta, ev.get("title") or ""
    return {"news_score": round(up_score, 2), "news_minutes": minutes, "news_title": title}


# --------------------------------------------------------------------------- #
# Vercel AI Gateway + Gemini Decision 2 + AxiomEdge Bridge
# --------------------------------------------------------------------------- #
AI_DEFAULT_BASE = "https://ai-gateway.vercel.sh/v1"
AI_DEFAULT_MODEL = "google/gemini-3.7-flash"
DECISION2_SYSTEM_PROMPT = (
    "You are Gemini Decision 2, a strict binary (YES / NO) quantitative trade gatekeeper.\n"
    "Decision 1 (AxiomEdge ML) generated a proposal with calibrated probability, EV, ATR stops/targets, and SHAP drivers.\n"
    "Respond YES (approve) or NO (veto) based on:\n"
    "1. Imminent high-impact macro releases or excessive spread cost ratio.\n"
    "2. Correlated currency-basket exposure or low-conviction setup.\n"
    'Respond ONLY with JSON: {"decision": "YES" | "NO", "size_multiplier": 0.5..1.0, "reason": "<=15 words"}'
)


def ai_config(overrides=None):
    cfg = {
        "key": os.environ.get("AI_API_KEY", "").strip(),
        "base": (os.environ.get("AI_BASE_URL") or AI_DEFAULT_BASE).strip().rstrip("/"),
        "model": (os.environ.get("AI_MODEL") or AI_DEFAULT_MODEL).strip(),
        "max_tokens": int(os.environ.get("AI_MAX_TOKENS") or 0) or 2000,
        "team": os.environ.get("AI_TEAM", "").strip(),
    }
    for k, v in (overrides or {}).items():
        if v not in (None, ""):
            cfg[k] = v
    return cfg


def ai_chat(messages, model=None, max_tokens=None, temperature=None, timeout=90, retries=3, config=None):
    cfg = ai_config(config)
    if not cfg["key"]:
        raise AiError("no AI_API_KEY - set it in ai-gateway.env or .env")
    payload = {"model": model or cfg["model"], "messages": messages, "max_completion_tokens": int(max_tokens or cfg["max_tokens"])}
    if temperature is not None:
        payload["temperature"] = temperature
    headers = {"Authorization": "Bearer " + cfg["key"]}
    if cfg.get("team"):
        headers["x-vercel-team-id"] = cfg["team"]
    last = None
    for attempt in range(max(1, retries)):
        try:
            data = http_post(cfg["base"], "/chat/completions", payload, headers, timeout=timeout)
            last = None
            break
        except ApiError as exc:
            last = exc
            if (exc.status != 429 and (exc.status or 0) < 500) or attempt == max(1, retries) - 1:
                break
            time.sleep(min(15.0, 3.0 * (2 ** attempt)))
    if last is not None:
        raise AiError(str(last))
    msg = ((data or {}).get("choices") or [{}])[0].get("message") or {}
    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    return {"text": text, "model": (data or {}).get("model") or payload["model"], "usage": (data or {}).get("usage") or {}}


def extract_json_object(text):
    if not text:
        return None
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```\s*$", "", text.strip())
    s = cleaned.find("{")
    if s < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(s, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            esc = (not esc and ch == "\\")
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[s:i + 1]
    return None


def gemini_decision_2_config(overrides=None):
    cfg = ai_config(overrides)
    cfg["model"] = (os.environ.get("DECISION_MODEL") or cfg["model"] or AI_DEFAULT_MODEL).strip()
    cfg["timeout"] = float(os.environ.get("DECISION_TIMEOUT") or 10.0)
    cfg["fail_closed"] = os.environ.get("DECISION_FAIL_CLOSED", "1") != "0"
    return cfg


def gemini_decision_2(proposal, context, model=None):
    cfg = gemini_decision_2_config({"model": model})
    if not cfg["key"]:
        return {"decision": "NO", "size_multiplier": 0.0, "reason": "no AI_API_KEY", "ok": False}
    payload = {
        "proposal": {k: proposal.get(k) for k in ("symbol", "side", "confidence", "ev_atr", "sl_atr", "tp_atr", "cost_ratio", "regime", "shap_top", "edge")},
        "macro_context": context,
    }
    try:
        res = ai_chat([{"role": "system", "content": DECISION2_SYSTEM_PROMPT}, {"role": "user", "content": json.dumps(payload)}],
                      model=cfg["model"], max_tokens=200, temperature=0.0, timeout=cfg["timeout"], retries=2)
        parsed = json.loads(extract_json_object(res.get("text")) or "{}")
        verdict = str(parsed.get("decision") or "").strip().upper()
        if verdict not in ("YES", "NO"):
            raise ValueError("invalid decision")
        mult = _clamp(_f(parsed.get("size_multiplier")) or 1.0, 0.25, 1.0)
        return {"decision": verdict, "size_multiplier": mult if verdict == "YES" else 0.0, "reason": str(parsed.get("reason") or "")[:120], "ok": True}
    except Exception as exc:
        fb = "NO" if cfg["fail_closed"] else "YES"
        return {"decision": fb, "size_multiplier": 0.0 if fb == "NO" else 0.5, "reason": "fallback: {}".format(exc), "ok": False}


def fetch_axiom_proposals(specs, positions, axiom_url=None, max_age_sec=120.0):
    url = (axiom_url if axiom_url is not None else AXIOM_SIGNAL_URL).strip()
    payload = {
        "ts": time.time(),
        "symbols": {sym: {"bid": s.get("bid"), "ask": s.get("ask"), "atr": (s.get("features") or {}).get("atr"), "bars": (s.get("raw_bars") or [])[-300:]}
                    for sym, s in specs.items() if s.get("ok") and s.get("session_open")},
        "open_positions": [{"ticket": p.get("ticket"), "symbol": p.get("symbol"), "type": p.get("type"), "profit": p.get("profit"), "mark_r": p.get("mark_r")} for p in positions],
    }
    err_msg = None
    if url:
        try:
            parts = urllib.parse.urlsplit(url)
            data = http_post("{}://{}".format(parts.scheme, parts.netloc), parts.path or "/signal", payload=payload, timeout=15.0)
            if isinstance(data, dict):
                return data, None
        except ApiError as exc:
            err_msg = "AxiomEdge unreachable ({})".format(exc)
    try:
        with open(AXIOM_SIGNAL_FILE, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if time.time() - float(blob.get("epoch") or 0) <= max_age_sec:
            return blob, None
    except (OSError, ValueError, TypeError):
        pass
    return {"entries": [], "management": [], "market_read": err_msg or "no Axiom signals"}, err_msg


# --------------------------------------------------------------------------- #
# Risk Envelope, Sizing, Journal & Live/Paper Enforcement
# --------------------------------------------------------------------------- #
def trader_config(settings=None, overrides=None):
    cfg = dict(TRADER_DEFAULTS)
    stored = (settings or {}).get("trader") or {}
    for k in TRADER_DEFAULTS:
        if stored.get(k) is not None:
            cfg[k] = stored[k]
    for env_k, k in TRADER_ENV.items():
        raw = os.environ.get(env_k)
        if raw not in (None, ""):
            try:
                cfg[k] = raw if k in ("model", "universe") else float(raw)
            except ValueError:
                pass
    for k, v in (overrides or {}).items():
        if v not in (None, "", False):
            cfg[k] = v
    for k, d in TRADER_DEFAULTS.items():
        if k not in ("model", "universe"):
            cfg[k] = float(cfg[k]) if isinstance(d, float) else int(cfg[k])
    return cfg


def trader_atr(bars, period=14):
    if not bars or len(bars) < 2:
        return None
    trues, prev = [], bars[0]["c"]
    for b in bars[1:]:
        trues.append(max(b["h"] - b["l"], abs(b["h"] - prev), abs(b["l"] - prev)))
        prev = b["c"]
    win = trues[-period:]
    return sum(win) / len(win) if win else None


def trader_market_spec(symbol, info, quote, tick, raw_bars, session_open=True, account_currency=""):
    info, quote, tick = info or {}, quote or {}, tick or {}
    digits = int(_f(info.get("digits")) or 5)
    point = _f(info.get("points")) or (10.0 ** -digits)
    bid, ask = _f(quote.get("bid")), _f(quote.get("ask"))
    if bid is not None and ask is not None and ask < bid:
        bid, ask = ask, bid
    bars = sorted([{"t": str(b.get("time") or ""), "o": _f(b.get("openPrice")), "h": _f(b.get("highPrice")), "l": _f(b.get("lowPrice")), "c": _f(b.get("closePrice"))}
                   for b in (raw_bars or ()) if isinstance(b, dict) and None not in (_f(b.get("openPrice")), _f(b.get("highPrice")), _f(b.get("lowPrice")), _f(b.get("closePrice")))],
                  key=lambda x: x["t"])
    atr = trader_atr(bars[-20:], 14) if len(bars) >= 12 else None
    if not atr or atr <= 0:
        return {"symbol": symbol, "ok": False, "digits": digits, "point": point, "session_open": bool(session_open), "reason": "need >= 12 bars"}
    spread_px = (ask - bid) if (bid is not None and ask is not None and ask > bid) else ((_f(info.get("spread")) or 0.0) * point or None)
    contract = _f(info.get("contractSize")) or 0.0
    unit_val = _f(tick.get("tickValue")) or ((_f(tick.get("tickValueMq")) or 0.0) * contract) or 0.0
    if not unit_val and contract and account_currency and str(info.get("profitCurrency") or "").upper() == account_currency.upper():
        unit_val = contract
    return {
        "symbol": symbol, "ok": True, "digits": digits, "point": point, "bid": bid, "ask": ask,
        "spread_price": spread_px, "unit_value": unit_val,
        "min_lots": _f(info.get("minLots")) or 0.01, "max_lots": _f(info.get("maxLots")) or 1000.0,
        "lots_step": _f(info.get("lotsStep")) or 0.01, "session_open": bool(session_open),
        "features": {"atr": atr, "close": bars[-1]["c"]}, "bars": bars, "raw_bars": raw_bars or [],
    }


def trader_position_size(risk_money, stop_dist, unit_val, min_lots=0.01, max_lots=1000.0, lots_step=0.01):
    if not stop_dist or stop_dist <= 0 or not unit_val or unit_val <= 0:
        return None, "missing stop distance or tick value"
    step, floor_l = lots_step or 0.01, min_lots or (lots_step or 0.01)
    raw = risk_money / (stop_dist * unit_val)
    lots = math.floor(raw / step) * step
    if lots < floor_l:
        if raw >= floor_l * 0.999:
            lots = floor_l
        else:
            return None, "risk budget below broker min lot"
    return round(min(lots, max_lots or lots), 6), None


def trader_basket_risk(existing, entries):
    buckets = {}
    for item in list(existing or ()) + list(entries or ()):
        m = _f(item.get("risk_money")) or 0.0
        if m > 0:
            for code in symbol_currencies(item.get("symbol") or ""):
                buckets[code] = buckets.get(code, 0.0) + m
    return buckets


def trader_plan_guard(plan, specs, positions, account, config, day_pnl=0.0):
    out = {"entries": [], "management": [], "rejections": [], "warnings": []}
    equity = _f(account.get("equity")) or _f(account.get("balance")) or 0.0
    if equity <= 0:
        return out
    risk_cap = equity * float(config["risk_pct"]) / 100.0
    basket_cap = equity * float(config["basket_risk_pct"]) / 100.0
    total_cap = equity * float(config["total_risk_pct"]) / 100.0
    daily_cap = equity * float(config["daily_loss_pct"]) / 100.0

    open_pos = list(positions or ())
    open_by_sym, tickets, open_risk = {}, {}, 0.0
    for p in open_pos:
        sym = str(p.get("symbol") or "").upper()
        open_by_sym[sym] = open_by_sym.get(sym, 0) + 1
        tickets[str(p.get("ticket"))] = p
        uv = (_f(p.get("unit_value")) or (specs.get(sym) or {}).get("unit_value") or 0.0)
        sl, ep, lts = _f(p.get("stopLoss")), _f(p.get("openPrice")), _f(p.get("lots"))
        rm = p.get("risk_money") if p.get("risk_money") is not None else (abs(ep - sl) * uv * lts if (sl and ep and lts and uv) else 0.0)
        open_risk += max(0.0, _f(rm) or 0.0)

    for item in (plan or {}).get("management") or ():
        pos = tickets.get(str((item or {}).get("ticket") or ""))
        act = str((item or {}).get("action") or "").lower()
        if not pos or act not in ("hold", "close", "breakeven", "trail"):
            continue
        sym = str(pos.get("symbol") or "").upper()
        spec = specs.get(sym) or {}
        dec = {"ticket": pos.get("ticket"), "symbol": sym, "action": act, "reason": str(item.get("reason") or "")[:160], "position": pos}
        side = "buy" if str(pos.get("type", "")).lower().startswith("buy") else "sell"
        if act == "breakeven":
            entry = _f(pos.get("openPrice"))
            if entry:
                dec["stop"] = round(entry, int(spec.get("digits") or 5))
        elif act == "trail":
            sa, atr = _f(item.get("stop_atr")), (spec.get("features") or {}).get("atr")
            px = spec.get("bid") if side == "buy" else spec.get("ask")
            if not sa or not atr or px is None:
                continue
            dec["stop"] = round(px - atr * sa if side == "buy" else px + atr * sa, int(spec.get("digits") or 5))
        out["management"].append(dec)

    if (_f(day_pnl) or 0.0) <= -daily_cap:
        out["warnings"].append("daily loss limit hit")
        return out

    proposed, seen = [], set()
    for raw in (plan or {}).get("entries") or ():
        if not isinstance(raw, dict):
            continue
        sym, side = str(raw.get("symbol") or "").upper(), str(raw.get("side") or "").lower()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        spec = specs.get(sym)
        if not spec or not spec.get("ok") or side not in SIDES or not spec.get("session_open") or spec.get("bid") is None or spec.get("ask") is None:
            out["rejections"].append({"symbol": sym, "reason": "closed/missing quote"})
            continue
        conf = _clamp(_f(raw.get("confidence")) or 0.0, 0.0, 1.0)
        if conf < float(config["min_confidence"]) or open_by_sym.get(sym, 0) >= int(config["max_per_symbol"]):
            out["rejections"].append({"symbol": sym, "reason": "confidence/symbol cap"})
            continue
        feat = spec.get("features") or {}
        if feat.get("news_minutes") is not None and (feat.get("news_score") or 0.0) >= float(config["news_min_score"]) and feat["news_minutes"] <= float(config["news_blackout_min"]):
            out["rejections"].append({"symbol": sym, "reason": "news blackout"})
            continue
        horizon = _clamp(_f(raw.get("horizon_hours")) or 12.0, 1.0, float(config["max_hold_hours"]))
        sl_atr = _clamp(_f(raw.get("sl_atr")) or 1.5, float(config["min_sl_atr"]), float(config["max_sl_atr"]))
        tp_atr = max(sl_atr * float(config["min_rr"]), _f(raw.get("tp_atr")) or (sl_atr * float(config["min_rr"])))
        atr, spread = feat.get("atr"), spec.get("spread_price")
        cost = (spread / (atr * math.sqrt(horizon))) if (spread is not None and atr) else None
        if cost is None or cost > float(config["max_cost_ratio"]):
            out["rejections"].append({"symbol": sym, "reason": "spread cost too high"})
            continue
        entry_px = spec["ask"] if side == "buy" else spec["bid"]
        sd, d = atr * sl_atr, int(spec.get("digits") or 5)
        levels = {"entry": entry_px, "stop": round(entry_px - sd if side == "buy" else entry_px + sd, d), "target": round(entry_px + atr * tp_atr if side == "buy" else entry_px - atr * tp_atr, d), "stop_distance": sd}
        sf = _clamp(_f(raw.get("size_factor")) or 1.0, 0.1, 1.0) * (_clamp(0.5 + conf, 0.5, 1.0) if config.get("size_by_confidence") else 1.0)
        lots, err = trader_position_size(risk_cap * sf, sd, spec.get("unit_value"), spec.get("min_lots"), spec.get("max_lots"), spec.get("lots_step"))
        if lots is None:
            out["rejections"].append({"symbol": sym, "reason": err})
            continue
        rm = sd * (spec.get("unit_value") or 0.0) * lots
        proposed.append({"symbol": sym, "side": side, "lots": lots, "risk_money": rm, "levels": levels, "confidence": conf,
                         "sl_atr": sl_atr, "tp_atr": tp_atr, "cost_ratio": cost, "ev_atr": raw.get("ev_atr"),
                         "regime": raw.get("regime"), "shap_top": raw.get("shap_top") or [], "edge": str(raw.get("edge") or "")[:200], "features": feat, "spec": spec})

    proposed.sort(key=lambda x: (-x["confidence"], -x["risk_money"]))
    existing_risk = [{"symbol": str(p.get("symbol") or ""), "risk_money": _f(p.get("risk_money"))} for p in open_pos]
    approved_risk = 0.0
    for item in proposed:
        if len(out["entries"]) + len(open_pos) >= int(config["max_positions"]) or open_risk + approved_risk + item["risk_money"] > total_cap:
            out["rejections"].append({"symbol": item["symbol"], "reason": "portfolio risk/position cap"})
            continue
        baskets = trader_basket_risk(existing_risk, out["entries"] + [item])
        if any(m > basket_cap * 1.0001 for m in baskets.values()):
            out["rejections"].append({"symbol": item["symbol"], "reason": "basket cap"})
            continue
        item["baskets"] = baskets
        out["entries"].append(item)
        approved_risk += item["risk_money"]
    return out


def trader_load_state(path=TRADER_STATE_FILE):
    st = {"paper": {"seq": 0, "open": []}, "cycles": 0, "last_cycle": None, "schedule": None, "feed": []}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if isinstance(blob, dict):
            st.update({k: v for k, v in blob.items() if k in st})
    except (OSError, ValueError):
        pass
    return st


def trader_save_state(state, path=TRADER_STATE_FILE):
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def trader_load_journal(path=TRADER_JOURNAL_FILE):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return [r for r in d if isinstance(r, dict)] if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def trader_save_journal(records, path=TRADER_JOURNAL_FILE, limit=2000):
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(list(records or ())[-limit:], fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def trader_update_journal_close(records, closed_item):
    """Updates an open ticket record in-place on close so no duplicate records accumulate."""
    tkt = str(closed_item.get("ticket"))
    for r in reversed(records):
        if str(r.get("ticket")) == tkt and r.get("r") is None:
            r.update(closed_item)
            return
    records.append(closed_item)


def trader_feed_add(state, kind, text, symbol=None, ticket=None, now=None):
    feed = state.setdefault("feed", [])
    feed.append({"at": utc_stamp(), "epoch": now or time.time(), "kind": kind, "text": str(text)[:220], "symbol": symbol, "ticket": ticket})
    del feed[:-120]


def trader_halt_requested():
    return os.path.exists(TRADER_HALT_FILE)


def trader_halt(reason="operator"):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(TRADER_HALT_FILE, "w", encoding="utf-8") as fh:
        json.dump({"at": utc_stamp(), "reason": reason}, fh)


def trader_resume():
    if os.path.exists(TRADER_HALT_FILE):
        os.remove(TRADER_HALT_FILE)


def trader_paper_positions(state):
    return [{
        "ticket": it.get("ticket"), "symbol": it.get("symbol"), "type": "Buy" if it.get("side") == "buy" else "Sell",
        "lots": it.get("lots"), "openPrice": it.get("open_price"), "stopLoss": it.get("sl") or 0,
        "takeprofit": it.get("tp") or 0, "profit": it.get("profit") or 0.0, "risk_money": it.get("risk_money"),
        "open_epoch": it.get("opened_epoch"), "paper": True, "digits": it.get("digits"), "unit_value": it.get("unit_value"),
    } for it in (state.get("paper") or {}).get("open") or ()]


def trader_paper_step(state, quotes, config, now=None):
    now = now or time.time()
    paper = state.setdefault("paper", {"seq": 0, "open": []})
    keep, closed = [], []
    max_hold = float(config.get("max_hold_hours") or 24.0)
    for item in paper.get("open") or ():
        sym = str(item.get("symbol") or "").upper()
        q = quotes.get(sym) or {}
        bid, ask = _f(q.get("bid")), _f(q.get("ask"))
        side, lots, uv = item.get("side"), _f(item.get("lots")) or 0.0, _f(item.get("unit_value")) or 0.0
        sl, tp = _f(item.get("sl")), _f(item.get("tp"))
        exit_px, reason = None, None
        if side == "buy":
            if bid is not None and sl and bid <= sl: exit_px, reason = sl, "stop"
            elif bid is not None and tp and bid >= tp: exit_px, reason = tp, "target"
        else:
            if ask is not None and sl and ask >= sl: exit_px, reason = sl, "stop"
            elif ask is not None and tp and ask <= tp: exit_px, reason = tp, "target"
        if exit_px is None and (now - float(item.get("opened_epoch") or now)) / 3600.0 >= max_hold:
            exit_px, reason = (bid if side == "buy" else ask) or item.get("open_price"), "time_stop"
        if bid is not None and ask is not None:
            item["profit"] = ((bid - item["open_price"]) if side == "buy" else (item["open_price"] - ask)) * uv * lots
        if exit_px is None:
            keep.append(item)
        else:
            risk = _f(item.get("risk_money")) or 1.0
            pnl = (float(exit_px) - item["open_price"]) * (1.0 if side == "buy" else -1.0) * uv * lots
            closed.append({
                "ticket": item.get("ticket"), "symbol": sym, "side": side, "lots": lots,
                "open_price": item["open_price"], "exit_price": float(exit_px), "profit": pnl,
                "risk_money": risk, "r": pnl / risk, "exit_reason": reason,
                "hold_hours": max(0.0, (now - float(item.get("opened_epoch") or now)) / 3600.0),
                "closed_epoch": now, "closed": utc_stamp(), "paper": True,
            })
    paper["open"] = keep
    return closed, keep


def _parse_pos_epoch(pos):
    for key in ("open_epoch", "openTimeMs", "openTimestampUTC", "openTime"):
        val = pos.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            n = float(val)
            while abs(n) > 1e11: n /= 1000.0
            if n > 1e8: return n
        elif isinstance(val, str) and val.strip():
            for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H:%M:%S"):
                try:
                    return datetime.strptime(val.strip()[:19], fmt).replace(tzinfo=timezone.utc).timestamp()
                except ValueError:
                    pass
    return None


def trader_enforce_live(api_fn, book, specs, cfg, now=None):
    """Enforces 24h max hold, weekend close, and missing-SL protection on live/demo orders."""
    now = now or time.time()
    weekend = (datetime.now(timezone.utc).weekday() == 4 and datetime.now(timezone.utc).hour >= 20 and cfg.get("close_on_weekend"))
    max_hold = float(cfg.get("max_hold_hours") or 24.0)
    actions = []
    for p in book:
        tkt, sym = p.get("ticket"), str(p.get("symbol") or "").upper()
        opened = _parse_pos_epoch(p)
        if weekend or (opened and (now - opened) / 3600.0 >= max_hold):
            try:
                api_fn("OrderCloseSafe", ticket=tkt, lots=_f(p.get("lots")) or 0.0)
                actions.append({"ticket": tkt, "symbol": sym, "action": "weekend" if weekend else "time_stop", "ok": True})
            except ApiError as exc:
                actions.append({"ticket": tkt, "symbol": sym, "action": "close_enforce", "ok": False, "error": str(exc)})
            continue
        if not _f(p.get("stopLoss")) and (specs.get(sym) or {}).get("ok"):
            spec = specs[sym]
            atr = (spec.get("features") or {}).get("atr")
            side = "buy" if str(p.get("type", "")).lower().startswith("buy") else "sell"
            entry = _f(p.get("openPrice")) or (spec.get("ask") if side == "buy" else spec.get("bid"))
            if atr and entry:
                d = int(spec.get("digits") or 5)
                sl = round(entry - atr * float(cfg["min_sl_atr"]) if side == "buy" else entry + atr * float(cfg["min_sl_atr"]), d)
                tp = _f(p.get("takeprofit")) or round(entry + atr * float(cfg["min_sl_atr"]) * float(cfg["min_rr"]) if side == "buy" else entry - atr * float(cfg["min_sl_atr"]) * float(cfg["min_rr"]), d)
                try:
                    api_fn("OrderModifySafe", ticket=tkt, stoploss=sl, takeprofit=tp)
                    actions.append({"ticket": tkt, "symbol": sym, "action": "protect_sl", "stop": sl, "ok": True})
                except ApiError as exc:
                    actions.append({"ticket": tkt, "symbol": sym, "action": "protect_sl", "ok": False, "error": str(exc)})
    return actions
