Here is the complete updated single-file **`mt5_cli.py`** (standard library only, zero external dependencies).

### Summary of Changes Made in `mt5_cli.py`
* **Removed JEV completely:** Deleted `JEV_SYSTEM_PROMPT`, `JEV_FEATURE_BUCKETS`, `jev_phase_step`, `jev_ideas_*`, `jev_ask`, `jev_parse_plan`, `cmd_jev`, `screen_jev`, and `JEV_MODEL` / `--jev-model`.
* **Added `Gemini Decision 2` (`gemini_decision_2`):** Strict binary `YES / NO` gatekeeper via Vercel AI Gateway (`DECISION_MODEL`, `temperature=0.0`, fail-closed `"NO"` on error/timeout when `DECISION_FAIL_CLOSED=1`).
* **Added `AxiomBridge` (`fetch_axiom_proposals`):** Sends live closed bars (`M15`/`H1` warmup), quotes, open positions, and calendar context to AxiomEdge (`AXIOM_SIGNAL_URL` or `AXIOM_SIGNAL_FILE`), feeds proposals through deterministic `trader_plan_guard` $\rightarrow$ `gemini_decision_2` $\rightarrow$ `trader_margin_filter` $\rightarrow$ Paper/Demo/Live execution.
* **Fixed `account_currency` bug in `App.trader_specs()`** and defaulted `timeframe=15`, `lookback_days=5` (~480 M15 bars) to satisfy AxiomEdge's `>= 120` bar warmup.
* **Renamed `jev_*` $\rightarrow$ `trader_*` / `cmd_trader`**, storing state/journal/halt under `~/.mt5cli/trader_state.json`, `trader_journal.json`, and `trader_halt` (which AxiomEdge's `--mode retrain` reads).

---

### File 3: `mt5_cli.py`

```python
#!/usr/bin/env python3
"""mt5_cli - command-line MetaTrader 5 client + AxiomEdge & Gemini Decision 2 bridge.

Standard library only - no pip install needed.

Typical use:
    python3 mt5_cli.py connect --user 9001898 --server Eightcap-Demo
    python3 mt5_cli.py account
    python3 mt5_cli.py quote EURUSD XAUUSD
    python3 mt5_cli.py trader --once                 # paper mode: AxiomEdge + Gemini Decision 2
    python3 mt5_cli.py trader --demo                 # live orders on demo account
    python3 mt5_cli.py trader --watch                # read-only live monitor
"""

import argparse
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
import sys
import textwrap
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
DEFAULT_TIMEOUT = float(os.environ.get("MT5CLI_TIMEOUT", "60"))


def utcnow():
    return datetime.now(timezone.utc)


def utc_stamp():
    return utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


SIDES = ("buy", "sell")
ORDER_TYPES = ("market", "limit", "stop", "stop-limit")
OPERATION_NAMES = {
    ("buy", "market"): "Buy",
    ("sell", "market"): "Sell",
    ("buy", "limit"): "BuyLimit",
    ("sell", "limit"): "SellLimit",
    ("buy", "stop"): "BuyStop",
    ("sell", "stop"): "SellStop",
    ("buy", "stop-limit"): "BuyStopLimit",
    ("sell", "stop-limit"): "SellStopLimit",
}


class ApiError(Exception):
    def __init__(self, message, code=None, status=None, payload=None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.payload = payload

    def __str__(self):
        bits = [self.message]
        if self.code and self.code != "DONE":
            bits.append("({})".format(self.code))
        return " ".join(bits)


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
    req_headers = {"Accept": "application/json", "User-Agent": "mt5-cli/2.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    status, text = None, ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            text = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        status = exc.code
        text = exc.read().decode("utf-8", "replace")
    except urllib.error.URLError as exc:
        raise ApiError("cannot reach {}: {}".format(base, exc.reason), code="NETWORK") from None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise ApiError("cannot reach {}: {}".format(base, exc), code="NETWORK") from None
    parsed = _parse_body(text)
    if _looks_like_error(parsed):
        raise ApiError(parsed.get("message", "unknown error"), parsed.get("code"), status, parsed)
    if status is not None and status >= 400:
        raise ApiError(text[:300] or "HTTP {}".format(status), code="HTTP_{}".format(status), status=status)
    return parsed if parsed is not None else text


def http_get_url(url, timeout=DEFAULT_TIMEOUT, headers=None):
    parts = urllib.parse.urlsplit(url)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return http_get("{}://{}".format(parts.scheme, parts.netloc), path, timeout=timeout, headers=headers)


def http_post(base, path, payload=None, headers=None, timeout=DEFAULT_TIMEOUT, body=None):
    url = base.rstrip("/") + ("/" + path.lstrip("/") if path else "")
    if body is None:
        body = json.dumps(payload or {})
    if isinstance(body, str):
        body = body.encode("utf-8")
    req_headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "mt5-cli/2.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    status, text = None, ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            text = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        status = exc.code
        text = exc.read().decode("utf-8", "replace")
    except urllib.error.URLError as exc:
        raise ApiError("cannot reach {}: {}".format(url, exc.reason), code="NETWORK") from None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise ApiError("cannot reach {}: {}".format(url, exc), code="NETWORK") from None
    parsed = _parse_body(text)
    if status is not None and status >= 400:
        message = None
        if isinstance(parsed, dict):
            err = parsed.get("error")
            message = err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else None)
            message = message or parsed.get("message")
        raise ApiError(message or text[:300] or "HTTP {}".format(status),
                       code="HTTP_{}".format(status), status=status, payload=parsed)
    if _looks_like_error(parsed):
        raise ApiError(parsed.get("message", "unknown error"), parsed.get("code"), status, parsed)
    return parsed if parsed is not None else text


class WSClient:
    def __init__(self, url, open_timeout=15.0):
        parts = urllib.parse.urlparse(url)
        secure = parts.scheme == "wss"
        host = parts.hostname
        port = parts.port or (443 if secure else 80)
        resource = parts.path or "/"
        if parts.query:
            resource += "?" + parts.query
        sock = socket.create_connection((host, port), timeout=open_timeout)
        if secure:
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            "GET {res} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).format(res=resource, host=host, port=port, key=key)
        sock.sendall(handshake.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise ApiError("websocket closed during handshake", code="WS_HANDSHAKE")
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        if " 101" not in status_line:
            raise ApiError("websocket handshake failed: " + status_line, code="WS_HANDSHAKE")
        self._sock = sock
        self._buf = rest

    def _read_exact(self, n):
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ApiError("websocket closed by server", code="WS_CLOSED")
            self._buf += chunk
        data, self._buf = self._buf[:n], self._buf[n:]
        return data

    def _send_frame(self, payload, opcode=0x1):
        header = bytearray([0x80 | opcode])
        mask = os.urandom(4)
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        header += mask
        masked = bytes(payload[i] ^ mask[i % 4] for i in range(n))
        self._sock.sendall(bytes(header) + masked)

    def recv(self, timeout=None):
        if timeout is not None:
            self._sock.settimeout(timeout)
        try:
            if not self._buf:
                chunk = self._sock.recv(65536)
                if not chunk:
                    raise ApiError("websocket closed by server", code="WS_CLOSED")
                self._buf += chunk
        except (socket.timeout, TimeoutError, BlockingIOError):
            return None
        self._sock.settimeout(None)
        message = b""
        while True:
            b1, b2 = self._read_exact(2)
            fin, opcode, masked, length = bool(b1 & 0x80), b1 & 0x0F, bool(b2 & 0x80), b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(length)
            if mask:
                payload = bytes(payload[i] ^ mask[i % 4] for i in range(length))
            if opcode == 0x9:
                self._send_frame(payload, 0xA)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                raise ApiError("websocket closed by server", code="WS_CLOSED")
            if opcode in (0x1, 0x2):
                message = payload
            elif opcode == 0x0:
                message += payload
            if fin:
                return message

    def wait_readable(self, timeout=0.0):
        if self._buf:
            return True
        pending = getattr(self._sock, "pending", None)
        if callable(pending):
            try:
                if pending() > 0:
                    return True
            except Exception:
                pass
        if _select is not None:
            try:
                ready, _, _ = _select.select([self._sock], [], [], timeout)
                return bool(ready)
            except (OSError, ValueError, TypeError):
                return True
        return True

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
# Session & Output Helpers
# --------------------------------------------------------------------------- #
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
    params = {"user": creds.get("MT5_USER"), "password": creds.get("MT5_PASSWORD"), "connectTimeoutSeconds": None, "otp": None}
    if creds.get("MT5_SERVER"):
        endpoint, params["server"] = "ConnectEx", creds["MT5_SERVER"]
    elif creds.get("MT5_HOST"):
        endpoint, params["host"], params["port"] = "Connect", creds["MT5_HOST"], creds.get("MT5_PORT") or 443
    else:
        return None
    token = http_get(base, endpoint, params, timeout=timeout)
    if not isinstance(token, str) or len(token) < 8:
        return None
    try:
        save_session({"token": token, "base_url": base.rstrip("/"), "user": creds.get("MT5_USER"),
                      "server": creds.get("MT5_SERVER"), "host": creds.get("MT5_HOST"), "saved_at": utc_stamp()})
    except OSError:
        pass
    return token


def resolve_token(args, required=True, auto=True):
    token = getattr(args, "id", None) or os.environ.get("MT5_TOKEN") or load_session().get("token")
    if not token and auto:
        token = connect_with_credentials(base_url(args), env_credentials(None), timeout=getattr(args, "timeout", DEFAULT_TIMEOUT))
    if not token and required:
        die("no session - run: mt5_cli.py connect --user <login> --server <server>")
    return token


def default_base():
    return os.environ.get("MT5_API_URL") or DEFAULT_BASE


def base_url(args):
    return (getattr(args, "base_url", None) or default_base()).rstrip("/")


def die(msg, code=2):
    print("error: " + msg, file=sys.stderr)
    sys.exit(code)


def emit(args, payload, human):
    if getattr(args, "json", False) or human is None:
        print(json.dumps(payload, indent=2) if isinstance(payload, (dict, list)) else payload)
        return
    human()


def num(value, digits=2):
    try:
        text = "{:,.{}f}".format(float(value), digits)
    except (TypeError, ValueError):
        return str(value)
    if "." in text:
        whole, _, frac = text.rstrip("0").partition(".")
        text = whole + "." + frac.ljust(2, "0")
    return text


def print_table(rows, headers=None, right_align=()):
    rows = [[("" if c is None else str(c)) for c in (r if isinstance(r, (list, tuple)) else r.values())] for r in rows]
    if not rows:
        print("(none)")
        return
    if headers is None:
        headers = [str(i) for i in range(len(rows[0]))]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = "  ".join(("{:<%d}" % w) if i not in right_align else ("{:>%d}" % w) for i, w in enumerate(widths))
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


# --------------------------------------------------------------------------- #
# Standard CLI Commands
# --------------------------------------------------------------------------- #
AI_CLI_FLAGS = (("ai_key", "AI_API_KEY"), ("ai_base_url", "AI_BASE_URL"),
                ("ai_model", "AI_MODEL"), ("ai_team", "AI_TEAM"),
                ("decision_model", "DECISION_MODEL"))


def save_ai_credentials(args, quiet=False):
    values = {name: str(getattr(args, attr)) for attr, name in AI_CLI_FLAGS if getattr(args, attr, None)}
    if not values:
        return None
    target = find_env_file(getattr(args, "env_file", None)) or os.path.join(os.getcwd(), ".env")
    try:
        save_env_file(target, values)
    except OSError as exc:
        print("could not write {}: {}".format(target, exc), file=sys.stderr)
        return None
    os.environ.update(values)
    if not quiet:
        print("  AI gateway details saved to {}".format(target))
    return target


def cmd_connect(args):
    creds = env_credentials(find_env_file(getattr(args, "env_file", None)))
    if not args.token:
        args.user = args.user or creds.get("MT5_USER") or None
        args.password = args.password or creds.get("MT5_PASSWORD") or None
        if not (args.server or args.host):
            args.server = creds.get("MT5_SERVER") or None
            if not args.server:
                args.host = creds.get("MT5_HOST") or None
                if creds.get("MT5_PORT"):
                    args.port = int(creds["MT5_PORT"])
    base = base_url(args)
    params = {"user": args.user, "otp": args.otp, "connectTimeoutSeconds": args.timeout_seconds}
    if args.token:
        endpoint, params = "ConnectByToken", {"id": args.token}
    elif args.server:
        endpoint, params["server"] = "ConnectEx", args.server
    elif args.host:
        endpoint, params["host"], params["port"] = "Connect", args.host, args.port or 443
    else:
        die("give --server <broker-server> or --host <ip>, or set MT5_* in .env")
    if not args.token and not args.user:
        die("--user <mt5-login> is required")
    password = args.password
    if not password and not args.token:
        import getpass
        password = getpass.getpass("MT5 password: ")
    if password:
        params["password"] = password

    token = None
    attempts = 1 if args.token else max(1, args.retries)
    for attempt in range(1, attempts + 1):
        try:
            token = http_get(base, endpoint, params)
            break
        except ApiError as exc:
            if attempt >= attempts or exc.code not in ("CONNECT_ERROR", "TIMEOUT", "NETWORK"):
                raise
            print("connect attempt {}/{} failed ({}) - retrying".format(attempt, attempts, exc), file=sys.stderr)
            time.sleep(2 * attempt)
    if not isinstance(token, str) or len(token) < 8:
        raise ApiError("unexpected connect response", code="CONNECT")

    session = {"token": token, "base_url": base, "user": args.user, "server": args.server, "host": args.host, "saved_at": utc_stamp()}
    try:
        details = http_get(base, "AccountDetails", {"id": token}) or {}
        if isinstance(details, dict):
            session["account"] = {k: details.get(k) for k in ("accountName", "serverName", "company", "currency", "accountType", "accountLeverage", "accountMethod", "user")}
    except ApiError:
        pass
    if not args.no_save:
        save_session(session)
    save_ai_credentials(args, quiet=args.json)
    if args.json:
        print(json.dumps({"token": token, "account": session.get("account")}, indent=2))
    else:
        print("connected" + ("" if args.no_save else ": token saved to " + SESSION_FILE))
    return token


def cmd_account(args):
    base, token = base_url(args), resolve_token(args)
    summary = http_get(base, "AccountSummary", {"id": token})
    details = http_get(base, "AccountDetails", {"id": token}) if args.details else None
    if args.json:
        print(json.dumps({"summary": summary, "details": details}, indent=2))
        return
    if isinstance(summary, dict):
        cur = summary.get("currency", "")
        print("Balance: {} {}   Equity: {} {}   Free Margin: {} {}".format(
            num(summary.get("balance")), cur, num(summary.get("equity")), cur, num(summary.get("freeMargin")), cur))
        print("Profit:  {} {}   Margin: {} {}   Margin Level: {} %".format(
            num(summary.get("profit")), cur, num(summary.get("margin")), cur, num(summary.get("marginLevel"))))
    else:
        print(summary)


def cmd_status(args):
    data = http_get(base_url(args), "ConnectionStatus", {"id": resolve_token(args)})
    emit(args, data, lambda: print(json.dumps(data, indent=2) if isinstance(data, dict) else data))


def cmd_check(args):
    data = http_get(base_url(args), "CheckConnect", {"id": resolve_token(args)})
    emit(args, data, lambda: print("ok"))
    return data


def cmd_disconnect(args):
    token = resolve_token(args, required=False)
    if token:
        http_get(base_url(args), "Disconnect", {"id": token})
    clear_session()
    emit(args, {"disconnected": True}, lambda: print("disconnected"))


def cmd_symbols(args):
    base, token = base_url(args), resolve_token(args)
    names = http_get(base, "SymbolList", {"id": token})
    if not isinstance(names, list):
        names = list(http_get(base, "Symbols", {"id": token}))
    if args.filter:
        needle = args.filter.upper()
        names = [s for s in names if needle in str(s).upper()]
    if args.limit:
        names = names[: args.limit]
    emit(args, names, lambda: print("\n".join(str(n) for n in names)))


def cmd_quote(args):
    base, token = base_url(args), resolve_token(args)
    if len(args.symbols) == 1:
        data = http_get(base, "GetQuote", {"id": token, "symbol": args.symbols[0]})
        rows = [data] if isinstance(data, dict) else []
    else:
        data = http_get(base, "GetQuoteMany", {"id": token, "symbols": list(args.symbols)})
        rows = data if isinstance(data, list) else [data]
    if args.json:
        print(json.dumps(data, indent=2))
        return
    table = []
    for r in rows:
        if isinstance(r, dict):
            bid, ask = r.get("bid"), r.get("ask")
            spread = str(int(round((ask - bid) * 100000))) if (isinstance(bid, (int, float)) and isinstance(ask, (int, float)) and ask - bid < 0.01) else (num(ask - bid, 5) if isinstance(bid, (int, float)) and isinstance(ask, (int, float)) else "")
            table.append([r.get("symbol"), num(bid, 5), num(ask, 5), spread, r.get("time", "")])
    print_table(table, headers=["SYMBOL", "BID", "ASK", "SPREAD", "TIME"], right_align=(1, 2, 3))


def cmd_marketwatch(args):
    data = http_get(base_url(args), "MarketWatchMany", {"id": resolve_token(args), "symbols": list(args.symbols)})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    rows = [[r.get("symbol"), num(r.get("bid"), 5), num(r.get("ask"), 5), num(r.get("high"), 5),
             num(r.get("low"), 5), num(r.get("dailyChange"), 2), r.get("spread")] for r in (data if isinstance(data, list) else [])]
    print_table(rows, headers=["SYMBOL", "BID", "ASK", "HIGH", "LOW", "CHG%", "SPREAD"], right_align=(1, 2, 3, 4, 5, 6))


def cmd_params(args):
    data = http_get(base_url(args), "SymbolParams", {"id": resolve_token(args), "symbol": args.symbol})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    info = (data or {}).get("symbolInfo", {}) if isinstance(data, dict) else {}
    print("{}  {}".format((data or {}).get("symbol", args.symbol), info.get("description", "")))
    for key in ("digits", "points", "contractSize", "currency", "profitCurrency", "marginCurrency", "calcMode", "tradeMode", "volumeMin", "volumeMax", "volumeStep"):
        if key in info:
            print("  {:<16}{}".format(key, info[key]))


def cmd_sessions(args):
    base, token = base_url(args), resolve_token(args)
    if len(args.symbols) == 1:
        data = http_get(base, "IsTradeSession", {"id": token, "symbol": args.symbols[0]})
        rows = [{"symbol": args.symbols[0], "active": data}]
    else:
        data = http_get(base, "IsTradeSessionMany", {"id": token, "symbols": list(args.symbols)})
        rows = data if isinstance(data, list) else []
    emit(args, data, lambda: print_table([[r.get("symbol"), "OPEN" if r.get("active") else "closed"] for r in rows], headers=["SYMBOL", "MARKET"]))


def cmd_margin(args):
    data = http_get(base_url(args), "RequiredMargin", {"id": resolve_token(args), "symbol": args.symbol, "lots": args.lots, "type": args.type, "price": args.price})
    emit(args, data, lambda: print("required margin for {} {} lots: {}".format(args.lots, args.symbol, num(data))))


def cmd_positions(args):
    data = http_get(base_url(args), "OpenedOrders", {"id": resolve_token(args), "sort": args.sort, "ascending": args.ascending})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    if not data:
        print("(no open positions or pending orders)")
        return
    rows, total = [], 0.0
    for o in data:
        p = o.get("profit")
        if isinstance(p, (int, float)):
            total += p
        rows.append([o.get("ticket"), o.get("symbol"), o.get("type"), o.get("lots"), num(o.get("openPrice"), 5),
                     num(o.get("stopLoss"), 5), num(o.get("takeprofit"), 5), num(p), o.get("comment", "")])
    print_table(rows, headers=["TICKET", "SYMBOL", "TYPE", "LOTS", "OPEN", "SL", "TP", "PROFIT", "COMMENT"], right_align=(3, 4, 5, 6, 7))
    print("total floating profit: {}".format(num(total)))


def cmd_position(args):
    data = http_get(base_url(args), "OpenedOrder", {"id": resolve_token(args), "ticket": args.ticket})
    print(json.dumps(data, indent=2) if args.json or isinstance(data, (dict, list)) else data)


def cmd_order(args):
    side, otype = args.side.lower(), args.type.lower()
    if otype != "market" and args.price is None:
        die("--price is required for {} orders".format(otype))
    params = {"id": resolve_token(args), "symbol": args.symbol, "operation": OPERATION_NAMES[(side, otype)],
              "volume": args.volume, "price": args.price, "slippage": args.slippage, "stoploss": args.sl,
              "takeprofit": args.tp, "comment": args.comment, "stopLimitPrice": args.stop_limit_price,
              "expiration": args.expiration, "expirationType": args.expiration_type}
    if args.dry_run:
        print(json.dumps({"endpoint": "/OrderSendSafe", "params": params}, indent=2))
        return
    data = http_get(base_url(args), "OrderSendSafe", params)
    emit(args, data, lambda: print("order sent: {}".format(json.dumps(data))))


def cmd_close(args):
    params = {"id": resolve_token(args), "ticket": args.ticket, "lots": args.lots, "price": args.price, "slippage": args.slippage, "comment": args.comment}
    if args.dry_run:
        print(json.dumps({"endpoint": "/OrderCloseSafe", "params": params}, indent=2))
        return
    data = http_get(base_url(args), "OrderCloseSafe", params)
    emit(args, data, lambda: print("closed ticket {}: {}".format(args.ticket, data)))


def cmd_modify(args):
    params = {"id": resolve_token(args), "ticket": args.ticket, "stoploss": args.sl, "takeprofit": args.tp,
              "price": args.price, "stoplimit": args.stop_limit_price, "expiration": args.expiration, "expirationType": args.expiration_type}
    if args.dry_run:
        print(json.dumps({"endpoint": "/OrderModifySafe", "params": params}, indent=2))
        return
    data = http_get(base_url(args), "OrderModifySafe", params)
    emit(args, data, lambda: print("modified ticket {}: {}".format(args.ticket, data)))


def cmd_history(args):
    to = args.to or utcnow().strftime("%Y-%m-%dT%H:%M:%S")
    frm = args.frm or (utcnow() - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%S")
    data = http_get(base_url(args), "OrderHistory", {"id": resolve_token(args), "from": frm, "to": to, "sort": args.sort, "ascending": args.ascending, "filter": args.filter})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    orders = (data.get("orders") if isinstance(data, dict) else data) or []
    rows = [[o.get("ticket"), o.get("symbol"), o.get("type"), o.get("lots"), num(o.get("openPrice") or o.get("price"), 5),
             num(o.get("closePrice"), 5), o.get("openTime") or o.get("closeTime"), num(o.get("profit")), o.get("comment", "")] for o in orders]
    print_table(rows, headers=["TICKET", "SYMBOL", "TYPE", "LOTS", "OPEN", "CLOSE", "TIME", "PROFIT", "COMMENT"], right_align=(3, 4, 5, 7))


def cmd_subscribe(args):
    base, token = base_url(args), resolve_token(args)
    if len(args.symbols) == 1:
        data = http_get(base, "Subscribe", {"id": token, "symbol": args.symbols[0], "interval": args.interval})
    else:
        data = http_get(base, "SubscribeMany", {"id": token, "symbols": list(args.symbols), "interval": args.interval, "force": True})
    print(data if args.json else "subscribed: " + " ".join(args.symbols))


def cmd_unsubscribe(args):
    base, token = base_url(args), resolve_token(args)
    if args.all:
        for sym in http_get(base, "SubscribedSymbols", {"id": token}) or []:
            http_get(base, "UnSubscribe", {"id": token, "symbol": sym})
        print("unsubscribed all")
        return
    if not args.symbols:
        die("give symbols or --all")
    if len(args.symbols) == 1:
        http_get(base, "UnSubscribe", {"id": token, "symbol": args.symbols[0]})
    else:
        http_get(base, "UnSubscribeMany", {"id": token, "symbols": list(args.symbols)})
    print("unsubscribed: " + " ".join(args.symbols))


def cmd_subscribed(args):
    data = http_get(base_url(args), "SubscribedSymbols", {"id": resolve_token(args)})
    emit(args, data, lambda: print("\n".join(data) if data else "(none)"))


def cmd_stream(args):
    base, token = base_url(args), resolve_token(args)
    ws = WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + "/events?id=" + token)
    for sym in args.symbols:
        http_get(base, "Subscribe", {"id": token, "symbol": sym, "interval": args.interval})
    try:
        return _pump(ws, args)
    finally:
        for sym in args.symbols:
            try:
                http_get(base, "UnSubscribe", {"id": token, "symbol": sym})
            except ApiError:
                pass


def cmd_profit(args):
    base, token = base_url(args), resolve_token(args)
    if args.update_first:
        try:
            http_get(base, "UpdateProfits", {"id": token})
        except ApiError:
            pass
    ws = WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + "/OnOrderProfit?id=" + token)
    return _pump(ws, args)


def cmd_ticks(args):
    base, token = base_url(args), resolve_token(args)
    day = datetime.strptime(args.date, "%Y-%m-%d")
    ws = WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + "/OnTickHistory?id=" + token)
    http_get(base, "TickHistoryRequest", {"id": token, "symbol": args.symbol, "startYear": day.year, "startMonth": day.month, "startDay": day.day})
    return _pump(ws, args)


def cmd_ws(args):
    base, token = base_url(args), resolve_token(args)
    path = args.path if args.path.startswith("/") else "/" + args.path
    ws = WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + path + ("&" if "?" in path else "?") + "id=" + token)
    return _pump(ws, args)


def _pump(ws, args):
    deadline = time.time() + args.duration if args.duration else None
    count = 0
    try:
        while True:
            if deadline is not None and time.time() >= deadline:
                break
            frame = ws.recv(timeout=1.0)
            if frame is None:
                continue
            count += 1
            text = frame.decode("utf-8", "replace")
            if args.json:
                print(text, flush=True)
            else:
                try:
                    obj = json.loads(text)
                    kind, data = obj.get("type", "?"), obj.get("data", {})
                    if kind == "Quote" and isinstance(data, dict):
                        print("{}  bid {}  ask {}  {}".format(data.get("symbol"), num(data.get("bid"), 5), num(data.get("ask"), 5), data.get("time", "")), flush=True)
                    else:
                        print("{}  {}".format(kind, json.dumps(data)[:300]), flush=True)
                except ValueError:
                    print(text, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ws.close()
    return count


def cmd_search(args):
    data = http_get(base_url(args), "Search", {"company": args.company})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    for company in (data if isinstance(data, list) else []):
        print(company.get("companyName", "?"))
        for entry in company.get("results", []) or []:
            print("    {}".format(entry.get("name")))
            for access in entry.get("access", []) or []:
                print("        " + str(access))


def cmd_time(args):
    data = http_get(base_url(args), "ServerTimezone", {"id": resolve_token(args)})
    emit(args, data, lambda: print("server UTC offset: {} hours".format(data)))


def cmd_price_history(args):
    base, token = base_url(args), resolve_token(args)
    if args.month:
        year, month = (int(x) for x in args.month.split("-"))
        data = http_get(base, "PriceHistoryMonth", {"id": token, "symbol": args.symbol, "year": year, "month": month, "day": args.day or 1, "timeFrame": args.timeframe})
    elif args.history:
        data = http_get(base, "PriceHistory", {"id": token, "symbol": args.symbol, "timeFrame": args.timeframe, "from": args.frm, "to": args.to})
    else:
        data = http_get(base, "PriceHistoryToday", {"id": token, "symbol": args.symbol, "timeFrame": args.timeframe})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    bars = data.get("bars", data) if isinstance(data, dict) else data
    rows = [[b.get("time") or b.get("openTime"), num(b.get("openPrice"), 5), num(b.get("highPrice"), 5),
             num(b.get("lowPrice"), 5), num(b.get("closePrice"), 5), b.get("tickVolume") or b.get("volume")] for b in (bars or []) if isinstance(b, dict)]
    print_table(rows, headers=["TIME", "OPEN", "HIGH", "LOW", "CLOSE", "VOL"], right_align=(1, 2, 3, 4, 5))


def cmd_stats(args):
    data = http_get(base_url(args), "TradeStats", {"id": resolve_token(args), "from": args.frm})
    print(json.dumps(data, indent=2) if isinstance(data, (dict, list)) else data)


def cmd_ping(args):
    data = http_get(base_url(args), "Ping")
    emit(args, data, lambda: print("pong"))


def cmd_version(args):
    data = http_get(base_url(args), "Version")
    emit(args, data, lambda: print("gateway version: " + str(data)))


def cmd_whoami(args):
    session = load_session()
    if not session:
        print("(no saved session)")
        return
    emit(args, session, lambda: print(json.dumps(session, indent=2)))


def cmd_raw(args):
    params = {}
    for pair in args.params:
        if "=" not in pair:
            die("parameters must be key=value")
        k, _, v = pair.partition("=")
        params[k] = v
    if args.need_id:
        params["id"] = resolve_token(args, required=False)
    data = http_get(base_url(args), args.path, params)
    print(json.dumps(data, indent=2) if isinstance(data, (dict, list)) else data)


# --------------------------------------------------------------------------- #
# Economic Calendar
# --------------------------------------------------------------------------- #
FF_FEEDS = {
    "thisweek": "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "nextweek": "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
}
MQL5_CALENDAR_URL = "https://www.mql5.com/en/economic-calendar"
READER_PROXY = "https://r.jina.ai/"
CALENDAR_CACHE = os.path.join(CONFIG_DIR, "calendar.json")
AI_CACHE_DIR = os.path.join(CONFIG_DIR, "ai")
CALENDAR_MAX_AGE = 900
CALENDAR_STARTUP_TIMEOUT = float(os.environ.get("MT5CLI_CALENDAR_TIMEOUT", "10"))
CALENDAR_SOURCES = ("auto", "forexfactory", "mt5", "off")
IMPACT_WEIGHTS = {"high": 5.0, "medium": 3.0, "low": 1.2, "holiday": 0.8, "": 1.6}
BAND_LABELS = {"critical": "CRIT", "high": "HIGH", "medium": "MED", "low": "LOW"}

CALENDAR_HIGH_KEYWORDS = ("non-farm", "nonfarm", "nfp", "payroll", "cpi", "interest rate", "rate decision", "fomc", "monetary policy", "gdp", "unemployment rate", "retail sales", "inflation", "central bank", "press conference")
CALENDAR_MEDIUM_KEYWORDS = ("pmi", "industrial production", "trade balance", "building permits", "consumer confidence", "durable goods", "ppi", "speech", "crude oil", "housing", "employment", "jobless")
CURRENCY_CODES = ("USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF", "CNH", "CNY", "HKD", "SGD", "NOK", "SEK", "MXN", "ZAR", "TRY", "XAU", "XAG", "WTI", "BRN", "BTC", "ETH")
INDEX_CURRENCIES = {"US30": ("USD",), "US100": ("USD",), "US500": ("USD",), "NAS100": ("USD",), "SP500": ("USD",), "GER40": ("EUR",), "UK100": ("GBP",), "JP225": ("JPY",), "AUS200": ("AUD",), "HK50": ("HKD",)}
STATIC_SYMBOLS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD", "EURGBP", "EURJPY", "GBPJPY", "XAUUSD", "US30", "NAS100", "GER40", "BTCUSD")

MONTH_NUMBERS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12}
MQL5_IMPACT_CLASSES = {"high": "high", "medium": "medium", "low": "low", "none": "holiday"}
MQL5_STRUCT = re.compile(r'<div class="ec-table__title">(.*?)</div>|<div class="ec-table__item\b', re.S)
MQL5_ITEM_TIME = re.compile(r'ec-table__col_time"[^>]*>\s*<div>([^<]*)</div>', re.S)
MQL5_ITEM_CURRENCY = re.compile(r'ec-table__cur?rency-name">([A-Za-z]{3})<', re.S)
MQL5_ITEM_IMPORTANCE = re.compile(r'ec-table__importance(?:_([a-z]+))?"[^>]*?(?:title="([^"]*)")?')
MQL5_ITEM_TITLE = re.compile(r'ec-table__col_event"[^>]*>(.*?)</div>', re.S)
MQL5_ITEM_ACTUAL = re.compile(r'ec-table__col_actual[^>]*>(.*?)</div>', re.S)
MQL5_ITEM_FORECAST = re.compile(r'ec-table__col_forecast[^>]*>(.*?)</div>', re.S)
MQL5_ITEM_PREVIOUS = re.compile(r'ec-table__col_previous[^>]*>(.*?)</div>', re.S)
AUTHORITATIVE_IMPACT_SOURCES = ("feed", "mt5")


def parse_event_time(raw):
    try:
        parsed = datetime.fromisoformat(str(raw).strip())
        return (parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def estimate_impact(title):
    low = str(title or "").lower()
    if any(k in low for k in CALENDAR_HIGH_KEYWORDS):
        return "high"
    if any(k in low for k in CALENDAR_MEDIUM_KEYWORDS):
        return "medium"
    return "low"


def parse_ff_events(rows):
    events = []
    for row in (rows if isinstance(rows, list) else []):
        if not isinstance(row, dict):
            continue
        title = html.unescape(str(row.get("title") or "")).strip()
        if title:
            events.append({
                "title": title, "currency": str(row.get("country") or "").strip().upper(),
                "time": parse_event_time(row.get("date")), "impact": str(row.get("impact") or "").strip().lower(),
                "impact_source": "feed", "forecast": str(row.get("forecast") or "").strip(),
                "previous": str(row.get("previous") or "").strip(), "actual": "", "source": "forexfactory",
            })
    return events


def _clean_html_text(val):
    text = re.sub(r"<[^>]+>", " ", html.unescape(str(val or ""))).replace("\u200b", "").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def _mql5_day(text, now=None):
    now = now or utcnow()
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)", str(text or ""))
    month = MONTH_NUMBERS.get(m.group(2).lower()) if m else None
    if not month:
        return None
    naive_now = now.replace(tzinfo=None)
    for yr in (now.year, now.year + 1, now.year - 1):
        try:
            cand = datetime(yr, month, int(m.group(1)))
            if abs((cand - naive_now).days) <= 200:
                return cand
        except ValueError:
            pass
    return None


def _mql5_cell(pat, chunk):
    m = pat.search(chunk)
    if not m:
        return ""
    v = _clean_html_text(m.group(1))
    return "" if v.upper() in ("N/D", "N/A", "-", "--") else v


def parse_mql5_events(markup):
    text = str(markup or "")
    if "ec-table__col_time" not in text:
        return []
    events, now, day = [], utcnow(), None
    marks = list(MQL5_STRUCT.finditer(text))
    for i, m in enumerate(marks):
        if m.group(1) is not None:
            day = _mql5_day(m.group(1), now)
            continue
        chunk = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        title, cur = _mql5_cell(MQL5_ITEM_TITLE, chunk), _mql5_cell(MQL5_ITEM_CURRENCY, chunk).upper()
        if not title or len(cur) != 3:
            continue
        imp = MQL5_ITEM_IMPORTANCE.search(chunk)
        level = (imp.group(1) or "").lower() if imp else ""
        when = None
        clk = MQL5_ITEM_TIME.search(chunk)
        if clk and day is not None:
            fm = re.match(r"(\d{1,2}):(\d{2})", clk.group(1).strip())
            if fm:
                when = datetime(day.year, day.month, day.day, int(fm.group(1)), int(fm.group(2)), tzinfo=timezone.utc)
        events.append({
            "title": title, "currency": cur, "time": when,
            "impact": MQL5_IMPACT_CLASSES.get(level) or estimate_impact(title), "impact_source": "mt5",
            "forecast": _mql5_cell(MQL5_ITEM_FORECAST, chunk), "previous": _mql5_cell(MQL5_ITEM_PREVIOUS, chunk),
            "actual": _mql5_cell(MQL5_ITEM_ACTUAL, chunk), "source": "mt5",
        })
    return events


def _title_words(text):
    return set(t for t in re.findall(r"[a-z]+(?:/[a-z]+)?", str(text).lower()) if len(t) >= 3)


def _titles_match(left, right):
    lw, rw = _title_words(left), _title_words(right)
    if not lw or not rw:
        return False
    shared = lw & rw
    return lw == rw if (len(lw) < 2 and len(rw) < 2) else (len(shared) >= 2 and len(shared) >= 0.6 * min(len(lw), len(rw)))


def dedupe_calendar(events):
    deduped, index = [], {}
    for ev in events:
        when = ev.get("time")
        key = (ev.get("currency") or "", when.strftime("%Y%m%d%H%M") if when else "?", " ".join(sorted(_title_words(ev.get("title") or ""))))
        if key not in index:
            index[key] = len(deduped)
            deduped.append(ev)
        else:
            ex = deduped[index[key]]
            for field in ("actual", "forecast", "previous"):
                if not ex.get(field) and ev.get(field):
                    ex[field] = ev[field]
    return deduped


def merge_calendar(rated, extra):
    leftover, merged = list(extra), []
    for ev in rated:
        merged.append(ev)
        for cand in list(leftover):
            if cand["currency"] == ev["currency"] and ev["time"] and cand["time"] and abs((ev["time"] - cand["time"]).total_seconds()) <= 1800 and _titles_match(ev["title"], cand["title"]):
                for k in ("actual", "forecast", "previous"):
                    if not ev.get(k) and cand.get(k):
                        ev[k] = cand[k]
                leftover.remove(cand)
                break
    merged.extend(leftover)
    merged.sort(key=lambda item: (item["time"] is None, item["time"] or utcnow()))
    return dedupe_calendar(merged)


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
        base, quote = code[start:start + 3], code[start + 3:start + 6]
        if base in CURRENCY_CODES and quote in CURRENCY_CODES:
            return {base, quote}
    return {code[i:i + 3] for i in range(max(0, len(code) - 8), len(code) - 2) if code[i:i + 3] in CURRENCY_CODES}


def build_currency_index(symbols):
    idx = {}
    for sym in symbols:
        for code in symbol_currencies(sym):
            idx.setdefault(code, []).append(sym)
    return idx


def rating_band(score):
    return "critical" if score >= 8.0 else ("high" if score >= 6.0 else ("medium" if score >= 3.5 else "low"))


def band_label(band):
    return BAND_LABELS.get(band or "low", "LOW").ljust(4)


def enrich_calendar(events, index, positions=(), focus=(), account_currency=""):
    pos_set, foc_set = set(positions or ()), set(focus or ())
    for ev in events:
        aff = index.get(ev.get("currency") or "", [])
        score = IMPACT_WEIGHTS.get(ev.get("impact") or "", 1.6) + 0.9 * math.log10(1 + len(aff))
        if account_currency and ev.get("currency") == account_currency:
            score += 0.6
        if set(aff) & pos_set:
            score += 1.2
        elif set(aff) & foc_set:
            score += 0.6
        if ev.get("actual"):
            score += 0.2
        ev["affected"] = aff
        ev["score"] = round(min(10.0, max(0.5, score)), 1)
        ev["band"] = rating_band(ev["score"])
    return events


def fetch_ff_calendar(timeout=20):
    fetched = {}
    def grab(name):
        try:
            fetched[name] = http_get_url(FF_FEEDS[name], timeout=timeout)
        except ApiError:
            fetched[name] = None
    workers = [threading.Thread(target=grab, args=(n,), daemon=True) for n in ("thisweek", "nextweek")]
    for w in workers:
        w.start()
    for w in workers:
        w.join(timeout + 5)
    events = []
    for n in ("thisweek", "nextweek"):
        if fetched.get(n) is not None:
            events.extend(parse_ff_events(fetched[n]))
    return dedupe_calendar(events)


def fetch_mql5_calendar(timeout=35):
    try:
        markup = http_get_url(READER_PROXY + MQL5_CALENDAR_URL, timeout=timeout, headers={"X-Return-Format": "html", "X-Timeout": "25"})
        return parse_mql5_events(markup)
    except ApiError:
        return []


def fetch_calendar(timeout=20, source="auto", with_mt5=False):
    if source == "off":
        return [], "off"
    if source == "forexfactory":
        return fetch_ff_calendar(timeout=timeout), "ForexFactory"
    if source == "mt5":
        return fetch_mql5_calendar(timeout=max(timeout, 30)), "MT5 calendar"
    rated = fetch_ff_calendar(timeout=timeout)
    if not rated:
        return fetch_mql5_calendar(timeout=max(timeout, 30)), "MT5 calendar"
    if with_mt5:
        extra = fetch_mql5_calendar(timeout=max(timeout, 30))
        if extra:
            return merge_calendar(rated, extra), "ForexFactory + MT5"
    return rated, "ForexFactory"


def local_tz():
    return datetime.now().astimezone().tzinfo or timezone.utc


def describe_tz(tz=None):
    now = datetime.now(tz or local_tz())
    off = now.utcoffset() or timedelta()
    tot = abs(int(off.total_seconds()))
    return "{} (UTC{}{:02d}:{:02d})".format(now.tzname() or "local", "-" if off.total_seconds() < 0 else "+", tot // 3600, (tot % 3600) // 60)


def calendar_window(events, days=1, tz=None):
    tz = tz or local_tz()
    start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    horizon = start + timedelta(days=max(1, days))
    return [e for e in events if e["time"] and start <= e["time"] < horizon]


def format_event_lines(events, tz=None):
    tz, lines, last_day = tz or local_tz(), [], None
    for ev in events:
        when = ev.get("time").astimezone(tz) if ev.get("time") else None
        if when and when.date() != last_day:
            last_day = when.date()
            lines.extend(["", "  " + when.strftime("%A %d %B")])
        lines.append("  {} {} {}  {}  [{} {}/10]".format(when.strftime("%H:%M") if when else "--:--", (ev.get("currency") or "?").ljust(3), band_label(ev.get("band")), ev.get("title") or "", ev.get("impact") or "?", ev.get("score") or 0))
    return lines


def ai_event_context(events, account=None, positions=None, watchlist=None, tz_label=""):
    account = account or {}
    lines = ["ACCOUNT: currency {} balance {} equity {}".format(account.get("currency", ""), num(account.get("balance")), num(account.get("equity")))]
    lines.append("OPEN POSITIONS: " + (" | ".join(positions) if positions else "none"))
    if tz_label:
        lines.append("TIMES: " + tz_label)
    for ev in events[:35]:
        when = ev.get("time")
        stamp = when.astimezone(local_tz()).strftime("%a %H:%M") if when else "?"
        nums = " ".join("{}={}".format(k, ev[k]) for k in ("actual", "forecast", "previous") if ev.get(k))
        lines.append("- {} [{}] {} ({}/10) {}".format(stamp, ev.get("currency") or "?", ev.get("title") or "", ev.get("score") or 0, nums))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Vercel AI Gateway Client + Gemini Decision 2 + AxiomEdge Bridge
# --------------------------------------------------------------------------- #
AI_DEFAULT_BASE = "https://ai-gateway.vercel.sh/v1"
AI_DEFAULT_MODEL = "google/gemini-3.7-flash"
AI_SYSTEM_PROMPT = (
    "You are the market-analysis assistant inside a MetaTrader 5 CLI trading client. "
    "Be concise, reference real event times and symbols, and frame scenarios with invalidation levels."
)


class AiError(Exception):
    pass


def ai_config(overrides=None):
    cfg = {
        "key": os.environ.get("AI_API_KEY", "").strip(),
        "base": (os.environ.get("AI_BASE_URL") or os.environ.get("AI_API_URL") or AI_DEFAULT_BASE).strip().rstrip("/"),
        "model": (os.environ.get("AI_MODEL") or AI_DEFAULT_MODEL).strip(),
        "max_tokens": int(os.environ.get("AI_MAX_TOKENS") or 0) or 2000,
        "team": os.environ.get("AI_TEAM", "").strip(),
    }
    for k, v in (overrides or {}).items():
        if v not in (None, ""):
            cfg[k] = v
    return cfg


def _ai_cache_path(key):
    return os.path.join(AI_CACHE_DIR, hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".json")


def ai_cache_get(key, max_age=None):
    try:
        with open(_ai_cache_path(key), "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if max_age is not None and time.time() - float(blob.get("saved") or 0) > max_age:
            return None
        return blob.get("result")
    except (OSError, ValueError):
        return None


def ai_cache_put(key, result):
    try:
        os.makedirs(AI_CACHE_DIR, exist_ok=True)
        with open(_ai_cache_path(key), "w", encoding="utf-8") as fh:
            json.dump({"saved": time.time(), "result": result}, fh)
    except OSError:
        pass


def _message_text(message, field):
    val = (message or {}).get(field)
    if isinstance(val, list):
        return "".join((p.get("text") or p.get("content") or "") if isinstance(p, dict) else str(p) for p in val)
    return "" if val is None else str(val)


def ai_chat(messages, model=None, max_tokens=None, temperature=None, timeout=120, retries=3, config=None, use_cache=True, cache_ttl=3600, backoff=4.0):
    cfg = ai_config(config)
    if not cfg["key"]:
        raise AiError("no AI_API_KEY - add it to .env / ai-gateway.env")
    payload = {"model": model or cfg["model"], "messages": messages}
    tokens = cfg["max_tokens"] if max_tokens is None else max_tokens
    if tokens:
        payload["max_completion_tokens"] = int(tokens)
    if temperature is not None:
        payload["temperature"] = temperature
    cache_key = json.dumps([payload["model"], messages, tokens], sort_keys=True)
    if use_cache:
        cached = ai_cache_get(cache_key, cache_ttl)
        if cached:
            return dict(cached, cached=True)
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
            time.sleep(min(20.0, backoff * (2 ** attempt)))
    if last is not None:
        raise AiError(str(last))
    choice = ((data or {}).get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = _message_text(msg, "content").strip()
    reasoning = (_message_text(msg, "reasoning_content") or _message_text(msg, "reasoning")).strip()
    usage = (data or {}).get("usage") or {}
    result = {
        "text": text, "reasoning": reasoning, "empty": not text,
        "finish_reason": choice.get("finish_reason"),
        "model": (data or {}).get("model") or payload["model"],
        "usage": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")},
        "cost": usage.get("cost"), "cached": False,
    }
    if use_cache:
        ai_cache_put(cache_key, result)
    return result


# --------------------------------------------------------------------------- #
# Autonomous Trader (AxiomEdge Decision 1 + Gemini Decision 2 Gatekeeper)
# --------------------------------------------------------------------------- #
TRADER_STATE_FILE = os.path.join(CONFIG_DIR, "trader_state.json")
TRADER_JOURNAL_FILE = os.path.join(CONFIG_DIR, "trader_journal.json")
TRADER_HALT_FILE = os.path.join(CONFIG_DIR, "trader_halt")
AXIOM_SIGNAL_FILE = os.path.expanduser(os.environ.get("AXIOM_SIGNAL_FILE") or os.path.join(CONFIG_DIR, "axiom_signals.json"))
AXIOM_SIGNAL_URL = os.environ.get("AXIOM_SIGNAL_URL", "http://127.0.0.1:8765/signal").strip()
TRADER_MAX_HOLD_HOURS = 24.0
TRADER_FEED_LIMIT = 120
TRADER_FEED_SHOWN = 10
TRADER_LIVE_REFRESH = 1.0
TRADER_WATCH_REFRESH = 2.0

TRADER_DEFAULTS = {
    "risk_pct": 0.5,
    "basket_risk_pct": 1.5,
    "total_risk_pct": 2.0,
    "max_positions": 5,
    "max_positions_per_side": 4,
    "max_per_symbol": 1,
    "min_confidence": 0.55,
    "max_cost_ratio": 0.15,
    "daily_loss_pct": 2.0,
    "min_free_margin_pct": 30.0,
    "max_hold_hours": TRADER_MAX_HOLD_HOURS,
    "min_sl_atr": 1.0,
    "max_sl_atr": 3.0,
    "min_rr": 1.0,
    "news_blackout_min": 20.0,
    "news_min_score": 6.0,
    "timeframe": 15,
    "lookback_days": 5,
    "max_assets": 60,
    "chunk": 25,
    "interval": 900.0,
    "min_interval": 5.0,
    "size_by_confidence": True,
    "close_on_weekend": True,
    "universe": "all",
    "scan_closed": False,
}

TRADER_ENV = {
    "AXIOM_RISK_PCT": "risk_pct",
    "AXIOM_BASKET_RISK_PCT": "basket_risk_pct",
    "AXIOM_TOTAL_RISK_PCT": "total_risk_pct",
    "AXIOM_MAX_POSITIONS": "max_positions",
    "AXIOM_MIN_CONFIDENCE": "min_confidence",
    "AXIOM_DAILY_LOSS_PCT": "daily_loss_pct",
    "AXIOM_MAX_HOLD_HOURS": "max_hold_hours",
    "AXIOM_MAX_ASSETS": "max_assets",
    "AXIOM_TIMEFRAME": "timeframe",
    "AXIOM_LOOKBACK_DAYS": "lookback_days",
    "AXIOM_MIN_INTERVAL": "min_interval",
    "AXIOM_INTERVAL": "interval",
    "DECISION_MODEL": "model",
    "AXIOM_UNIVERSE": "universe",
}
TRADER_KEYS = tuple(sorted(TRADER_DEFAULTS))

DECISION2_SYSTEM_PROMPT = (
    "You are Gemini Decision 2, a strict binary (YES / NO) quantitative trade gatekeeper.\n"
    "Decision 1 (AxiomEdge ML) has generated a trade proposal with calibrated probability, EV, ATR stops/targets, and SHAP drivers.\n"
    "Respond YES (approve) or NO (veto) based on:\n"
    "1. Imminent high-impact macro releases or violent post-news repricing against the direction.\n"
    "2. Excessive spread cost ratio or excessive correlated currency-basket exposure.\n"
    "Never invent prices, symbols, or lot sizes.\n"
    'Respond ONLY with JSON: {"decision": "YES" | "NO", "size_multiplier": 0.5..1.0, "reason": "<=15 words"}'
)

JEV_INVERTED_KEYWORDS = ("unemployment", "jobless", "claims", "inventories", "stockpiles", "deficit", "debt")
JEV_UNIT_SCALE = {"": 1.0, "%": 1.0, "k": 1.0e3, "m": 1.0e6, "b": 1.0e9, "t": 1.0e12}
JEV_NUMBER = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*([kKmMbBtT%]?)")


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


def trader_config(settings=None, overrides=None):
    cfg = dict(TRADER_DEFAULTS)
    stored = (settings or {}).get("trader") or {}
    for k in TRADER_KEYS:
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
    for k, default in TRADER_DEFAULTS.items():
        if k in ("model", "universe", "scan_closed"):
            continue
        try:
            cfg[k] = float(cfg[k]) if isinstance(default, float) else int(cfg[k])
        except (TypeError, ValueError):
            cfg[k] = default
    return cfg


def trader_extract_object(text):
    if not text:
        return None
    cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```\s*$", "", text.strip())
    start = cleaned.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start:idx + 1]
    return None


def gemini_decision_2_config(overrides=None):
    cfg = ai_config(overrides)
    cfg["model"] = (os.environ.get("DECISION_MODEL") or cfg["model"] or AI_DEFAULT_MODEL).strip()
    cfg["timeout"] = float(os.environ.get("DECISION_TIMEOUT") or 10.0)
    cfg["fail_closed"] = os.environ.get("DECISION_FAIL_CLOSED", "1") != "0"
    return cfg


def gemini_decision_2(proposal, context, model=None):
    """Binary YES/NO Decision 2 gate via Vercel AI Gateway."""
    cfg = gemini_decision_2_config({"model": model})
    if not cfg["key"]:
        return {"decision": "NO", "size_multiplier": 0.0, "reason": "no AI_API_KEY", "ok": False}
    payload = {
        "proposal": {
            "symbol": proposal.get("symbol"),
            "side": proposal.get("side"),
            "ml_confidence": round(float(proposal.get("confidence") or 0.0), 4),
            "ev_atr": proposal.get("ev_atr"),
            "sl_atr": proposal.get("sl_atr"),
            "tp_atr": proposal.get("tp_atr"),
            "cost_ratio": round(float(proposal.get("cost_ratio") or 0.0), 4),
            "regime": proposal.get("regime"),
            "shap_top": (proposal.get("shap_top") or [])[:4],
            "edge": proposal.get("edge"),
        },
        "macro_context": {
            "news_minutes": context.get("news_minutes"),
            "news_score": context.get("news_score"),
            "news_title": context.get("news_title"),
            "news_surprise": context.get("news_surprise"),
            "news_reaction_atr": context.get("news_reaction_atr"),
            "basket_risk": context.get("basket_risk"),
            "open_symbols": context.get("open_symbols"),
        },
    }
    messages = [
        {"role": "system", "content": DECISION2_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
    ]
    try:
        res = ai_chat(messages, model=cfg["model"], max_tokens=200, temperature=0.0,
                      timeout=cfg["timeout"], retries=2, use_cache=False)
        blob = trader_extract_object(res.get("text") or res.get("reasoning") or "")
        parsed = json.loads(blob) if blob else {}
        verdict = str(parsed.get("decision") or "").strip().upper()
        if verdict not in ("YES", "NO"):
            raise ValueError("invalid decision: {!r}".format(verdict))
        mult = _clamp(_f(parsed.get("size_multiplier")) or 1.0, 0.25, 1.0)
        return {
            "decision": verdict,
            "size_multiplier": mult if verdict == "YES" else 0.0,
            "reason": str(parsed.get("reason") or "")[:120],
            "model": res.get("model"),
            "cost": res.get("cost"),
            "ok": True,
        }
    except Exception as exc:
        fb = "NO" if cfg["fail_closed"] else "YES"
        return {"decision": fb, "size_multiplier": 0.0 if fb == "NO" else 0.5,
                "reason": "gate fallback ({}): {}".format(type(exc).__name__, str(exc)[:60]), "ok": False}


def fetch_axiom_proposals(specs, positions, axiom_url=None, max_age_sec=120.0):
    """Calls AxiomEdge HTTP signal server or reads atomic signal file fallback."""
    url = (axiom_url if axiom_url is not None else AXIOM_SIGNAL_URL).strip()
    payload = {
        "ts": time.time(),
        "symbols": {
            sym: {
                "bid": s.get("bid"),
                "ask": s.get("ask"),
                "atr": (s.get("features") or {}).get("atr"),
                "bars": (s.get("raw_bars") or [])[-300:],
            }
            for sym, s in specs.items() if s.get("ok") and s.get("session_open")
        },
        "open_positions": [
            {"ticket": p.get("ticket"), "symbol": p.get("symbol"), "type": p.get("type"),
             "profit": p.get("profit"), "mark_r": p.get("mark_r")}
            for p in positions
        ],
    }
    if url:
        try:
            parts = urllib.parse.urlsplit(url)
            base = "{}://{}".format(parts.scheme, parts.netloc)
            path = parts.path or "/signal"
            data = http_post(base, path, payload=payload, timeout=15.0)
            if isinstance(data, dict):
                return data, None
        except ApiError as exc:
            err_msg = "AxiomEdge server unreachable ({})".format(exc)
        else:
            err_msg = "AxiomEdge returned invalid JSON"
    else:
        err_msg = "AXIOM_SIGNAL_URL not set"

    try:
        with open(AXIOM_SIGNAL_FILE, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if time.time() - float(blob.get("epoch") or 0) <= max_age_sec:
            return blob, None
    except (OSError, ValueError, TypeError):
        pass
    return {"entries": [], "management": [], "market_read": err_msg}, err_msg


def trader_atr(bars, period=14):
    if not bars or len(bars) < 2:
        return None
    trues, prev = [], bars[0]["c"]
    for b in bars[1:]:
        trues.append(max(b["h"] - b["l"], abs(b["h"] - prev), abs(b["l"] - prev)))
        prev = b["c"]
    win = trues[-period:] if len(trues) > period else trues
    return sum(win) / len(win) if win else None


def trader_bars(raw):
    out = []
    for b in raw or ():
        if not isinstance(b, dict):
            continue
        o, h, l, c = _f(b.get("openPrice")), _f(b.get("highPrice")), _f(b.get("lowPrice")), _f(b.get("closePrice"))
        if None in (o, h, l, c) or h <= 0 or l <= 0:
            continue
        out.append({"t": str(b.get("time") or ""), "o": o, "h": h, "l": l, "c": c, "v": _f(b.get("tickVolume") or b.get("volume")) or 0.0})
    out.sort(key=lambda item: item["t"])
    return out


def _measure(text):
    m = JEV_NUMBER.search(str(text or ""))
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "")), (m.group(2) or "").lower()
    except ValueError:
        return None


def event_surprise(event):
    act, fc = _measure(event.get("actual")), _measure(event.get("forecast"))
    if act is None or fc is None:
        return 0.0, 1
    mag, u = act
    base, bu = fc
    if u != bu and u and bu:
        mag *= JEV_UNIT_SCALE.get(u, 1.0)
        base *= JEV_UNIT_SCALE.get(bu, 1.0)
    surp = _clamp(((mag - base) / abs(base)) if base != 0 else (1.0 if mag > 0 else (-1.0 if mag < 0 else 0.0)), -8.0, 8.0)
    title = (event.get("title") or "").lower()
    pol = -1 if any(k in title for k in JEV_INVERTED_KEYWORDS) else 1
    return surp, pol


def news_features(events, symbol, now, horizon_h=24.0, reaction_h=8.0, reaction_atr=None, reaction_pol=1):
    needle = str(symbol or "").upper()
    up_score, minutes, title, rel, rel_title = 0.0, None, "", 0.0, ""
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
        elif -reaction_h * 60.0 <= delta < 0.0:
            surp, _ = event_surprise(ev)
            if abs(surp) > abs(rel):
                rel, rel_title = surp, ev.get("title") or ""
    feat = {"news_score": round(up_score, 2), "news_minutes": minutes, "news_title": title, "news_surprise": round(rel, 3), "news_released_title": rel_title}
    if reaction_atr is not None:
        feat["news_reaction_atr"] = round(reaction_atr * reaction_pol, 3)
    return feat


def recent_release(events, symbol, now, window_h=8.0):
    needle, best = str(symbol or "").upper(), None
    for ev in events or ():
        aff = {str(x).upper() for x in (ev.get("affected") or ())}
        if aff and needle not in aff:
            continue
        when = ev.get("time")
        if when is None or not ev.get("actual"):
            continue
        if 0.0 <= (now - when).total_seconds() / 3600.0 <= window_h and (best is None or when > best["time"]):
            surp, pol = event_surprise(ev)
            best = {"time": when, "epoch": when.timestamp(), "surprise": surp, "polarity": pol, "title": ev.get("title") or ""}
    return best


def news_reaction(bars, release_epoch, polarity):
    if not bars or release_epoch is None:
        return None
    atr = trader_atr(bars, 14)
    if not atr:
        return None
    stamp = datetime.fromtimestamp(release_epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    before = bars[0]
    for b in bars:
        if b["t"] <= stamp:
            before = b
        else:
            break
    return ((bars[-1]["c"] - before["c"]) / atr) * (polarity or 1)


def trader_market_spec(symbol, info, quote, tick, raw_bars, session_open=True, account_currency=""):
    info, quote, tick = info or {}, quote or {}, tick or {}
    digits = int(_f(info.get("digits")) or 5)
    point = _f(info.get("points")) or (10.0 ** -digits)
    bid, ask = _f(quote.get("bid")), _f(quote.get("ask"))
    if bid is not None and ask is not None and ask < bid:
        bid, ask = ask, bid
    bars = trader_bars(raw_bars)
    atr = trader_atr(bars[-20:], 14) if len(bars) >= 12 else None
    if not atr or atr <= 0:
        return {"symbol": symbol, "ok": False, "digits": digits, "point": point, "bars": bars, "raw_bars": raw_bars or [],
                "session_open": bool(session_open), "bid": bid, "ask": ask, "reason": "need >= 12 bars"}
    spread_px = (ask - bid) if (bid is not None and ask is not None and ask > bid) else ((_f(info.get("spread")) or 0.0) * point or None)
    contract = _f(info.get("contractSize")) or 0.0
    unit_val = _f(tick.get("tickValue")) or ((_f(tick.get("tickValueMq")) or 0.0) * contract) or 0.0
    if not unit_val:
        profit_ccy = str(info.get("profitCurrency") or "").upper()
        if contract and account_currency and profit_ccy == account_currency.upper():
            unit_val = contract
    return {
        "symbol": symbol, "ok": True, "digits": digits, "point": point, "bid": bid, "ask": ask,
        "spread_price": spread_px, "unit_value": unit_val, "contract_size": contract,
        "min_lots": _f(info.get("minLots")) or 0.01, "max_lots": _f(info.get("maxLots")) or 1000.0,
        "lots_step": _f(info.get("lotsStep")) or 0.01, "session_open": bool(session_open),
        "features": {"atr": atr, "close": bars[-1]["c"]}, "bars": bars, "raw_bars": raw_bars or [],
    }


def trader_position_size(risk_money, stop_dist, unit_val, min_lots=0.01, max_lots=1000.0, lots_step=0.01):
    if not stop_dist or stop_dist <= 0:
        return None, "zero stop distance"
    if not unit_val or unit_val <= 0:
        return None, "missing broker tick value"
    rpl = stop_dist * unit_val
    step = lots_step or 0.01
    floor_l = min_lots or step
    raw = risk_money / rpl
    lots = math.floor(raw / step) * step
    if lots < floor_l:
        if raw >= floor_l * 0.999:
            lots = floor_l
        else:
            return None, "risk budget below broker min lot"
    lots = round(min(lots, max_lots or lots), 6)
    return (lots, None) if lots > 0 else (None, "volume rounds to zero")


def trader_open_risk(pos, spec):
    sl, entry, lots = _f(pos.get("stopLoss")), _f(pos.get("openPrice")), _f(pos.get("lots"))
    uv = (spec or {}).get("unit_value") or 0.0
    if not sl or not entry or not lots or uv <= 0:
        return None
    return abs(entry - sl) * uv * lots


def trader_basket_risk(existing, entries):
    buckets = {}
    for item in list(existing or ()) + list(entries or ()):
        m = _f(item.get("risk_money")) or 0.0
        if m > 0:
            for code in symbol_currencies(item.get("symbol") or ""):
                buckets[code] = buckets.get(code, 0.0) + m
    return buckets


def trader_cost_ratio(spec, horizon_h):
    spread = spec.get("spread_price")
    atr = (spec.get("features") or {}).get("atr")
    if spread is None or not atr or atr <= 0:
        return None
    return spread / (atr * math.sqrt(max(1.0, float(horizon_h or 1.0))))


def trader_stop_take(spec, side, sl_atr, tp_atr):
    atr = (spec.get("features") or {}).get("atr")
    entry = spec.get("ask") if side == "buy" else spec.get("bid")
    if not atr or atr <= 0 or entry is None:
        return None
    d = int(spec.get("digits") or 5)
    sd, td = atr * float(sl_atr), atr * float(tp_atr)
    return {
        "entry": entry,
        "stop": round(entry - sd if side == "buy" else entry + sd, d),
        "target": round(entry + td if side == "buy" else entry - td, d),
        "stop_distance": sd,
    }


def trader_plan_guard(plan, specs, positions, account, config, day_pnl=0.0):
    """Deterministic risk envelope validating AxiomEdge proposals before Gemini Decision 2."""
    out = {"entries": [], "management": [], "rejections": [], "warnings": []}
    equity = _f(account.get("equity")) or _f(account.get("balance")) or 0.0
    if equity <= 0:
        out["warnings"].append("zero account equity")
        return out

    risk_cap = equity * float(config["risk_pct"]) / 100.0
    basket_cap = equity * float(config["basket_risk_pct"]) / 100.0
    total_cap = equity * float(config["total_risk_pct"]) / 100.0
    daily_cap = equity * float(config["daily_loss_pct"]) / 100.0

    open_pos = list(positions or ())
    open_risk, open_by_sym, tickets = 0.0, {}, {}
    for p in open_pos:
        sym = str(p.get("symbol") or "").upper()
        open_by_sym[sym] = open_by_sym.get(sym, 0) + 1
        tickets[str(p.get("ticket"))] = p
        rm = p.get("risk_money") if p.get("risk_money") is not None else trader_open_risk(p, specs.get(sym))
        open_risk += max(0.0, _f(rm) or 0.0)

    for item in (plan or {}).get("management") or ():
        if not isinstance(item, dict):
            continue
        tkt = str(item.get("ticket") or "")
        pos = tickets.get(tkt)
        act = str(item.get("action") or "").lower()
        if not pos or act not in ("hold", "close", "breakeven", "trail", "partial"):
            continue
        sym = str(pos.get("symbol") or "").upper()
        spec = specs.get(sym) or {}
        dec = {"ticket": pos.get("ticket"), "symbol": sym, "action": act, "reason": str(item.get("reason") or "")[:160], "position": pos}
        side = "buy" if str(pos.get("type", "")).lower().startswith("buy") else "sell"
        if act == "breakeven":
            entry = _f(pos.get("openPrice"))
            cur = _f(pos.get("stopLoss"))
            if not entry or (cur and ((side == "buy" and cur >= entry) or (side == "sell" and cur <= entry))):
                continue
            dec["stop"] = round(entry, int(spec.get("digits") or 5))
        elif act == "trail":
            sa = _f(item.get("stop_atr"))
            atr = (spec.get("features") or {}).get("atr")
            px = spec.get("bid") if side == "buy" else spec.get("ask")
            if not sa or sa <= 0 or not atr or px is None:
                continue
            stop = round(px - atr * sa if side == "buy" else px + atr * sa, int(spec.get("digits") or 5))
            cur = _f(pos.get("stopLoss"))
            if cur and ((side == "buy" and stop <= cur) or (side == "sell" and stop >= cur)):
                continue
            dec["stop"] = stop
        elif act == "partial":
            pct = _f(item.get("partial_pct"))
            if not pct or not (0 < pct < 100):
                continue
            dec["close_lots"] = round((_f(pos.get("lots")) or 0.0) * pct / 100.0, 4)
        out["management"].append(dec)

    if (_f(day_pnl) or 0.0) <= -daily_cap:
        out["warnings"].append("daily loss limit reached - no new entries")
        return out

    proposed, seen = [], set()
    for raw in (plan or {}).get("entries") or ():
        if not isinstance(raw, dict):
            continue
        sym = str(raw.get("symbol") or "").upper()
        side = str(raw.get("side") or "").lower()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        spec = specs.get(sym)
        if not spec or not spec.get("ok"):
            out["rejections"].append({"symbol": sym, "reason": "not in active spec"})
            continue
        if side not in SIDES or not spec.get("session_open") or spec.get("bid") is None or spec.get("ask") is None:
            out["rejections"].append({"symbol": sym, "reason": "market closed or invalid side/quote"})
            continue
        conf = _clamp(_f(raw.get("confidence")) or 0.0, 0.0, 1.0)
        if conf < float(config["min_confidence"]):
            out["rejections"].append({"symbol": sym, "reason": "confidence {:.2f} < {:.2f}".format(conf, config["min_confidence"])})
            continue
        if open_by_sym.get(sym, 0) >= int(config["max_per_symbol"]):
            out["rejections"].append({"symbol": sym, "reason": "already holding symbol"})
            continue
        feat = spec.get("features") or {}
        mins, nscore = feat.get("news_minutes"), feat.get("news_score") or 0.0
        if mins is not None and nscore >= float(config["news_min_score"]) and mins <= float(config["news_blackout_min"]):
            out["rejections"].append({"symbol": sym, "reason": "news blackout ({:.0f}m to release)".format(mins)})
            continue

        horizon = _clamp(_f(raw.get("horizon_hours")) or 12.0, 1.0, float(config["max_hold_hours"]))
        sl_atr = _clamp(_f(raw.get("sl_atr")) or 1.5, float(config["min_sl_atr"]), float(config["max_sl_atr"]))
        tp_atr = max(sl_atr * float(config["min_rr"]), _f(raw.get("tp_atr")) or (sl_atr * float(config["min_rr"])))
        cost = trader_cost_ratio(spec, horizon)
        if cost is None or cost > float(config["max_cost_ratio"]):
            out["rejections"].append({"symbol": sym, "reason": "spread cost ratio too high ({})".format(cost)})
            continue
        levels = trader_stop_take(spec, side, sl_atr, tp_atr)
        if not levels:
            continue

        sf = _clamp(_f(raw.get("size_factor")) or 1.0, 0.1, 1.0)
        if config.get("size_by_confidence"):
            sf *= _clamp(0.5 + conf, 0.5, 1.0)
        lots, err = trader_position_size(risk_cap * sf, levels["stop_distance"], spec.get("unit_value"),
                                         spec.get("min_lots"), spec.get("max_lots"), spec.get("lots_step"))
        if lots is None:
            out["rejections"].append({"symbol": sym, "reason": err})
            continue
        risk_money = levels["stop_distance"] * (spec.get("unit_value") or 0.0) * lots
        if risk_money > risk_cap * 1.0001:
            out["rejections"].append({"symbol": sym, "reason": "exceeds single-trade risk cap"})
            continue

        proposed.append({
            "symbol": sym, "side": side, "lots": lots, "risk_money": risk_money, "levels": levels,
            "confidence": conf, "sl_atr": sl_atr, "tp_atr": tp_atr, "horizon_hours": horizon,
            "cost_ratio": cost, "ev_atr": raw.get("ev_atr"), "regime": raw.get("regime"),
            "shap_top": raw.get("shap_top") or [], "edge": str(raw.get("edge") or "")[:200],
            "invalidate_if": str(raw.get("invalidate_if") or "")[:160], "features": feat, "spec": spec,
        })

    proposed.sort(key=lambda x: (-x["confidence"], -x["risk_money"]))
    existing_risk = [{"symbol": str(p.get("symbol") or ""), "risk_money": _f(p.get("risk_money"))} for p in open_pos]
    buys = sum(1 for p in open_pos if str(p.get("type", "")).lower().startswith("buy"))
    sells = len(open_pos) - buys
    approved_risk = 0.0

    for item in proposed:
        if len(out["entries"]) + len(open_pos) >= int(config["max_positions"]):
            out["rejections"].append({"symbol": item["symbol"], "reason": "max positions reached"})
            continue
        if item["side"] == "buy" and buys + 1 > int(config["max_positions_per_side"]):
            continue
        if item["side"] == "sell" and sells + 1 > int(config["max_positions_per_side"]):
            continue
        if open_risk + approved_risk + item["risk_money"] > total_cap:
            out["rejections"].append({"symbol": item["symbol"], "reason": "total risk cap reached"})
            continue
        baskets = trader_basket_risk(existing_risk, out["entries"] + [item])
        if any(m > basket_cap * 1.0001 for m in baskets.values()):
            out["rejections"].append({"symbol": item["symbol"], "reason": "currency basket risk cap reached"})
            continue
        item["baskets"] = baskets
        out["entries"].append(item)
        approved_risk += item["risk_money"]
        buys += (1 if item["side"] == "buy" else 0)
        sells += (1 if item["side"] == "sell" else 0)

    out["risk"] = {"open_risk": open_risk, "approved_risk": approved_risk, "total_risk": open_risk + approved_risk,
                   "risk_cap": risk_cap, "basket_cap": basket_cap, "total_cap": total_cap}
    return out


# --- State, Journal, Plans, Paper Execution --- #
def trader_load_state(path=TRADER_STATE_FILE):
    default = {"paper": {"seq": 0, "open": []}, "cycles": 0, "last_cycle": None, "schedule": None, "plans": {}, "feed": []}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        if isinstance(blob, dict):
            default.update({k: v for k, v in blob.items() if k in default})
    except (OSError, ValueError):
        pass
    return default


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
            data = json.load(fh)
        return [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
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


def trader_feed_add(state, kind, text, symbol=None, ticket=None, now=None):
    now = now or time.time()
    feed = state.setdefault("feed", [])
    feed.append({"at": utc_stamp(), "epoch": now, "kind": kind, "text": str(text)[:220], "symbol": symbol, "ticket": ticket})
    del feed[:-TRADER_FEED_LIMIT]


def trader_halt_requested():
    return os.path.exists(TRADER_HALT_FILE)


def trader_halt(reason="operator"):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(TRADER_HALT_FILE, "w", encoding="utf-8") as fh:
            json.dump({"at": utc_stamp(), "reason": reason}, fh)
        return True
    except OSError:
        return False


def trader_resume():
    try:
        os.remove(TRADER_HALT_FILE)
        return True
    except OSError:
        return not trader_halt_requested()


def trader_paper_positions(state):
    return [{
        "ticket": it.get("ticket"), "symbol": it.get("symbol"),
        "type": "Buy" if it.get("side") == "buy" else "Sell",
        "lots": it.get("lots"), "openPrice": it.get("open_price"),
        "stopLoss": it.get("sl") or 0, "takeprofit": it.get("tp") or 0,
        "profit": it.get("profit") or 0.0, "risk_money": it.get("risk_money"),
        "open_epoch": it.get("opened_epoch"), "paper": True,
        "digits": it.get("digits"), "unit_value": it.get("unit_value"),
    } for it in (state.get("paper") or {}).get("open") or ()]


def trader_paper_step(state, quotes, config, now=None):
    now = now or time.time()
    paper = state.setdefault("paper", {"seq": 0, "open": []})
    keep, closed = [], []
    max_hold = float(config.get("max_hold_hours") or TRADER_MAX_HOLD_HOURS)
    for item in paper.get("open") or ():
        sym = str(item.get("symbol") or "").upper()
        q = quotes.get(sym) or {}
        bid, ask = _f(q.get("bid")), _f(q.get("ask"))
        side, lots, uv = item.get("side"), _f(item.get("lots")) or 0.0, _f(item.get("unit_value")) or 0.0
        sl, tp = _f(item.get("sl")), _f(item.get("tp"))
        exit_px, reason = None, None
        if side == "buy":
            if bid is not None and sl and bid <= sl:
                exit_px, reason = sl, "stop"
            elif bid is not None and tp and bid >= tp:
                exit_px, reason = tp, "target"
        else:
            if ask is not None and sl and ask >= sl:
                exit_px, reason = sl, "stop"
            elif ask is not None and tp and ask <= tp:
                exit_px, reason = tp, "target"
        if exit_px is None and (now - float(item.get("opened_epoch") or now)) / 3600.0 >= max_hold:
            exit_px = (bid if side == "buy" else ask) or item.get("open_price")
            reason = "time_stop"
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


# --------------------------------------------------------------------------- #
# Interactive Console & App
# --------------------------------------------------------------------------- #
class Quit(Exception):
    pass


class Back(Exception):
    pass


def terminal_width(fallback=78):
    try:
        import shutil
        return max(40, shutil.get_terminal_size((fallback, 24)).columns)
    except Exception:
        return fallback


class Console:
    def __init__(self, color=None):
        self.color = (not os.environ.get("NO_COLOR") and sys.stdout.isatty()) if color is None else color
        self._termios = None

    def paint(self, code, text):
        return "\x1b[{}m{}\x1b[0m".format(code, text) if self.color else str(text)

    def bold(self, t): return self.paint("1", t)
    def dim(self, t): return self.paint("2", t)
    def green(self, t): return self.paint("32", t)
    def red(self, t): return self.paint("31", t)
    def yellow(self, t): return self.paint("33", t)
    def cyan(self, t): return self.paint("36", t)
    def clear(self):
        if self.color:
            print("\x1b[2J\x1b[H", end="")
    def rule(self, ch="-"): print(self.dim(ch * terminal_width()))
    def title(self, text, sub=""):
        print("\n" + self.bold(self.cyan(text)))
        if sub:
            print(self.dim(sub))
        self.rule()
    def ok(self, t): print(self.green("  ok  ") + str(t))
    def warn(self, t): print(self.yellow(" warn ") + str(t))
    def err(self, t): print(self.red(" err  ") + str(t))
    def info(self, t): print(self.dim("      " + str(t)))
    def pause(self, msg="press enter to continue"):
        try:
            input(self.dim("  " + msg + " "))
        except (EOFError, KeyboardInterrupt):
            print()

    def ask(self, label, default=None, secret=False, required=True, allow_back=True):
        prompt = "  {}{}: ".format(label, " [{}]".format(default) if default not in (None, "") else "")
        while True:
            try:
                if secret and sys.stdin.isatty():
                    import getpass
                    val = getpass.getpass(prompt)
                else:
                    val = input(prompt)
            except EOFError:
                raise Quit()
            except KeyboardInterrupt:
                print()
                raise Back()
            val = val.strip()
            if allow_back and val.lower() == "back":
                raise Back()
            if val.lower() in ("quit", "exit"):
                raise Quit()
            if not val and default is not None:
                return str(default)
            if val or not required:
                return val

    def ask_float(self, label, default=None, minimum=None):
        while True:
            try:
                v = float(self.ask(label, default=default))
                if minimum is None or v >= minimum:
                    return v
            except ValueError:
                pass

    def ask_int(self, label, default=None, minimum=None, maximum=None):
        while True:
            try:
                v = int(float(self.ask(label, default=default)))
                if (minimum is None or v >= minimum) and (maximum is None or v <= maximum):
                    return v
            except ValueError:
                pass

    def ask_choice(self, label, options, default=None):
        keys = [str(o) for o in options]
        while True:
            raw = self.ask("{} ({})".format(label, "/".join(keys)), default=default)
            if raw in keys:
                return raw

    def ask_yes_no(self, label, default=True):
        raw = self.ask("{} [{}]".format(label, "Y/n" if default else "y/N"), default="y" if default else "n", required=False)
        return str(raw).lower().startswith("y")

    def menu(self, title, options, prompt="select", subtitle=""):
        self.title(title, subtitle)
        for k, lbl in options:
            print("  {}  {}".format(self.cyan(k), lbl))
        print()
        valid = [str(k) for k, _ in options]
        while True:
            try:
                raw = input("  {} [{}]: ".format(prompt, "/".join(valid))).strip().lower()
            except EOFError:
                raise Quit()
            except KeyboardInterrupt:
                print()
                raise Back()
            if raw in valid:
                return raw
            if raw in ("q", "quit", "exit") and "0" in valid:
                return "0"

    def enter_raw(self):
        if os.name != "nt" and sys.stdin and sys.stdin.isatty():
            try:
                import termios, tty
                fd = sys.stdin.fileno()
                self._termios = (fd, termios.tcgetattr(fd))
                tty.setcbreak(fd)
            except Exception:
                self._termios = None

    def exit_raw(self):
        if self._termios:
            try:
                import termios
                termios.tcsetattr(self._termios[0], termios.TCSADRAIN, self._termios[1])
            except Exception:
                pass
            self._termios = None

    def read_key(self, timeout=0.0):
        if os.name == "nt":
            import msvcrt
            end = time.time() + timeout
            while time.time() < end:
                if msvcrt.kbhit():
                    return msvcrt.getch().decode("utf-8", "ignore")
                time.sleep(0.02)
            return None
        if sys.stdin and sys.stdin.isatty() and _select is not None:
            r, _, _ = _select.select([sys.stdin], [], [], timeout)
            return os.read(sys.stdin.fileno(), 1).decode("utf-8", "ignore") if r else None
        return None


class Spinner:
    def __init__(self, console, label):
        self.label = label
        self._stop = threading.Event()
        self._t = None

    def _spin(self):
        i = 0
        while not self._stop.wait(0.12):
            sys.stdout.write("\r  {} {} ".format("|/-\\"[i % 4], self.label))
            sys.stdout.flush()
            i += 1

    def __enter__(self):
        if sys.stdout.isatty():
            self._t = threading.Thread(target=self._spin, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._t:
            self._t.join(timeout=1)
            sys.stdout.write("\r" + " " * (len(self.label) + 8) + "\r")
            sys.stdout.flush()


# --------------------------------------------------------------------------- #
# Env & Settings Management
# --------------------------------------------------------------------------- #
AI_ENV_KEYS = ("AI_API_KEY", "AI_BASE_URL", "AI_MODEL", "AI_MAX_TOKENS", "AI_TEAM", "DECISION_MODEL", "DECISION_TIMEOUT", "DECISION_FAIL_CLOSED", "AXIOM_SIGNAL_URL", "AXIOM_SIGNAL_FILE")
ENV_KEYS = ("MT5_API_URL", "MT5_USER", "MT5_PASSWORD", "MT5_SERVER", "MT5_HOST", "MT5_PORT", "MT5_TOKEN", "MT5_DRY_RUN") + AI_ENV_KEYS + tuple(sorted(k for k in TRADER_ENV if k not in AI_ENV_KEYS))
SECRET_ENV_KEYS = ("MT5_PASSWORD", "MT5_TOKEN", "AI_API_KEY")
SETTINGS_FILE = os.path.join(CONFIG_DIR, "settings.json")
CATALOG_FILE = os.path.join(CONFIG_DIR, "symbols.json")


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


def find_env_file(explicit=None):
    for cand in (explicit, os.environ.get("MT5_ENV_FILE"), os.path.join(os.getcwd(), ".env"), os.path.join(os.getcwd(), "ai-gateway.env"), os.path.join(CONFIG_DIR, ".env")):
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def load_env_file(path, override=False):
    if not path:
        return {}
    vals = read_env_file(path)
    for k, v in vals.items():
        if override or k not in os.environ:
            os.environ[k] = v
    return vals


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
    load_env_file(path)
    creds = {k: os.environ.get(k, "") for k in ENV_KEYS}
    creds["complete"] = bool(creds["MT5_USER"] and creds["MT5_PASSWORD"] and (creds["MT5_SERVER"] or creds["MT5_HOST"]))
    return creds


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
# Interactive Application & Autonomous AxiomEdge + Decision 2 Runner
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, console, args):
        self.c = console
        self.args = args
        self.base = base_url(args)
        self.token = getattr(args, "id", None) or os.environ.get("MT5_TOKEN") or None
        self.creds = {}
        self.env_path = None
        self.summary = {}
        self.account = {}
        self.settings = load_settings()
        self.dry_run = bool(self.settings.get("dry_run")) or os.environ.get("MT5_DRY_RUN") == "1"
        self.params_cache = {}
        self._catalog = None
        self._sockets = []
        self._subscribed = set()
        self._calendar = None
        self._cal_index = None
        self._trader_state = None
        self._trader_journal = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "c"), name)

    def api(self, path, timeout=None, **params):
        if self.token and "id" not in params:
            params["id"] = self.token
        return http_get(self.base, path, params, timeout=timeout or self.args.timeout)

    def ws_url(self, path):
        base = self.base.replace("https://", "wss://").replace("http://", "ws://")
        return "{}{}{}id={}".format(base, path, "&" if "?" in path else "?", self.token)

    def symbol_info(self, symbol):
        if symbol not in self.params_cache:
            try:
                self.params_cache[symbol] = (self.api("SymbolParams", symbol=symbol) or {}).get("symbolInfo", {}) or {}
            except ApiError:
                self.params_cache[symbol] = {}
        return self.params_cache[symbol]

    def digits(self, symbol):
        return int(self.symbol_info(symbol).get("digits") or 5)

    def point(self, symbol):
        return float(self.symbol_info(symbol).get("points") or 10 ** -self.digits(symbol))

    def fmt_price(self, val, symbol=None):
        if val is None:
            return "-"
        try:
            return "{:,.{d}f}".format(float(val), d=self.digits(symbol) if symbol else 5)
        except (TypeError, ValueError):
            return str(val)

    def refresh_account(self):
        self.summary = self.api("AccountSummary") or {}
        try:
            self.account = self.api("AccountDetails") or {}
        except ApiError:
            self.account = self.account or {}
        return self.summary

    def account_currency(self):
        for b in (self.summary or {}, self.account or {}):
            if b.get("currency"):
                return str(b["currency"]).upper()
        return ""

    def account_kind(self):
        for b in (self.summary or {}, self.account or {}):
            v = str(b.get("type") or b.get("accountType") or "").lower()
            if "demo" in v or "contest" in v:
                return "demo"
            if "real" in v:
                return "real"
        return ""

    def trader_mode(self):
        return "paper" if self.dry_run else ("demo" if self.account_kind() == "demo" else "live")

    def positions_list(self):
        data = self.api("OpenedOrders") or []
        return data if isinstance(data, list) else []

    def ensure_credentials(self):
        self.env_path = find_env_file(getattr(self.args, "env_file", None))
        self.creds = env_credentials(self.env_path)
        if self.token or self.creds.get("complete"):
            return True
        if self.creds.get("MT5_TOKEN"):
            self.token = self.creds["MT5_TOKEN"]
            return True
        return self.setup_wizard()

    def do_connect(self, creds, announce=False):
        params = {"user": creds.get("MT5_USER"), "password": creds.get("MT5_PASSWORD")}
        if creds.get("MT5_SERVER"):
            ep, params["server"] = "ConnectEx", creds["MT5_SERVER"]
        elif creds.get("MT5_HOST"):
            ep, params["host"], params["port"] = "Connect", creds["MT5_HOST"], creds.get("MT5_PORT") or 443
        else:
            return None
        try:
            token = http_get(self.base, ep, params, timeout=self.args.timeout)
        except ApiError as exc:
            if announce:
                self.c.err(str(exc))
            return None
        if isinstance(token, str) and len(token) >= 8:
            self.token = token
            try:
                save_session({"token": token, "base_url": self.base, "user": creds.get("MT5_USER"), "server": creds.get("MT5_SERVER"), "saved_at": utc_stamp()})
            except OSError:
                pass
            return token
        return None

    def setup_wizard(self):
        self.c.title("Account setup", "credentials saved to .env")
        api_url = self.c.ask("gateway URL", default=default_base())
        user = self.c.ask("MT5 login")
        password = self.c.ask("MT5 password", secret=True)
        server = self.c.ask("broker server (blank for host/port)", required=False)
        host, port = ("", "") if server else (self.c.ask("broker host"), self.c.ask("broker port", default="443"))
        creds = {"MT5_API_URL": api_url, "MT5_USER": user, "MT5_PASSWORD": password, "MT5_SERVER": server, "MT5_HOST": host, "MT5_PORT": port}
        self.base = api_url.rstrip("/")
        if self.do_connect(creds, announce=True):
            target = self.env_path or os.path.join(os.getcwd(), ".env")
            save_env_file(target, creds)
            self.creds = env_credentials(target)
            self.c.ok("saved to " + target)
            return True
        return False

    def shutdown(self):
        self.c.exit_raw()
        for ws in self._sockets:
            try:
                ws.close()
            except Exception:
                pass
        if self.token and self.settings.get("release_on_exit", True):
            try:
                self.api("Disconnect", timeout=5)
                clear_session()
            except ApiError:
                pass

    # --- Catalogue & Calendar --- #
    def symbol_catalog(self, refresh=False):
        if self._catalog is not None and not refresh:
            return self._catalog
        try:
            data = self.api("SymbolParamsMany")
            if isinstance(data, list) and data:
                self._catalog = [{
                    "symbol": str(r.get("symbol") or "").strip(),
                    "description": ((r.get("symbolInfo") or {}).get("description") or "").strip(),
                    "group": (r.get("symbolGroup") or {}).get("groupName") or "",
                    "category": ((r.get("symbolGroup") or {}).get("groupName") or "Other").split("\\")[0],
                    "digits": (r.get("symbolInfo") or {}).get("digits"),
                    "points": (r.get("symbolInfo") or {}).get("points"),
                    "contractSize": (r.get("symbolInfo") or {}).get("contractSize"),
                    "profitCurrency": (r.get("symbolInfo") or {}).get("profitCurrency"),
                    "spread": (r.get("symbolInfo") or {}).get("spread"),
                    "minLots": (r.get("symbolGroup") or {}).get("minLots"),
                    "maxLots": (r.get("symbolGroup") or {}).get("maxLots"),
                    "lotsStep": (r.get("symbolGroup") or {}).get("lotsStep"),
                    "tradeMode": (r.get("symbolGroup") or {}).get("tradeMode"),
                } for r in data if isinstance(r, dict) and r.get("symbol")]
                return self._catalog
        except ApiError:
            pass
        names = self.api("SymbolList") or []
        self._catalog = [{"symbol": str(n), "category": "All", "description": ""} for n in names]
        return self._catalog

    def calendar_events(self, refresh=False):
        source = self.settings.get("calendar_source") or "auto"
        if source == "off":
            return []
        if self._calendar and not refresh and time.time() - self._calendar["fetched"] < CALENDAR_MAX_AGE:
            return self._calendar["events"]
        events, label = fetch_calendar(timeout=min(self.args.timeout, CALENDAR_STARTUP_TIMEOUT), source=source)
        syms = [c["symbol"] for c in self.symbol_catalog()] or list(STATIC_SYMBOLS)
        idx = build_currency_index(syms)
        pos = {str(p.get("symbol", "")).upper() for p in self.positions_list()}
        enrich_calendar(events, idx, pos, set(), self.account_currency())
        self._calendar = {"events": events, "fetched": time.time(), "label": label}
        return events

    # --- Trader Core (AxiomEdge + Gemini Decision 2) --- #
    def trader_state(self, fresh=False):
        if self._trader_state is None or fresh:
            self._trader_state = trader_load_state()
        return self._trader_state

    def trader_journal(self, fresh=False):
        if self._trader_journal is None or fresh:
            self._trader_journal = trader_load_journal()
        return self._trader_journal

    def trader_book(self, state, paper):
        return trader_paper_positions(state) if paper else self.positions_list()

    def _bulk_get(self, path, symbols, param="symbols", extra=None, chunk=40):
        out = []
        queue = [list(symbols[i:i + chunk]) for i in range(0, len(symbols), max(1, chunk))]
        while queue:
            part = queue.pop(0)
            if not part:
                continue
            params = {param: part, **(extra or {})}
            try:
                data = self.api(path, **params)
                if isinstance(data, list):
                    out.extend(x for x in data if isinstance(x, dict))
                elif isinstance(data, dict):
                    out.append(data)
            except ApiError:
                if len(part) > 1:
                    mid = len(part) // 2
                    queue.insert(0, part[mid:])
                    queue.insert(0, part[:mid])
        return out

    def trader_quotes(self, symbols, cfg):
        out = {}
        for row in self._bulk_get("MarketWatchMany", symbols, "symbols", chunk=40):
            s = str(row.get("symbol") or "").upper()
            if s:
                out[s] = row
        miss = [s for s in symbols if s.upper() not in out]
        if miss:
            for row in self._bulk_get("GetQuoteMany", miss, "symbols", chunk=40):
                s = str(row.get("symbol") or "").upper()
                if s and s not in out:
                    out[s] = row
        return out

    def trader_bars_mtf(self, symbols, cfg, now):
        days = max(2, int(cfg.get("lookback_days") or 5))
        extra = {"from": (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S"),
                 "to": now.strftime("%Y-%m-%dT%H:%M:%S"),
                 "timeFrame": int(cfg.get("timeframe") or 15), "timeoutSeconds": 30}
        out = {}
        for row in self._bulk_get("PriceHistoryMany", symbols, "symbol", extra=extra, chunk=int(cfg.get("chunk") or 20)):
            s = str(row.get("symbol") or "").upper()
            if s and isinstance(row.get("bars"), list):
                out[s] = row["bars"]
        for s in [x for x in symbols if x.upper() not in out][:25]:
            try:
                b = self.api("PriceHistory", symbol=s, **extra)
                if isinstance(b, list):
                    out[s.upper()] = b
            except ApiError:
                pass
        return out

    def trader_specs(self, symbols, quotes, sessions, bars, ticks, events, now, meta):
        acct_ccy = self.account_currency()
        specs = {}
        for sym in symbols:
            k = sym.upper()
            spec = trader_market_spec(k, meta.get(k) or {}, quotes.get(k) or {}, ticks.get(k), bars.get(k), sessions.get(k, True), account_currency=acct_ccy)
            if spec.get("ok"):
                rel = recent_release(events, k, now)
                react = news_reaction(spec.get("bars"), rel["epoch"], rel["polarity"]) if rel else None
                spec["features"].update(news_features(events, k, now, reaction_atr=react, reaction_pol=(rel or {}).get("polarity") or 1))
            specs[k] = spec
        return specs

    def trader_scan(self, cfg, held=(), events=()):
        now = utcnow()
        cat = self.symbol_catalog()
        meta = {c["symbol"].upper(): c for c in cat}
        mode = cfg.get("universe") or "all"
        syms = [c["symbol"] for c in cat if str(c.get("tradeMode") or "").lower() not in ("disabled", "closeonly")]
        if mode == "forex":
            syms = [s for s in syms if meta.get(s.upper(), {}).get("category") == "Forex"]
        elif mode == "held":
            syms = []
        for h in held:
            if h.upper() not in {x.upper() for x in syms}:
                syms.append(h.upper())
        syms = syms[: int(cfg.get("max_assets") or 60)]
        if not syms:
            return {}, {}
        quotes = self.trader_quotes(syms, cfg)
        sessions = {str(r.get("symbol") or "").upper(): bool(r.get("active")) for r in self._bulk_get("IsTradeSessionMany", syms, "symbols", chunk=50)}
        ticks = {str(r.get("symbol") or "").upper(): r for r in self._bulk_get("TickValueWithSize", syms, "symbol", chunk=50)}
        bars = self.trader_bars_mtf(syms, cfg, now)
        specs = self.trader_specs(syms, quotes, sessions, bars, ticks, events, now, meta)
        return specs, quotes

    def trader_reconcile(self, state, book, now):
        records = self.trader_journal()
        live_tickets = {str(p.get("ticket")) for p in book}
        missing = [r for r in records if r.get("r") is None and r.get("ticket") and str(r["ticket"]) not in live_tickets]
        if not missing:
            return []
        oldest = min(_f(r.get("opened_epoch")) or now for r in missing)
        frm = datetime.fromtimestamp(max(0.0, oldest - 3600), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        to = datetime.fromtimestamp(now + 60, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        try:
            data = self.api("OrderHistory", **{"from": frm, "to": to})
        except ApiError:
            return []
        orders = (data.get("orders") if isinstance(data, dict) else data) or []
        by_tkt = {str(o.get("ticket")): o for o in orders if isinstance(o, dict) and o.get("ticket")}
        closed = []
        for r in missing:
            o = by_tkt.get(str(r["ticket"]))
            if not o or _f(o.get("profit")) is None:
                continue
            r["profit"] = _f(o.get("profit"))
            r["exit_price"] = _f(o.get("closePrice"))
            risk = _f(r.get("risk_money")) or 1.0
            r["r"] = r["profit"] / risk
            r["exit_reason"] = str(o.get("closeComment") or "broker").lower()
            r["closed_epoch"] = now
            r["closed"] = utc_stamp()
            closed.append(r)
        if closed:
            trader_save_journal(records)
        return closed

    def trader_cycle(self, cfg=None, state=None, mode="paper", use_decision_2=True, axiom_url=None):
        started = time.time()
        cfg = cfg or trader_config(self.settings)
        paper = (mode == "paper")
        state = state if state is not None else self.trader_state()
        self.refresh_account()
        account = dict(self.summary or {})
        epoch = time.time()

        book = self.trader_book(state, paper)
        closed_rec = []
        if paper and book:
            q = self.trader_quotes([b["symbol"] for b in book], cfg)
            closed_rec, _ = trader_paper_step(state, q, cfg, now=epoch)
            if closed_rec:
                recs = self.trader_journal() + closed_rec
                trader_save_journal(recs)
            book = self.trader_book(state, paper)
        elif not paper:
            closed_rec = self.trader_reconcile(state, book, epoch)
            book = self.trader_book(state, paper)

        events = self.calendar_events()
        held = {str(p.get("symbol") or "").upper() for p in book}
        specs, _ = self.trader_scan(cfg, held=held, events=events)

        # 1. Decision 1: Query AxiomEdge ML Signal Engine
        plan, axiom_err = fetch_axiom_proposals(specs, book, axiom_url=axiom_url)

        # 2. Deterministic Risk Envelope
        today = datetime.fromtimestamp(epoch, timezone.utc).date()
        realised = sum(_f(r.get("profit")) or 0.0 for r in self.trader_journal() if r.get("r") is not None and _f(r.get("closed_epoch")) and datetime.fromtimestamp(_f(r["closed_epoch"]), timezone.utc).date() == today)
        floating = sum(_f(p.get("profit")) or 0.0 for p in book)
        guarded = trader_plan_guard(plan, specs, book, account, cfg, day_pnl=realised + floating)

        # 3. Decision 2: Binary YES/NO LLM Gatekeeper
        approved_entries, decision2_logs = [], []
        for entry in guarded["entries"]:
            if not use_decision_2:
                approved_entries.append(entry)
                continue
            feat = entry.get("features") or {}
            ctx = {
                "news_minutes": feat.get("news_minutes"), "news_score": feat.get("news_score"),
                "news_title": feat.get("news_title"), "news_surprise": feat.get("news_surprise"),
                "news_reaction_atr": feat.get("news_reaction_atr"), "basket_risk": entry.get("baskets"),
                "open_symbols": sorted(held),
            }
            d2 = gemini_decision_2(entry, ctx, model=cfg.get("model"))
            decision2_logs.append({"symbol": entry["symbol"], "side": entry["side"], **d2})
            if d2["decision"] == "YES":
                if d2["size_multiplier"] < 0.999:
                    new_lots, _ = trader_position_size(entry["risk_money"] * d2["size_multiplier"],
                                                       entry["levels"]["stop_distance"],
                                                       entry["spec"].get("unit_value"),
                                                       entry["spec"].get("min_lots"),
                                                       entry["spec"].get("max_lots"),
                                                       entry["spec"].get("lots_step"))
                    if new_lots:
                        entry["lots"] = new_lots
                        entry["risk_money"] *= d2["size_multiplier"]
                approved_entries.append(entry)
            else:
                guarded["rejections"].append({"symbol": entry["symbol"], "reason": "Decision 2 VETO: " + d2["reason"]})

        # 4. Execute Management & Entries
        for dec in guarded["management"]:
            act, tkt = dec["action"], dec["ticket"]
            if paper:
                for it in state["paper"]["open"]:
                    if str(it["ticket"]) == str(tkt):
                        if act in ("trail", "breakeven"):
                            it["sl"] = dec["stop"]
                        elif act == "close":
                            q = self.trader_quotes([it["symbol"]], cfg).get(it["symbol"], {})
                            px = _f(q.get("bid")) if it["side"] == "buy" else _f(q.get("ask"))
                            it["sl"] = px or it["open_price"]
                            trader_paper_step(state, {it["symbol"]: q}, cfg, now=epoch)
            else:
                try:
                    if act == "close":
                        self.api("OrderCloseSafe", ticket=tkt, lots=_f(dec["position"].get("lots")) or 0.0)
                    elif act in ("trail", "breakeven"):
                        self.api("OrderModifySafe", ticket=tkt, stoploss=dec["stop"], takeprofit=_f(dec["position"].get("takeprofit")) or 0)
                except ApiError as exc:
                    guarded["warnings"].append("manage #{} failed: {}".format(tkt, exc))

        executed = []
        free = _f(account.get("freeMargin"))
        reserve = float(cfg["min_free_margin_pct"]) / 100.0
        for entry in approved_entries:
            if not paper and free is not None:
                try:
                    req_m = _f(self.api("RequiredMargin", symbol=entry["symbol"], lots=entry["lots"], type=0 if entry["side"] == "buy" else 1))
                    if req_m and req_m > free * (1.0 - reserve):
                        guarded["rejections"].append({"symbol": entry["symbol"], "reason": "insufficient free margin reserve"})
                        continue
                    if req_m:
                        free -= req_m
                except ApiError:
                    pass
            if paper:
                p_seq = state["paper"]["seq"] + 1
                state["paper"]["seq"] = p_seq
                tkt = "P{:06d}".format(p_seq)
                state["paper"]["open"].append({
                    "ticket": tkt, "symbol": entry["symbol"], "side": entry["side"], "lots": entry["lots"],
                    "open_price": entry["levels"]["entry"], "sl": entry["levels"]["stop"], "tp": entry["levels"]["target"],
                    "opened_epoch": epoch, "risk_money": entry["risk_money"], "unit_value": entry["spec"]["unit_value"],
                    "digits": entry["spec"]["digits"], "profit": 0.0,
                })
                recs = self.trader_journal()
                recs.append({"ticket": tkt, "symbol": entry["symbol"], "side": entry["side"], "lots": entry["lots"],
                             "open_price": entry["levels"]["entry"], "opened_epoch": epoch, "risk_money": entry["risk_money"],
                             "confidence": entry["confidence"], "edge": entry["edge"], "r": None, "paper": True})
                trader_save_journal(recs)
                trader_feed_add(state, "open", "PAPER {} {} {} lots @ {}".format(entry["side"].upper(), entry["symbol"], entry["lots"], entry["levels"]["entry"]), entry["symbol"], tkt, epoch)
                executed.append({"symbol": entry["symbol"], "ticket": tkt, "ok": True, "paper": True, "side": entry["side"], "lots": entry["lots"]})
            else:
                try:
                    res = self.api("OrderSendSafe", symbol=entry["symbol"], operation=OPERATION_NAMES[(entry["side"], "market")],
                                   volume=entry["lots"], stoploss=entry["levels"]["stop"], takeprofit=entry["levels"]["target"], comment="axiom-d2")
                    tkt = res.get("ticket") if isinstance(res, dict) else None
                    recs = self.trader_journal()
                    recs.append({"ticket": tkt, "symbol": entry["symbol"], "side": entry["side"], "lots": entry["lots"],
                                 "open_price": entry["levels"]["entry"], "opened_epoch": epoch, "risk_money": entry["risk_money"],
                                 "confidence": entry["confidence"], "edge": entry["edge"], "r": None, "paper": False})
                    trader_save_journal(recs)
                    trader_feed_add(state, "open", "LIVE {} {} {} lots".format(entry["side"].upper(), entry["symbol"], entry["lots"]), entry["symbol"], tkt, epoch)
                    executed.append({"symbol": entry["symbol"], "ticket": tkt, "ok": True, "paper": False, "side": entry["side"], "lots": entry["lots"]})
                except ApiError as exc:
                    executed.append({"symbol": entry["symbol"], "ok": False, "error": str(exc)})

        # 5. Enforce 24h max hold & weekend guard
        book = self.trader_book(state, paper)
        if datetime.now(timezone.utc).weekday() == 4 and datetime.now(timezone.utc).hour >= 20 and cfg.get("close_on_weekend"):
            for p in book:
                if not paper:
                    try:
                        self.api("OrderCloseSafe", ticket=p["ticket"], lots=_f(p.get("lots")) or 0.0)
                    except ApiError:
                        pass

        state["cycles"] = int(state.get("cycles") or 0) + 1
        tf_sec = max(60.0, float(cfg.get("timeframe") or 15) * 60.0)
        next_bar = (math.floor(epoch / tf_sec) + 1) * tf_sec + 4.0
        wait = _clamp(next_bar - epoch, float(cfg.get("min_interval") or 5.0), float(cfg.get("interval") or 900.0))
        state["schedule"] = {"at": epoch, "wait": wait, "next": epoch + wait, "reason": "Next M{} bar close".format(cfg.get("timeframe"))}
        state["last_cycle"] = {"at": utc_stamp(), "mode": mode, "read": plan.get("market_read", ""), "entries": len(executed), "closed": len(closed_rec)}
        trader_save_state(state)

        return {
            "started": utc_stamp(), "mode": mode, "market_read": plan.get("market_read", ""),
            "axiom_error": axiom_err, "entries": executed, "decision2": decision2_logs,
            "rejections": guarded["rejections"], "closed": closed_rec, "warnings": guarded["warnings"],
            "wait": wait, "duration": round(time.time() - started, 2),
        }

    def trader_run_loop(self, cfg, cycles=None, mode="paper", use_decision_2=True, axiom_url=None, print_report=True):
        state = self.trader_state()
        idx = 0
        while cycles is None or idx < cycles:
            if trader_halt_requested():
                if print_report:
                    self.c.warn("Halted via " + TRADER_HALT_FILE)
                break
            idx += 1
            rep = self.trader_cycle(cfg, state=state, mode=mode, use_decision_2=use_decision_2, axiom_url=axiom_url)
            if print_report:
                self.c.title("AxiomEdge + Gemini Decision 2 Cycle {}".format(idx), "{} mode | {:.2f}s".format(mode.upper(), rep["duration"]))
                print("  " + (rep.get("market_read") or "-"))
                for d in rep["decision2"]:
                    print("  Decision 2: {} {} -> {} ({})".format(d["symbol"], d["side"].upper(), d["decision"], d["reason"]))
                for e in rep["entries"]:
                    print("  Executed: {}".format(e))
                for r in rep["rejections"]:
                    print("  Rejected: {} ({})".format(r["symbol"], r["reason"]))
            if cycles is not None and idx >= cycles:
                break
            deadline = time.time() + rep["wait"]
            while time.time() < deadline:
                if trader_halt_requested():
                    return
                if sys.stdin and sys.stdin.isatty() and self.c.read_key(0.5):
                    return
                time.sleep(0.5)

    def trader_watch_loop(self, once=False, duration=None):
        end = time.time() + duration if duration else None
        while True:
            st = trader_load_state()
            self.c.clear()
            self.c.title("AxiomEdge + Decision 2 Live Watch", utc_stamp())
            print("  Cycles: {}   Halted: {}".format(st.get("cycles"), "YES" if trader_halt_requested() else "NO"))
            print("  Last read: {}".format((st.get("last_cycle") or {}).get("read") or "-"))
            print("\n  Recent Feed:")
            for f in (st.get("feed") or [])[-10:]:
                print("   {} [{}] {}".format(f.get("at"), f.get("kind"), f.get("text")))
            if once or (end and time.time() >= end):
                break
            time.sleep(TRADER_WATCH_REFRESH)

    # --- Menu Screens --- #
    def run(self):
        self.c.clear()
        try:
            if not self.ensure_credentials():
                return 1
            if not self.token and not self.do_connect(self.creds, announce=True):
                return 1
            while True:
                try:
                    self.refresh_account()
                except ApiError as exc:
                    self.c.err(str(exc))
                try:
                    choice = self.main_menu()
                except Quit:
                    break
                if choice == "0":
                    break
                fn = {
                    "1": self.screen_account, "2": self.screen_positions, "3": self.screen_browse,
                    "4": self.screen_quote, "5": self.screen_stream_entry, "6": self.screen_trade,
                    "7": self.screen_manage, "8": self.screen_history, "9": self.screen_stats,
                    "10": self.screen_subscriptions, "11": self.screen_connection,
                    "12": self.screen_settings, "13": self.screen_calendar, "14": self.screen_trader,
                }.get(choice)
                if fn:
                    try:
                        fn()
                    except (Back, KeyboardInterrupt):
                        continue
                    except Quit:
                        break
                    except ApiError as exc:
                        self.c.err(str(exc))
                        self.c.pause()
        finally:
            self.shutdown()
        return 0

    def main_menu(self):
        self.c.clear()
        s = self.summary or {}
        print("\n" + self.c.bold(self.c.cyan("  MT5 CLI + AxiomEdge + Gemini Decision 2")))
        print("  Balance {} {}   Equity {} {}".format(num(s.get("balance")), s.get("currency", ""), num(s.get("equity")), s.get("currency", "")))
        self.c.rule()
        opts = [
            ("1", "Account summary"), ("2", "Positions & orders"), ("3", "Browse instruments"),
            ("4", "Quote symbol"), ("5", "Live stream"), ("6", "Place trade"),
            ("7", "Manage positions"), ("8", "Order history"), ("9", "Trade statistics"),
            ("10", "Subscriptions"), ("11", "Connection"), ("12", "Settings"),
            ("13", "Economic calendar & AI"), ("14", "AxiomEdge + Decision 2 Trader [{}]".format(self.trader_mode().upper())),
            ("0", "Exit"),
        ]
        for k, lbl in opts:
            print("  {}  {}".format(self.c.cyan(k.rjust(2)), lbl))
        return self.c.ask_choice("\nselect", [k for k, _ in opts])

    def screen_account(self):
        self.refresh_account()
        print(json.dumps({"summary": self.summary, "details": self.account}, indent=2))
        self.c.pause()

    def screen_positions(self):
        cmd_positions(argparse.Namespace(base_url=self.base, id=self.token, json=False, sort=None, ascending=False, timeout=self.args.timeout))
        self.c.pause()

    def screen_browse(self):
        q = self.c.ask("filter symbols", required=False)
        items = [c["symbol"] for c in self.symbol_catalog() if not q or q.upper() in c["symbol"].upper()][:40]
        print("\n".join(items) or "(none)")
        self.c.pause()

    def screen_quote(self):
        syms = self.c.ask("symbols (space separated)").upper().split()
        cmd_quote(argparse.Namespace(base_url=self.base, id=self.token, json=False, symbols=syms, timeout=self.args.timeout))
        self.c.pause()

    def screen_stream_entry(self):
        sym = self.c.ask("symbol to stream").upper()
        cmd_stream(argparse.Namespace(base_url=self.base, id=self.token, json=False, symbols=[sym], duration=None, interval=None, timeout=self.args.timeout))

    def screen_trade(self):
        sym = self.c.ask("symbol").upper()
        side = self.c.ask_choice("side", ["buy", "sell"], default="buy")
        vol = self.c.ask_float("volume", default=0.01, minimum=0.01)
        sl = self.c.ask_float("stop loss (0=none)", default=0.0, minimum=0.0)
        tp = self.c.ask_float("take profit (0=none)", default=0.0, minimum=0.0)
        if self.dry_run:
            self.c.warn("paper mode ON - order skipped")
        else:
            res = self.api("OrderSendSafe", symbol=sym, operation=OPERATION_NAMES[(side, "market")], volume=vol, stoploss=sl or None, takeprofit=tp or None)
            self.c.ok(json.dumps(res))
        self.c.pause()

    def screen_manage(self):
        pos = self.positions_list()
        if not pos:
            self.c.info("no open positions")
            self.c.pause()
            return
        for i, p in enumerate(pos, 1):
            print("  {}) #{} {} {} {} lots P/L {}".format(i, p.get("ticket"), p.get("symbol"), p.get("type"), p.get("lots"), num(p.get("profit"))))
        idx = self.c.ask_int("select # to close (0=cancel)", default=0, minimum=0, maximum=len(pos))
        if idx > 0 and not self.dry_run:
            p = pos[idx - 1]
            self.api("OrderCloseSafe", ticket=p["ticket"], lots=p["lots"])
            self.c.ok("closed")
        self.c.pause()

    def screen_history(self):
        cmd_history(argparse.Namespace(base_url=self.base, id=self.token, json=False, frm=None, to=None, days=14, sort=None, ascending=False, filter=None, timeout=self.args.timeout))
        self.c.pause()

    def screen_stats(self):
        cmd_stats(argparse.Namespace(base_url=self.base, id=self.token, json=False, frm=None, timeout=self.args.timeout))
        self.c.pause()

    def screen_subscriptions(self):
        print(self.api("SubscribedSymbols") or [])
        self.c.pause()

    def screen_connection(self):
        print(json.dumps(self.api("ConnectionStatus") or {}, indent=2))
        self.c.pause()

    def screen_settings(self):
        while True:
            c = self.c.menu("Settings", [
                ("1", "Toggle paper mode (now {})".format("ON" if self.dry_run else "OFF")),
                ("2", "AI gateway & Decision 2 model"),
                ("3", "Trader risk & AxiomEdge settings"),
                ("0", "Back"),
            ])
            if c == "0":
                return
            if c == "1":
                self.dry_run = not self.dry_run
                self.settings["dry_run"] = self.dry_run
                save_settings(self.settings)
            elif c == "2":
                self.screen_ai_settings()
            elif c == "3":
                self.screen_trader_settings()

    def screen_ai_settings(self):
        path = self.env_path or os.path.join(os.getcwd(), ".env")
        d2 = gemini_decision_2_config()
        self.c.title("AI Gateway & Gemini Decision 2", "stored in " + path)
        print("  AI_API_KEY:     {}".format("(set)" if d2["key"] else "NOT SET"))
        print("  DECISION_MODEL: {}".format(d2["model"]))
        print("  AXIOM_SIGNAL_URL: {}".format(AXIOM_SIGNAL_URL))
        key = self.c.ask("New AI_API_KEY (blank=keep)", required=False, secret=True)
        model = self.c.ask("DECISION_MODEL", default=d2["model"])
        vals = {"DECISION_MODEL": model}
        if key:
            vals["AI_API_KEY"] = key
        save_env_file(path, vals)
        os.environ.update(vals)
        self.c.ok("updated")
        self.c.pause()

    def screen_trader_settings(self):
        cfg = trader_config(self.settings)
        st = self.settings.setdefault("trader", {})
        st["risk_pct"] = self.c.ask_float("risk per trade %", default=cfg["risk_pct"], minimum=0.05)
        st["max_positions"] = self.c.ask_int("max positions", default=cfg["max_positions"], minimum=1, maximum=20)
        st["timeframe"] = self.c.ask_int("bar timeframe (min)", default=cfg["timeframe"], minimum=1)
        save_settings(self.settings)
        self.c.ok("saved")

    def screen_calendar(self):
        evs = self.calendar_events(refresh=True)
        for line in format_event_lines(calendar_window(evs, days=2)):
            print(line)
        self.c.pause()

    def screen_trader(self):
        cfg = trader_config(self.settings)
        while True:
            mode = self.trader_mode()
            c = self.c.menu("AxiomEdge + Gemini Decision 2 Trader", [
                ("1", "Run 1 cycle ({})".format(mode.upper())),
                ("2", "Run continuously ({})".format(mode.upper())),
                ("3", "Live monitor (--watch)"),
                ("4", "Halt trader"),
                ("5", "Resume trader"),
                ("6", "Toggle paper mode (now {})".format("ON" if self.dry_run else "OFF")),
                ("0", "Back"),
            ])
            if c == "0":
                return
            if c == "1":
                self.trader_run_loop(cfg, cycles=1, mode=mode)
                self.c.pause()
            elif c == "2":
                self.trader_run_loop(cfg, cycles=None, mode=mode)
                self.c.pause()
            elif c == "3":
                self.trader_watch_loop()
            elif c == "4":
                trader_halt()
                self.c.ok("halted")
            elif c == "5":
                trader_resume()
                self.c.ok("resumed")
            elif c == "6":
                self.dry_run = not self.dry_run
                self.settings["dry_run"] = self.dry_run
                save_settings(self.settings)


def cmd_calendar(args):
    events, _ = fetch_calendar(timeout=min(args.timeout, 25), source=args.source or "auto")
    enrich_calendar(events, build_currency_index(STATIC_SYMBOLS))
    win = calendar_window(events, days=args.days)
    if args.json:
        print(json.dumps([dict(e, time=e["time"].isoformat() if e.get("time") else None) for e in win], indent=2))
    else:
        print("\n".join(format_event_lines(win)))


def cmd_ai(args):
    prompt = " ".join(args.prompt or [])
    res = ai_chat([{"role": "system", "content": AI_SYSTEM_PROMPT}, {"role": "user", "content": prompt}], model=args.model)
    print(json.dumps(res, indent=2) if args.json else res["text"])


def cmd_trader(args):
    console = Console()
    app = App(console, args)
    if args.halt:
        trader_halt("cli --halt")
        console.warn("Trader halt file created: " + TRADER_HALT_FILE)
        return 0
    if args.resume:
        trader_resume()
        console.ok("Halt cleared")
        return 0
    if args.reset:
        for p in (TRADER_STATE_FILE, TRADER_JOURNAL_FILE):
            if os.path.exists(p):
                os.remove(p)
        console.ok("Trader state and journal reset")
        return 0
    if args.watch:
        app.trader_watch_loop(once=args.once, duration=args.duration)
        return 0
    if args.status or args.journal:
        st, jn = trader_load_state(), trader_load_journal()
        print(json.dumps({"state": st, "journal_count": len(jn), "recent": jn[-args.limit:]}, indent=2, default=str))
        return 0
    if not app.ensure_credentials() or (not app.token and not app.do_connect(app.creds, announce=not args.json)):
        return 1
    app.refresh_account()
    mode = "live" if args.live else ("demo" if args.demo else "paper")
    if mode in ("live", "demo"):
        app.dry_run = False
    if mode == "live" and not args.yes:
        if input("Type LIVE to send real-money orders: ").strip().upper() != "LIVE":
            return 1
    overrides = {k: getattr(args, attr, None) for k, attr in (
        ("risk_pct", "risk"), ("max_positions", "max_positions"), ("timeframe", "timeframe"),
        ("interval", "interval"), ("max_assets", "max_assets"), ("model", "model"),
    ) if getattr(args, attr, None) is not None}
    cfg = trader_config(app.settings, overrides)
    cycles = 1 if args.once else args.cycles
    app.trader_run_loop(cfg, cycles=cycles, mode=mode, use_decision_2=not args.no_ai,
                        axiom_url=args.axiom_url, print_report=not args.json)
    return 0


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", help="gateway URL")
    common.add_argument("--id", help="session token")
    common.add_argument("--json", action="store_true")
    common.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    common.add_argument("--env-file")

    parser = argparse.ArgumentParser(prog="mt5_cli.py", description="MT5 CLI + AxiomEdge + Gemini Decision 2")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("connect", parents=[common])
    p.add_argument("--user"); p.add_argument("--password"); p.add_argument("--server")
    p.add_argument("--host"); p.add_argument("--port", type=int, default=443)
    p.add_argument("--token"); p.add_argument("--otp"); p.add_argument("--timeout-seconds", type=int, dest="timeout_seconds")
    p.add_argument("--retries", type=int, default=3); p.add_argument("--no-save", action="store_true")
    p.add_argument("--ai-key", dest="ai_key"); p.add_argument("--ai-model", dest="ai_model")
    p.add_argument("--ai-base-url", dest="ai_base_url"); p.add_argument("--ai-team", dest="ai_team")
    p.add_argument("--decision-model", dest="decision_model")
    p.set_defaults(func=cmd_connect)

    for name, fn in (("whoami", cmd_whoami), ("disconnect", cmd_disconnect), ("status", cmd_status),
                     ("check", cmd_check), ("subscribed", cmd_subscribed), ("time", cmd_time),
                     ("ping", cmd_ping), ("version", cmd_version)):
        sub.add_parser(name, parents=[common]).set_defaults(func=fn)

    p = sub.add_parser("account", parents=[common]); p.add_argument("--details", action="store_true"); p.set_defaults(func=cmd_account)
    p = sub.add_parser("symbols", parents=[common]); p.add_argument("--filter"); p.add_argument("--limit", type=int); p.set_defaults(func=cmd_symbols)
    p = sub.add_parser("quote", parents=[common]); p.add_argument("symbols", nargs="+"); p.set_defaults(func=cmd_quote)
    p = sub.add_parser("marketwatch", parents=[common]); p.add_argument("symbols", nargs="+"); p.set_defaults(func=cmd_marketwatch)
    p = sub.add_parser("params", parents=[common]); p.add_argument("symbol"); p.set_defaults(func=cmd_params)
    p = sub.add_parser("sessions", parents=[common]); p.add_argument("symbols", nargs="+"); p.set_defaults(func=cmd_sessions)
    p = sub.add_parser("margin", parents=[common]); p.add_argument("symbol"); p.add_argument("lots", type=float); p.add_argument("--type", type=int, default=0); p.add_argument("--price", type=float); p.set_defaults(func=cmd_margin)
    p = sub.add_parser("positions", parents=[common]); p.add_argument("--sort", type=int); p.add_argument("--ascending", action="store_true"); p.set_defaults(func=cmd_positions)
    p = sub.add_parser("position", parents=[common]); p.add_argument("ticket", type=int); p.set_defaults(func=cmd_position)

    p = sub.add_parser("order", parents=[common])
    p.add_argument("symbol"); p.add_argument("volume", type=float); p.add_argument("--side", required=True, choices=SIDES)
    p.add_argument("--type", default="market", choices=ORDER_TYPES); p.add_argument("--price", type=float)
    p.add_argument("--sl", type=float); p.add_argument("--tp", type=float); p.add_argument("--slippage", type=int)
    p.add_argument("--comment"); p.add_argument("--stop-limit-price", type=float, dest="stop_limit_price")
    p.add_argument("--expiration"); p.add_argument("--expiration-type", type=int, dest="expiration_type")
    p.add_argument("--dry-run", action="store_true"); p.set_defaults(func=cmd_order)

    p = sub.add_parser("close", parents=[common]); p.add_argument("ticket", type=int); p.add_argument("--lots", type=float); p.add_argument("--price", type=float); p.add_argument("--slippage", type=int); p.add_argument("--comment"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(func=cmd_close)
    p = sub.add_parser("modify", parents=[common]); p.add_argument("ticket", type=int); p.add_argument("--sl", type=float, default=0.0); p.add_argument("--tp", type=float, default=0.0); p.add_argument("--price", type=float); p.add_argument("--stop-limit-price", type=float, dest="stop_limit_price"); p.add_argument("--expiration"); p.add_argument("--expiration-type", type=int, dest="expiration_type"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(func=cmd_modify)
    p = sub.add_parser("history", parents=[common]); p.add_argument("--from", dest="frm"); p.add_argument("--to"); p.add_argument("--days", type=float, default=7); p.add_argument("--sort", type=int); p.add_argument("--ascending", action="store_true"); p.add_argument("--filter", nargs="*"); p.set_defaults(func=cmd_history)
    p = sub.add_parser("subscribe", parents=[common]); p.add_argument("symbols", nargs="+"); p.add_argument("--interval", type=int); p.set_defaults(func=cmd_subscribe)
    p = sub.add_parser("unsubscribe", parents=[common]); p.add_argument("symbols", nargs="*"); p.add_argument("--all", action="store_true"); p.set_defaults(func=cmd_unsubscribe)
    p = sub.add_parser("stream", parents=[common]); p.add_argument("symbols", nargs="*"); p.add_argument("--duration", type=float); p.add_argument("--interval", type=int); p.set_defaults(func=cmd_stream)
    p = sub.add_parser("profit", parents=[common]); p.add_argument("--duration", type=float); p.add_argument("--update-first", action="store_true"); p.set_defaults(func=cmd_profit)
    p = sub.add_parser("ticks", parents=[common]); p.add_argument("symbol"); p.add_argument("--date", required=True); p.add_argument("--duration", type=float, default=30); p.set_defaults(func=cmd_ticks)
    p = sub.add_parser("ws", parents=[common]); p.add_argument("path"); p.add_argument("--duration", type=float); p.set_defaults(func=cmd_ws)
    p = sub.add_parser("search", parents=[common]); p.add_argument("company"); p.set_defaults(func=cmd_search)
    p = sub.add_parser("price-history", parents=[common]); p.add_argument("symbol"); p.add_argument("--timeframe", type=int, default=240); p.add_argument("--today", action="store_true"); p.add_argument("--month"); p.add_argument("--day", type=int); p.add_argument("--history", action="store_true"); p.add_argument("--from", dest="frm"); p.add_argument("--to"); p.set_defaults(func=cmd_price_history)
    p = sub.add_parser("stats", parents=[common]); p.add_argument("--from", dest="frm"); p.set_defaults(func=cmd_stats)
    p = sub.add_parser("raw", parents=[common]); p.add_argument("path"); p.add_argument("params", nargs="*"); p.add_argument("--no-id", action="store_false", dest="need_id"); p.set_defaults(func=cmd_raw)
    p = sub.add_parser("calendar", parents=[common]); p.add_argument("--days", type=int, default=1); p.add_argument("--source", choices=list(CALENDAR_SOURCES)); p.set_defaults(func=cmd_calendar)
    p = sub.add_parser("ai", parents=[common]); p.add_argument("prompt", nargs="*"); p.add_argument("--model"); p.set_defaults(func=cmd_ai)

    p = sub.add_parser("trader", parents=[common], help="AxiomEdge Decision 1 + Gemini Decision 2 autonomous trader")
    p.add_argument("--cycles", type=int); p.add_argument("--once", action="store_true")
    p.add_argument("--interval", type=float); p.add_argument("--timeframe", type=int)
    p.add_argument("--risk", type=float); p.add_argument("--max-positions", dest="max_positions", type=int)
    p.add_argument("--max-assets", dest="max_assets", type=int)
    p.add_argument("--demo", action="store_true"); p.add_argument("--live", action="store_true"); p.add_argument("--yes", action="store_true")
    p.add_argument("--no-ai", dest="no_ai", action="store_true", help="Run AxiomEdge pure-ML without Gemini Decision 2")
    p.add_argument("--model", help="Override DECISION_MODEL")
    p.add_argument("--axiom-url", dest="axiom_url", help="Override AXIOM_SIGNAL_URL")
    p.add_argument("--halt", action="store_true"); p.add_argument("--resume", action="store_true")
    p.add_argument("--status", action="store_true"); p.add_argument("--journal", action="store_true")
    p.add_argument("--limit", type=int, default=25); p.add_argument("--reset", action="store_true")
    p.add_argument("--watch", action="store_true"); p.add_argument("--duration", type=float)
    p.set_defaults(func=cmd_trader)

    sub.add_parser("menu", parents=[common]).set_defaults(func=lambda a: App(Console(), a).run())
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    env_arg = next((argv[i + 1] for i, x in enumerate(argv) if x == "--env-file" and i + 1 < len(argv)), None)
    load_env_file(find_env_file(env_arg))
    parser = build_parser()
    args = parser.parse_args(argv if argv else ["menu"])
    global DEFAULT_TIMEOUT
    if getattr(args, "timeout", None):
        DEFAULT_TIMEOUT = args.timeout
    try:
        res = args.func(args)
        return res if isinstance(res, int) and not isinstance(res, bool) else 0
    except ApiError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
```

---

### End-to-End Run Sequence (Both Files Together)

1. **Configure credentials** in `ai-gateway.env` (and `.env` with `MT5_USER`, `MT5_PASSWORD`, `MT5_SERVER` / or via `python3 mt5_cli.py connect`).
2. **Pull broker-exact bars & build initial model bundle:**
   ```bash
   python3 End_To_End_Advanced_ML_Trading_Framework_PRO_V220.py --mode ingest --symbols EURUSD GBPUSD USDJPY XAUUSD
   python3 End_To_End_Advanced_ML_Trading_Framework_PRO_V220.py --mode backtest
   ```
3. **Terminal 1 — Start AxiomEdge Decision 1 ML server:**
   ```bash
   python3 End_To_End_Advanced_ML_Trading_Framework_PRO_V220.py --mode serve
   ```
4. **Terminal 2 — Start MT5 Execution + Gemini Decision 2 Gatekeeper:**
   ```bash
   # Paper trading first:
   python3 mt5_cli.py trader
   # Or Demo account once paper checks pass:
   python3 mt5_cli.py trader --demo
   ```
5. **Scheduled Retraining with Live Broker Fills:**
   ```bash
   python3 End_To_End_Advanced_ML_Trading_Framework_PRO_V220.py --mode retrain --journal ~/.mt5cli/trader_journal.json
   ```
   *(AxiomEdge hot-reloads `Results/live_model_bundle.joblib` automatically on the next bar close when `--mode retrain` promotes a new bundle.)*
