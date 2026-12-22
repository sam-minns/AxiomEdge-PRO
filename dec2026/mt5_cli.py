#!/usr/bin/env python3
"""mt5_cli - command-line MetaTrader 5 client + AxiomEdge & Gemini Decision 2 bridge.

Standard library only - place beside mt5_trader_core.py.

Usage:
    python3 mt5_cli.py connect --user 9001898 --server Eightcap-Demo
    python3 mt5_cli.py trader --once          # Paper mode: AxiomEdge + Gemini Decision 2
    python3 mt5_cli.py trader --demo          # Demo account real orders
    python3 mt5_cli.py trader --watch         # Live read-only monitor
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mt5_trader_core import (
    AI_DEFAULT_MODEL, AXIOM_SIGNAL_URL, CALENDAR_SOURCES, CONFIG_DIR, DEFAULT_BASE,
    DEFAULT_TIMEOUT, OPERATION_NAMES, ORDER_TYPES, SESSION_FILE, SIDES, STATIC_SYMBOLS,
    TRADER_HALT_FILE, TRADER_JOURNAL_FILE, TRADER_STATE_FILE, AiError, ApiError, WSClient,
    _clamp, _f, ai_chat, ai_config, build_currency_index, clear_session,
    connect_with_credentials, enrich_calendar, env_credentials, fetch_axiom_proposals,
    fetch_calendar, gemini_decision_2, gemini_decision_2_config, http_get,
    load_all_env_files, load_session, load_settings, news_features, num, save_env_file,
    save_session, save_settings, trader_config, trader_enforce_live, trader_feed_add,
    trader_halt, trader_halt_requested, trader_load_journal, trader_load_state,
    trader_market_spec, trader_paper_positions, trader_paper_step, trader_plan_guard,
    trader_position_size, trader_resume, trader_save_journal, trader_save_state,
    trader_update_journal_close, utc_stamp, utcnow,
)

try:
    import select as _select
except Exception:
    _select = None

AI_CLI_FLAGS = (
    ("ai_key", "AI_API_KEY"), ("ai_base_url", "AI_BASE_URL"),
    ("ai_model", "AI_MODEL"), ("ai_team", "AI_TEAM"),
    ("decision_model", "DECISION_MODEL"),
)


def default_base():
    return os.environ.get("MT5_API_URL") or DEFAULT_BASE


def base_url(args):
    return (getattr(args, "base_url", None) or default_base()).rstrip("/")


def die(msg, code=2):
    print("error: " + msg, file=sys.stderr)
    sys.exit(code)


def resolve_token(args, required=True, auto=True):
    token = getattr(args, "id", None) or os.environ.get("MT5_TOKEN") or load_session().get("token")
    if not token and auto:
        token = connect_with_credentials(base_url(args), env_credentials(None), timeout=getattr(args, "timeout", DEFAULT_TIMEOUT))
    if not token and required:
        die("no session - run: mt5_cli.py connect --user <login> --server <server>")
    return token


def emit(args, payload, human=None):
    if getattr(args, "json", False) or human is None:
        print(json.dumps(payload, indent=2) if isinstance(payload, (dict, list)) else payload)
    else:
        human()


def print_table(rows, headers=None, right_align=()):
    rows = [[("" if c is None else str(c)) for c in (r if isinstance(r, (list, tuple)) else r.values())] for r in rows]
    if not rows:
        print("(none)")
        return
    headers = headers or [str(i) for i in range(len(rows[0]))]
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    fmt = "  ".join(("{:>%d}" if i in right_align else "{:<%d}") % w for i, w in enumerate(widths))
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt.format(*r))


def calendar_window(events, days=1):
    tz = datetime.now().astimezone().tzinfo or timezone.utc
    start = datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    horizon = start + timedelta(days=max(1, days))
    return [e for e in events if e["time"] and start <= e["time"] < horizon]


def format_event_lines(events):
    tz = datetime.now().astimezone().tzinfo or timezone.utc
    lines, last_day = [], None
    for ev in events:
        when = ev["time"].astimezone(tz) if ev.get("time") else None
        if when and when.date() != last_day:
            last_day = when.date()
            lines.extend(["", "  " + when.strftime("%A %d %B")])
        lines.append("  {} {} {:<4}  {}  [{} {}/10]".format(
            when.strftime("%H:%M") if when else "--:--",
            (ev.get("currency") or "?").ljust(3),
            str(ev.get("band") or "low").upper()[:4],
            ev.get("title") or "", ev.get("impact") or "?", ev.get("score") or 0))
    return lines


# --------------------------------------------------------------------------- #
# CLI Command Handlers
# --------------------------------------------------------------------------- #
def cmd_connect(args):
    creds = env_credentials(getattr(args, "env_file", None))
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
        ep, params = "ConnectByToken", {"id": args.token}
    elif args.server:
        ep, params["server"] = "ConnectEx", args.server
    elif args.host:
        ep, params["host"], params["port"] = "Connect", args.host, args.port or 443
    else:
        die("give --server or --host, or configure .env")
    if not args.token and not args.user:
        die("--user is required")
    pw = args.password
    if not pw and not args.token:
        import getpass
        pw = getpass.getpass("MT5 password: ")
    if pw:
        params["password"] = pw

    token = None
    for att in range(1, (1 if args.token else max(1, args.retries)) + 1):
        try:
            token = http_get(base, ep, params)
            break
        except ApiError as exc:
            if att >= args.retries or exc.code not in ("CONNECT_ERROR", "TIMEOUT", "NETWORK"):
                raise
            time.sleep(2 * att)
    if not isinstance(token, str) or len(token) < 8:
        raise ApiError("unexpected connect response", code="CONNECT")

    session = {"token": token, "base_url": base, "user": args.user, "server": args.server, "host": args.host, "saved_at": utc_stamp()}
    try:
        session["account"] = http_get(base, "AccountDetails", {"id": token}) or {}
    except ApiError:
        pass
    if not args.no_save:
        save_session(session)
    vals = {name: str(getattr(args, attr)) for attr, name in AI_CLI_FLAGS if getattr(args, attr, None)}
    if vals:
        target = getattr(args, "env_file", None) or os.path.join(os.getcwd(), ".env")
        save_env_file(target, vals)
        os.environ.update(vals)
    emit(args, {"token": token, "account": session.get("account")}, lambda: print("connected: token saved to " + SESSION_FILE))
    return token


def cmd_account(args):
    base, token = base_url(args), resolve_token(args)
    s = http_get(base, "AccountSummary", {"id": token})
    d = http_get(base, "AccountDetails", {"id": token}) if args.details else None
    if args.json:
        print(json.dumps({"summary": s, "details": d}, indent=2))
    elif isinstance(s, dict):
        cur = s.get("currency", "")
        print("Balance: {} {}   Equity: {} {}   Free Margin: {} {}".format(num(s.get("balance")), cur, num(s.get("equity")), cur, num(s.get("freeMargin")), cur))
        print("Profit:  {} {}   Margin: {} {}   Margin Level: {} %".format(num(s.get("profit")), cur, num(s.get("margin")), cur, num(s.get("marginLevel"))))


def cmd_status(args):
    data = http_get(base_url(args), "ConnectionStatus", {"id": resolve_token(args)})
    emit(args, data)


def cmd_check(args):
    data = http_get(base_url(args), "CheckConnect", {"id": resolve_token(args)})
    emit(args, data, lambda: print("ok"))


def cmd_disconnect(args):
    tok = resolve_token(args, required=False, auto=False)
    if tok:
        http_get(base_url(args), "Disconnect", {"id": tok})
    clear_session()
    emit(args, {"disconnected": True}, lambda: print("disconnected"))


def cmd_symbols(args):
    base, tok = base_url(args), resolve_token(args)
    names = http_get(base, "SymbolList", {"id": tok}) or []
    if args.filter:
        names = [s for s in names if args.filter.upper() in str(s).upper()]
    if args.limit:
        names = names[:args.limit]
    emit(args, names, lambda: print("\n".join(str(n) for n in names)))


def cmd_quote(args):
    base, tok = base_url(args), resolve_token(args)
    data = http_get(base, "GetQuote", {"id": tok, "symbol": args.symbols[0]}) if len(args.symbols) == 1 else http_get(base, "GetQuoteMany", {"id": tok, "symbols": list(args.symbols)})
    rows = [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if args.json:
        print(json.dumps(data, indent=2))
        return
    tbl = []
    for r in rows:
        if isinstance(r, dict):
            b, a = r.get("bid"), r.get("ask")
            sp = num(a - b, 5) if (isinstance(b, (int, float)) and isinstance(a, (int, float))) else ""
            tbl.append([r.get("symbol"), num(b, 5), num(a, 5), sp, r.get("time", "")])
    print_table(tbl, headers=["SYMBOL", "BID", "ASK", "SPREAD", "TIME"], right_align=(1, 2, 3))


def cmd_marketwatch(args):
    data = http_get(base_url(args), "MarketWatchMany", {"id": resolve_token(args), "symbols": list(args.symbols)})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    rows = [[r.get("symbol"), num(r.get("bid"), 5), num(r.get("ask"), 5), num(r.get("high"), 5), num(r.get("low"), 5), num(r.get("dailyChange"), 2)] for r in (data if isinstance(data, list) else [])]
    print_table(rows, headers=["SYMBOL", "BID", "ASK", "HIGH", "LOW", "CHG%"], right_align=(1, 2, 3, 4, 5))


def cmd_params(args):
    data = http_get(base_url(args), "SymbolParams", {"id": resolve_token(args), "symbol": args.symbol})
    emit(args, data)


def cmd_sessions(args):
    base, tok = base_url(args), resolve_token(args)
    if len(args.symbols) == 1:
        d = http_get(base, "IsTradeSession", {"id": tok, "symbol": args.symbols[0]})
        rows = [{"symbol": args.symbols[0], "active": d}]
    else:
        d = http_get(base, "IsTradeSessionMany", {"id": tok, "symbols": list(args.symbols)})
        rows = d if isinstance(d, list) else []
    emit(args, d, lambda: print_table([[r.get("symbol"), "OPEN" if r.get("active") else "closed"] for r in rows], headers=["SYMBOL", "MARKET"]))


def cmd_margin(args):
    d = http_get(base_url(args), "RequiredMargin", {"id": resolve_token(args), "symbol": args.symbol, "lots": args.lots, "type": args.type, "price": args.price})
    emit(args, d, lambda: print("required margin: {}".format(num(d))))


def cmd_positions(args):
    data = http_get(base_url(args), "OpenedOrders", {"id": resolve_token(args), "sort": args.sort, "ascending": args.ascending}) or []
    if args.json:
        print(json.dumps(data, indent=2))
        return
    rows = [[o.get("ticket"), o.get("symbol"), o.get("type"), o.get("lots"), num(o.get("openPrice"), 5),
             num(o.get("stopLoss"), 5), num(o.get("takeprofit"), 5), num(o.get("profit")), o.get("comment", "")] for o in data]
    print_table(rows, headers=["TICKET", "SYMBOL", "TYPE", "LOTS", "OPEN", "SL", "TP", "PROFIT", "COMMENT"], right_align=(3, 4, 5, 6, 7))


def cmd_position(args):
    emit(args, http_get(base_url(args), "OpenedOrder", {"id": resolve_token(args), "ticket": args.ticket}))


def cmd_order(args):
    side, otype = args.side.lower(), args.type.lower()
    if otype != "market" and args.price is None:
        die("--price required for non-market orders")
    params = {"id": resolve_token(args), "symbol": args.symbol, "operation": OPERATION_NAMES[(side, otype)],
              "volume": args.volume, "price": args.price, "slippage": args.slippage, "stoploss": args.sl,
              "takeprofit": args.tp, "comment": args.comment, "stopLimitPrice": args.stop_limit_price,
              "expiration": args.expiration, "expirationType": args.expiration_type}
    if args.dry_run:
        print(json.dumps({"endpoint": "/OrderSendSafe", "params": params}, indent=2))
        return
    emit(args, http_get(base_url(args), "OrderSendSafe", params))


def cmd_close(args):
    params = {"id": resolve_token(args), "ticket": args.ticket, "lots": args.lots, "price": args.price, "slippage": args.slippage, "comment": args.comment}
    if args.dry_run:
        print(json.dumps({"endpoint": "/OrderCloseSafe", "params": params}, indent=2))
        return
    emit(args, http_get(base_url(args), "OrderCloseSafe", params))


def cmd_modify(args):
    params = {"id": resolve_token(args), "ticket": args.ticket, "stoploss": args.sl, "takeprofit": args.tp, "price": args.price}
    if args.dry_run:
        print(json.dumps({"endpoint": "/OrderModifySafe", "params": params}, indent=2))
        return
    emit(args, http_get(base_url(args), "OrderModifySafe", params))


def cmd_history(args):
    to = args.to or utcnow().strftime("%Y-%m-%dT%H:%M:%S")
    frm = args.frm or (utcnow() - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%S")
    data = http_get(base_url(args), "OrderHistory", {"id": resolve_token(args), "from": frm, "to": to, "sort": args.sort, "ascending": args.ascending, "filter": args.filter})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    orders = (data.get("orders") if isinstance(data, dict) else data) or []
    rows = [[o.get("ticket"), o.get("symbol"), o.get("type"), o.get("lots"), num(o.get("openPrice") or o.get("price"), 5), num(o.get("closePrice"), 5), o.get("closeTime"), num(o.get("profit"))] for o in orders]
    print_table(rows, headers=["TICKET", "SYMBOL", "TYPE", "LOTS", "OPEN", "CLOSE", "TIME", "PROFIT"], right_align=(3, 4, 5, 7))


def cmd_subscribe(args):
    base, tok = base_url(args), resolve_token(args)
    d = http_get(base, "Subscribe", {"id": tok, "symbol": args.symbols[0], "interval": args.interval}) if len(args.symbols) == 1 else http_get(base, "SubscribeMany", {"id": tok, "symbols": list(args.symbols), "interval": args.interval, "force": True})
    emit(args, d)


def cmd_unsubscribe(args):
    base, tok = base_url(args), resolve_token(args)
    if args.all:
        for s in http_get(base, "SubscribedSymbols", {"id": tok}) or []:
            http_get(base, "UnSubscribe", {"id": tok, "symbol": s})
        print("unsubscribed all")
        return
    for s in args.symbols:
        http_get(base, "UnSubscribe", {"id": tok, "symbol": s})
    print("unsubscribed")


def cmd_subscribed(args):
    emit(args, http_get(base_url(args), "SubscribedSymbols", {"id": resolve_token(args)}))


def _pump(ws, args):
    end = time.time() + args.duration if args.duration else None
    try:
        while end is None or time.time() < end:
            frame = ws.recv(timeout=1.0)
            if frame is not None:
                print(frame.decode("utf-8", "replace"), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ws.close()
    return 0


def cmd_stream(args):
    base, tok = base_url(args), resolve_token(args)
    ws = WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + "/events?id=" + tok)
    for s in args.symbols:
        http_get(base, "Subscribe", {"id": tok, "symbol": s, "interval": args.interval})
    try:
        return _pump(ws, args)
    finally:
        for s in args.symbols:
            try:
                http_get(base, "UnSubscribe", {"id": tok, "symbol": s})
            except ApiError:
                pass


def cmd_profit(args):
    base, tok = base_url(args), resolve_token(args)
    return _pump(WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + "/OnOrderProfit?id=" + tok), args)


def cmd_ticks(args):
    base, tok = base_url(args), resolve_token(args)
    day = datetime.strptime(args.date, "%Y-%m-%d")
    ws = WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + "/OnTickHistory?id=" + tok)
    http_get(base, "TickHistoryRequest", {"id": tok, "symbol": args.symbol, "startYear": day.year, "startMonth": day.month, "startDay": day.day})
    return _pump(ws, args)


def cmd_ws(args):
    base, tok = base_url(args), resolve_token(args)
    p = args.path if args.path.startswith("/") else "/" + args.path
    return _pump(WSClient(base.replace("https://", "wss://").replace("http://", "ws://") + p + ("&" if "?" in p else "?") + "id=" + tok), args)


def cmd_search(args):
    emit(args, http_get(base_url(args), "Search", {"company": args.company}))


def cmd_time(args):
    emit(args, http_get(base_url(args), "ServerTimezone", {"id": resolve_token(args)}))


def cmd_price_history(args):
    base, tok = base_url(args), resolve_token(args)
    if args.month:
        y, m = (int(x) for x in args.month.split("-"))
        data = http_get(base, "PriceHistoryMonth", {"id": tok, "symbol": args.symbol, "year": y, "month": m, "day": args.day or 1, "timeFrame": args.timeframe})
    elif args.history:
        data = http_get(base, "PriceHistory", {"id": tok, "symbol": args.symbol, "timeFrame": args.timeframe, "from": args.frm, "to": args.to})
    else:
        data = http_get(base, "PriceHistoryToday", {"id": tok, "symbol": args.symbol, "timeFrame": args.timeframe})
    if args.json:
        print(json.dumps(data, indent=2))
        return
    bars = data.get("bars", data) if isinstance(data, dict) else data
    rows = [[b.get("time") or b.get("openTime"), num(b.get("openPrice"), 5), num(b.get("highPrice"), 5),
             num(b.get("lowPrice"), 5), num(b.get("closePrice"), 5), b.get("tickVolume") or b.get("volume")]
            for b in (bars or []) if isinstance(b, dict)]
    print_table(rows, headers=["TIME", "OPEN", "HIGH", "LOW", "CLOSE", "VOL"], right_align=(1, 2, 3, 4, 5))


def cmd_stats(args):
    emit(args, http_get(base_url(args), "TradeStats", {"id": resolve_token(args), "from": args.frm}))


def cmd_ping(args):
    emit(args, http_get(base_url(args), "Ping"), lambda: print("pong"))


def cmd_version(args):
    emit(args, http_get(base_url(args), "Version"))


def cmd_whoami(args):
    emit(args, load_session() or "(no saved session)")


def cmd_raw(args):
    params = {}
    for pair in args.params:
        k, _, v = pair.partition("=")
        params[k] = v
    if args.need_id:
        params["id"] = resolve_token(args, required=False)
    emit(args, http_get(base_url(args), args.path, params))


def cmd_calendar(args):
    events, _ = fetch_calendar(timeout=min(args.timeout, 25), source=args.source or "auto")
    enrich_calendar(events, build_currency_index(STATIC_SYMBOLS))
    win = calendar_window(events, days=args.days)
    if args.json:
        print(json.dumps([dict(e, time=e["time"].isoformat() if e.get("time") else None) for e in win], indent=2))
    else:
        print("\n".join(format_event_lines(win)))


def cmd_ai(args):
    res = ai_chat([{"role": "user", "content": " ".join(args.prompt or [])}], model=args.model)
    print(json.dumps(res, indent=2) if args.json else res["text"])


# --------------------------------------------------------------------------- #
# Interactive Console & Trader Application
# --------------------------------------------------------------------------- #
class Quit(Exception):
    pass


class Back(Exception):
    pass


class Console:
    def clear(self):
        if sys.stdout.isatty():
            print("\x1b[2J\x1b[H", end="")

    def title(self, t, sub=""):
        print("\n=== {} ===\n{}".format(t, sub + "\n" if sub else ""))

    def ok(self, t): print("  [OK] " + str(t))
    def warn(self, t): print("  [WARN] " + str(t))
    def err(self, t): print("  [ERR] " + str(t))
    def pause(self):
        try:
            input("  press enter... ")
        except (EOFError, KeyboardInterrupt):
            print()

    def ask(self, label, default=None, secret=False, required=True):
        p = "  {}{}: ".format(label, " [{}]".format(default) if default is not None else "")
        while True:
            try:
                import getpass
                val = (getpass.getpass(p) if (secret and sys.stdin.isatty()) else input(p)).strip()
            except EOFError:
                raise Quit()
            except KeyboardInterrupt:
                print(); raise Back()
            if val.lower() == "back": raise Back()
            if val.lower() in ("quit", "exit"): raise Quit()
            if not val and default is not None: return str(default)
            if val or not required: return val

    def ask_float(self, label, default=None, minimum=None):
        while True:
            try:
                v = float(self.ask(label, default=default))
                if minimum is None or v >= minimum: return v
            except ValueError: pass

    def ask_int(self, label, default=None, minimum=None, maximum=None):
        while True:
            try:
                v = int(float(self.ask(label, default=default)))
                if (minimum is None or v >= minimum) and (maximum is None or v <= maximum): return v
            except ValueError: pass

    def menu(self, title, options):
        self.title(title)
        for k, lbl in options:
            print("  {}  {}".format(k.rjust(2), lbl))
        valid = [str(k) for k, _ in options]
        while True:
            raw = self.ask("select [{}]".format("/".join(valid))).lower()
            if raw in valid: return raw

    def read_key(self, timeout=0.0):
        if os.name == "nt":
            import msvcrt
            end = time.time() + timeout
            while time.time() < end:
                if msvcrt.kbhit(): return msvcrt.getch().decode("utf-8", "ignore")
                time.sleep(0.02)
            return None
        if sys.stdin and sys.stdin.isatty() and _select is not None:
            r, _, _ = _select.select([sys.stdin], [], [], timeout)
            return os.read(sys.stdin.fileno(), 1).decode("utf-8", "ignore") if r else None
        return None


class App:
    def __init__(self, console, args):
        self.c, self.args = console, args
        self.base = base_url(args)
        self.token = getattr(args, "id", None) or os.environ.get("MT5_TOKEN")
        self.creds, self.summary, self.account = {}, {}, {}
        self.settings = load_settings()
        self.dry_run = bool(self.settings.get("dry_run")) or os.environ.get("MT5_DRY_RUN") == "1"
        self._catalog, self._calendar = None, None
        self._trader_state, self._trader_journal = None, None

    def api(self, path, timeout=None, **params):
        if self.token and "id" not in params:
            params["id"] = self.token
        return http_get(self.base, path, params, timeout=timeout or self.args.timeout)

    def refresh_account(self):
        self.summary = self.api("AccountSummary") or {}
        try: self.account = self.api("AccountDetails") or {}
        except ApiError: pass

    def account_currency(self):
        for b in (self.summary, self.account):
            if b.get("currency"): return str(b["currency"]).upper()
        return ""

    def account_kind(self):
        for b in (self.summary, self.account):
            v = str(b.get("type") or b.get("accountType") or "").lower()
            if "demo" in v or "contest" in v: return "demo"
            if "real" in v: return "real"
        return ""

    def trader_mode(self):
        return "paper" if self.dry_run else ("demo" if self.account_kind() == "demo" else "live")

    def positions_list(self):
        d = self.api("OpenedOrders") or []
        return d if isinstance(d, list) else []

    def ensure_credentials(self):
        self.creds = env_credentials(getattr(self.args, "env_file", None))
        if self.token or self.creds.get("complete"):
            return True
        if self.creds.get("MT5_TOKEN"):
            self.token = self.creds["MT5_TOKEN"]
            return True
        self.c.title("MT5 Setup")
        url = self.c.ask("gateway URL", default=default_base())
        user = self.c.ask("MT5 login")
        pw = self.c.ask("MT5 password", secret=True)
        srv = self.c.ask("broker server", required=False)
        host, port = ("", "") if srv else (self.c.ask("broker host"), self.c.ask("broker port", default="443"))
        creds = {"MT5_API_URL": url, "MT5_USER": user, "MT5_PASSWORD": pw, "MT5_SERVER": srv, "MT5_HOST": host, "MT5_PORT": port}
        self.base = url.rstrip("/")
        tok = connect_with_credentials(self.base, creds, self.args.timeout)
        if tok:
            self.token = tok
            save_env_file(os.path.join(os.getcwd(), ".env"), creds)
            self.creds = env_credentials()
            return True
        return False

    def do_connect(self, creds, announce=False):
        try:
            self.token = connect_with_credentials(self.base, creds, self.args.timeout)
            return self.token
        except ApiError as exc:
            if announce: self.c.err(str(exc))
            return None

    def symbol_catalog(self):
        if self._catalog is not None:
            return self._catalog
        try:
            data = self.api("SymbolParamsMany")
            if isinstance(data, list) and data:
                self._catalog = [{
                    "symbol": str(r.get("symbol") or "").strip(),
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
        self._catalog = [{"symbol": str(s), "category": "All"} for s in (self.api("SymbolList") or [])]
        return self._catalog

    def _bulk_get(self, path, symbols, param="symbols", extra=None, chunk=40):
        out, q = [], [list(symbols[i:i + chunk]) for i in range(0, len(symbols), max(1, chunk))]
        while q:
            part = q.pop(0)
            if not part: continue
            try:
                d = self.api(path, **{param: part, **(extra or {})})
                if isinstance(d, list): out.extend(x for x in d if isinstance(x, dict))
                elif isinstance(d, dict): out.append(d)
            except ApiError:
                if len(part) > 1:
                    m = len(part) // 2
                    q.insert(0, part[m:]); q.insert(0, part[:m])
        return out

    def trader_quotes(self, symbols):
        out = {}
        for r in self._bulk_get("MarketWatchMany", symbols, "symbols", chunk=40):
            if r.get("symbol"): out[str(r["symbol"]).upper()] = r
        miss = [s for s in symbols if s.upper() not in out]
        for r in (self._bulk_get("GetQuoteMany", miss, "symbols", chunk=40) if miss else []):
            if r.get("symbol") and str(r["symbol"]).upper() not in out:
                out[str(r["symbol"]).upper()] = r
        return out

    def trader_scan(self, cfg, held=(), events=()):
        now = utcnow()
        cat = self.symbol_catalog()
        meta = {c["symbol"].upper(): c for c in cat}
        mode = cfg.get("universe") or "all"
        syms = [c["symbol"] for c in cat if str(c.get("tradeMode") or "").lower() not in ("disabled", "closeonly")]
        if mode == "forex": syms = [s for s in syms if meta.get(s.upper(), {}).get("category") == "Forex"]
        elif mode == "held": syms = []
        for h in held:
            if h.upper() not in {x.upper() for x in syms}: syms.append(h.upper())
        syms = syms[:int(cfg.get("max_assets") or 60)]
        if not syms: return {}
        quotes = self.trader_quotes(syms)
        sessions = {str(r.get("symbol") or "").upper(): bool(r.get("active")) for r in self._bulk_get("IsTradeSessionMany", syms, "symbols", chunk=50)}
        ticks = {str(r.get("symbol") or "").upper(): r for r in self._bulk_get("TickValueWithSize", syms, "symbol", chunk=50)}
        days = max(2, int(cfg.get("lookback_days") or 5))
        extra = {"from": (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S"), "to": now.strftime("%Y-%m-%dT%H:%M:%S"), "timeFrame": int(cfg.get("timeframe") or 15), "timeoutSeconds": 30}
        bars = {str(r.get("symbol") or "").upper(): r["bars"] for r in self._bulk_get("PriceHistoryMany", syms, "symbol", extra=extra, chunk=int(cfg.get("chunk") or 20)) if isinstance(r.get("bars"), list)}
        for s in [x for x in syms if x.upper() not in bars][:25]:
            try:
                b = self.api("PriceHistory", symbol=s, **extra)
                if isinstance(b, list): bars[s.upper()] = b
            except ApiError: pass
        acct_ccy = self.account_currency()
        specs = {}
        for s in syms:
            k = s.upper()
            sp = trader_market_spec(k, meta.get(k), quotes.get(k), ticks.get(k), bars.get(k), sessions.get(k, True), account_currency=acct_ccy)
            if sp.get("ok"): sp["features"].update(news_features(events, k, now))
            specs[k] = sp
        return specs

    def trader_reconcile(self, book, now):
        recs = self._trader_journal if self._trader_journal is not None else trader_load_journal()
        self._trader_journal = recs
        live = {str(p.get("ticket")) for p in book}
        miss = [r for r in recs if r.get("r") is None and r.get("ticket") and str(r["ticket"]) not in live]
        if not miss: return []
        oldest = min(_f(r.get("opened_epoch")) or now for r in miss)
        try:
            data = self.api("OrderHistory", **{"from": datetime.fromtimestamp(max(0.0, oldest - 3600), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
                                               "to": datetime.fromtimestamp(now + 60, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")})
        except ApiError:
            return []
        orders = (data.get("orders") if isinstance(data, dict) else data) or []
        by_tkt = {str(o.get("ticket")): o for o in orders if isinstance(o, dict) and o.get("ticket")}
        closed = []
        for r in miss:
            o = by_tkt.get(str(r["ticket"]))
            if not o or _f(o.get("profit")) is None: continue
            r["profit"], r["exit_price"] = _f(o.get("profit")), _f(o.get("closePrice"))
            r["r"] = r["profit"] / (_f(r.get("risk_money")) or 1.0)
            r["exit_reason"] = str(o.get("closeComment") or "broker").lower()
            r["closed_epoch"], r["closed"] = now, utc_stamp()
            closed.append(r)
        if closed: trader_save_journal(recs)
        return closed

    def trader_cycle(self, cfg=None, state=None, mode="paper", use_decision_2=True, axiom_url=None):
        started, epoch = time.time(), time.time()
        cfg = cfg or trader_config(self.settings)
        paper = (mode == "paper")
        state = state if state is not None else (self._trader_state or trader_load_state())
        self._trader_state = state
        if self._trader_journal is None: self._trader_journal = trader_load_journal()
        self.refresh_account()
        account = dict(self.summary or {})

        book = trader_paper_positions(state) if paper else self.positions_list()
        closed_rec = []
        if paper and book:
            closed_rec, _ = trader_paper_step(state, self.trader_quotes([b["symbol"] for b in book]), cfg, now=epoch)
            for c in closed_rec:
                trader_update_journal_close(self._trader_journal, c)
            if closed_rec: trader_save_journal(self._trader_journal)
            book = trader_paper_positions(state)
        elif not paper:
            closed_rec = self.trader_reconcile(book, epoch)
            book = self.positions_list()

        src = self.settings.get("calendar_source") or "auto"
        events, _ = fetch_calendar(timeout=min(self.args.timeout, 12), source=src)
        enrich_calendar(events, build_currency_index([c["symbol"] for c in self.symbol_catalog()] or STATIC_SYMBOLS),
                        {str(p.get("symbol", "")).upper() for p in book}, self.account_currency())

        specs = self.trader_scan(cfg, held={str(p.get("symbol") or "").upper() for p in book}, events=events)
        plan, axiom_err = fetch_axiom_proposals(specs, book, axiom_url=axiom_url)

        today = datetime.fromtimestamp(epoch, timezone.utc).date()
        realised = sum(_f(r.get("profit")) or 0.0 for r in self._trader_journal if r.get("r") is not None and _f(r.get("closed_epoch")) and datetime.fromtimestamp(_f(r["closed_epoch"]), timezone.utc).date() == today)
        floating = sum(_f(p.get("profit")) or 0.0 for p in book)
        guarded = trader_plan_guard(plan, specs, book, account, cfg, day_pnl=realised + floating)

        approved, d2_logs = [], []
        for entry in guarded["entries"]:
            if not use_decision_2:
                approved.append(entry)
                continue
            feat = entry.get("features") or {}
            ctx = {"news_minutes": feat.get("news_minutes"), "news_score": feat.get("news_score"), "news_title": feat.get("news_title"),
                   "basket_risk": entry.get("baskets"), "open_symbols": sorted({str(p.get("symbol") or "").upper() for p in book})}
            d2 = gemini_decision_2(entry, ctx, model=cfg.get("model"))
            d2_logs.append({"symbol": entry["symbol"], "side": entry["side"], **d2})
            if d2["decision"] == "YES":
                if d2["size_multiplier"] < 0.999:
                    nl, _ = trader_position_size(entry["risk_money"] * d2["size_multiplier"], entry["levels"]["stop_distance"],
                                                 entry["spec"].get("unit_value"), entry["spec"].get("min_lots"), entry["spec"].get("max_lots"), entry["spec"].get("lots_step"))
                    if nl:
                        entry["lots"], entry["risk_money"] = nl, entry["risk_money"] * d2["size_multiplier"]
                approved.append(entry)
            else:
                guarded["rejections"].append({"symbol": entry["symbol"], "reason": "Decision 2 VETO: " + d2["reason"]})

        # Management
        for dec in guarded["management"]:
            act, tkt = dec["action"], dec["ticket"]
            if paper:
                for idx, it in enumerate(list(state["paper"]["open"])):
                    if str(it["ticket"]) == str(tkt):
                        if act in ("trail", "breakeven"): it["sl"] = dec["stop"]
                        elif act == "close":
                            q = self.trader_quotes([it["symbol"]]).get(it["symbol"], {})
                            px = (_f(q.get("bid")) if it["side"] == "buy" else _f(q.get("ask"))) or it["open_price"]
                            uv, risk = _f(it.get("unit_value")) or 0.0, _f(it.get("risk_money")) or 1.0
                            pnl = (px - it["open_price"]) * (1.0 if it["side"] == "buy" else -1.0) * uv * it["lots"]
                            c_rec = {"ticket": tkt, "symbol": it["symbol"], "side": it["side"], "lots": it["lots"],
                                     "open_price": it["open_price"], "exit_price": px, "profit": pnl, "risk_money": risk,
                                     "r": pnl / risk, "exit_reason": "axiom_close", "closed_epoch": epoch, "closed": utc_stamp(), "paper": True}
                            state["paper"]["open"].remove(it)
                            trader_update_journal_close(self._trader_journal, c_rec)
                            trader_save_journal(self._trader_journal)
                            closed_rec.append(c_rec)
            else:
                try:
                    if act == "close": self.api("OrderCloseSafe", ticket=tkt, lots=_f(dec["position"].get("lots")) or 0.0)
                    elif act in ("trail", "breakeven"): self.api("OrderModifySafe", ticket=tkt, stoploss=dec["stop"], takeprofit=_f(dec["position"].get("takeprofit")) or 0)
                except ApiError as exc:
                    guarded["warnings"].append("manage #{} failed: {}".format(tkt, exc))

        # Entries
        executed, free, reserve = [], _f(account.get("freeMargin")), float(cfg["min_free_margin_pct"]) / 100.0
        for entry in approved:
            if not paper and free is not None:
                try:
                    rm = _f(self.api("RequiredMargin", symbol=entry["symbol"], lots=entry["lots"], type=0 if entry["side"] == "buy" else 1))
                    if rm and rm > free * (1.0 - reserve):
                        guarded["rejections"].append({"symbol": entry["symbol"], "reason": "margin reserve"})
                        continue
                    if rm: free -= rm
                except ApiError: pass
            if paper:
                state["paper"]["seq"] += 1
                tkt = "P{:06d}".format(state["paper"]["seq"])
                state["paper"]["open"].append({
                    "ticket": tkt, "symbol": entry["symbol"], "side": entry["side"], "lots": entry["lots"],
                    "open_price": entry["levels"]["entry"], "sl": entry["levels"]["stop"], "tp": entry["levels"]["target"],
                    "opened_epoch": epoch, "risk_money": entry["risk_money"], "unit_value": entry["spec"]["unit_value"],
                    "digits": entry["spec"]["digits"], "profit": 0.0,
                })
                self._trader_journal.append({"ticket": tkt, "symbol": entry["symbol"], "side": entry["side"], "lots": entry["lots"],
                                             "open_price": entry["levels"]["entry"], "opened_epoch": epoch, "risk_money": entry["risk_money"],
                                             "confidence": entry["confidence"], "edge": entry["edge"], "r": None, "paper": True})
                trader_save_journal(self._trader_journal)
                trader_feed_add(state, "open", "PAPER {} {} {} lots".format(entry["side"].upper(), entry["symbol"], entry["lots"]), entry["symbol"], tkt, epoch)
                executed.append({"symbol": entry["symbol"], "ticket": tkt, "ok": True, "paper": True})
            else:
                try:
                    res = self.api("OrderSendSafe", symbol=entry["symbol"], operation=OPERATION_NAMES[(entry["side"], "market")],
                                   volume=entry["lots"], stoploss=entry["levels"]["stop"], takeprofit=entry["levels"]["target"], comment="axiom-d2")
                    tkt = res.get("ticket") if isinstance(res, dict) else None
                    self._trader_journal.append({"ticket": tkt, "symbol": entry["symbol"], "side": entry["side"], "lots": entry["lots"],
                                                 "open_price": entry["levels"]["entry"], "opened_epoch": epoch, "risk_money": entry["risk_money"],
                                                 "confidence": entry["confidence"], "edge": entry["edge"], "r": None, "paper": False})
                    trader_save_journal(self._trader_journal)
                    trader_feed_add(state, "open", "LIVE {} {} {} lots".format(entry["side"].upper(), entry["symbol"], entry["lots"]), entry["symbol"], tkt, epoch)
                    executed.append({"symbol": entry["symbol"], "ticket": tkt, "ok": True, "paper": False})
                except ApiError as exc:
                    executed.append({"symbol": entry["symbol"], "ok": False, "error": str(exc)})

        # Live/Demo 24h max hold + missing SL + weekend enforcement
        enforced = trader_enforce_live(self.api, self.positions_list(), specs, cfg, now=epoch) if not paper else []
        state["cycles"] = int(state.get("cycles") or 0) + 1
        tf_sec = max(60.0, float(cfg.get("timeframe") or 15) * 60.0)
        wait = _clamp(((math.floor(epoch / tf_sec) + 1) * tf_sec + 4.0) - epoch, float(cfg.get("min_interval") or 5.0), float(cfg.get("interval") or 900.0))
        state["last_cycle"] = {"at": utc_stamp(), "mode": mode, "read": plan.get("market_read", ""), "entries": len(executed), "closed": len(closed_rec)}
        trader_save_state(state)
        return {"market_read": plan.get("market_read", ""), "axiom_error": axiom_err, "entries": executed, "decision2": d2_logs,
                "rejections": guarded["rejections"], "closed": closed_rec, "enforced": enforced, "wait": wait, "duration": round(time.time() - started, 2)}

    def trader_run_loop(self, cfg, cycles=None, mode="paper", use_decision_2=True, axiom_url=None, print_report=True):
        idx = 0
        while cycles is None or idx < cycles:
            if trader_halt_requested():
                if print_report: self.c.warn("Halted via " + TRADER_HALT_FILE)
                break
            idx += 1
            rep = self.trader_cycle(cfg, mode=mode, use_decision_2=use_decision_2, axiom_url=axiom_url)
            if print_report:
                self.c.title("AxiomEdge + Decision 2 Cycle {}".format(idx), "{} | {:.2f}s".format(mode.upper(), rep["duration"]))
                print("  " + (rep["market_read"] or "-"))
                for d in rep["decision2"]: print("  Decision 2: {} {} -> {} ({})".format(d["symbol"], d["side"].upper(), d["decision"], d["reason"]))
                for e in rep["entries"]: print("  Executed: {}".format(e))
                for r in rep["rejections"]: print("  Rejected: {} ({})".format(r["symbol"], r["reason"]))
                for x in rep["enforced"]: print("  Enforced: {}".format(x))
            if cycles is not None and idx >= cycles: break
            end = time.time() + rep["wait"]
            while time.time() < end:
                if trader_halt_requested() or (sys.stdin and sys.stdin.isatty() and self.c.read_key(0.5)): return
                time.sleep(0.5)

    def trader_watch_loop(self, once=False, duration=None):
        end = time.time() + duration if duration else None
        while True:
            st = trader_load_state()
            self.c.clear()
            self.c.title("AxiomEdge + Decision 2 Monitor", utc_stamp())
            print("  Cycles: {}   Halted: {}".format(st.get("cycles"), "YES" if trader_halt_requested() else "NO"))
            print("  Last read: {}".format((st.get("last_cycle") or {}).get("read") or "-"))
            for f in (st.get("feed") or [])[-10:]:
                print("   {} [{}] {}".format(f.get("at"), f.get("kind"), f.get("text")))
            if once or (end and time.time() >= end): break
            time.sleep(2.0)

    def run(self):
        if not self.ensure_credentials(): return 1
        try:
            while True:
                self.refresh_account()
                c = self.c.menu("MT5 CLI + AxiomEdge + Decision 2 [{}]".format(self.trader_mode().upper()), [
                    ("1", "Account"), ("2", "Positions"), ("3", "Quote"), ("4", "Order history"),
                    ("5", "Toggle paper mode (now {})".format("ON" if self.dry_run else "OFF")),
                    ("6", "AxiomEdge + Decision 2 Trader"), ("0", "Exit"),
                ])
                if c == "0": break
                try:
                    if c == "1": print(json.dumps(self.summary, indent=2)); self.c.pause()
                    elif c == "2": cmd_positions(argparse.Namespace(base_url=self.base, id=self.token, json=False, sort=None, ascending=False, timeout=self.args.timeout)); self.c.pause()
                    elif c == "3": cmd_quote(argparse.Namespace(base_url=self.base, id=self.token, json=False, symbols=self.c.ask("symbols").upper().split(), timeout=self.args.timeout)); self.c.pause()
                    elif c == "4": cmd_history(argparse.Namespace(base_url=self.base, id=self.token, json=False, frm=None, to=None, days=14, sort=None, ascending=False, filter=None, timeout=self.args.timeout)); self.c.pause()
                    elif c == "5": self.dry_run = not self.dry_run; self.settings["dry_run"] = self.dry_run; save_settings(self.settings)
                    elif c == "6":
                        cfg = trader_config(self.settings)
                        mode = self.trader_mode()
                        sub = self.c.menu("Trader", [("1", "Run 1 cycle"), ("2", "Run continuously"), ("3", "Watch"), ("4", "Halt"), ("5", "Resume"), ("0", "Back")])
                        if sub == "1": self.trader_run_loop(cfg, cycles=1, mode=mode); self.c.pause()
                        elif sub == "2": self.trader_run_loop(cfg, cycles=None, mode=mode); self.c.pause()
                        elif sub == "3": self.trader_watch_loop()
                        elif sub == "4": trader_halt()
                        elif sub == "5": trader_resume()
                except (Back, KeyboardInterrupt): pass
        except (Quit, KeyboardInterrupt):
            pass
        finally:
            if self.token and self.settings.get("release_on_exit", True):
                try: self.api("Disconnect", timeout=5); clear_session()
                except ApiError: pass
        return 0


def cmd_trader(args):
    console = Console()
    app = App(console, args)
    if args.halt: trader_halt("cli --halt"); console.warn("Halted"); return 0
    if args.resume: trader_resume(); console.ok("Resumed"); return 0
    if args.reset:
        for p in (TRADER_STATE_FILE, TRADER_JOURNAL_FILE):
            if os.path.exists(p): os.remove(p)
        console.ok("Reset complete"); return 0
    if args.watch: app.trader_watch_loop(once=args.once, duration=args.duration); return 0
    if args.status or args.journal:
        jn = trader_load_journal()
        print(json.dumps({"state": trader_load_state(), "journal_count": len(jn), "recent": jn[-args.limit:]}, indent=2, default=str))
        return 0
    if not app.ensure_credentials() or (not app.token and not app.do_connect(app.creds, announce=not args.json)): return 1
    app.refresh_account()
    mode = "live" if args.live else ("demo" if args.demo else "paper")
    if mode in ("live", "demo"): app.dry_run = False
    if mode == "live" and not args.yes and input("Type LIVE to send real-money orders: ").strip().upper() != "LIVE": return 1
    if not args.no_ai and not gemini_decision_2_config().get("key"):
        console.warn("AI_API_KEY missing: Gemini Decision 2 runs fail-closed and will VETO all entries (pass --no-ai for pure ML).")
    overrides = {k: getattr(args, a, None) for k, a in (("risk_pct", "risk"), ("max_positions", "max_positions"), ("timeframe", "timeframe"), ("interval", "interval"), ("max_assets", "max_assets"), ("model", "model")) if getattr(args, a, None) is not None}
    app.trader_run_loop(trader_config(app.settings, overrides), cycles=(1 if args.once else args.cycles), mode=mode, use_decision_2=not args.no_ai, axiom_url=args.axiom_url, print_report=not args.json)
    return 0


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url"); common.add_argument("--id"); common.add_argument("--json", action="store_true")
    common.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT); common.add_argument("--env-file")
    parser = argparse.ArgumentParser(prog="mt5_cli.py", description="MT5 CLI + AxiomEdge + Gemini Decision 2")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("connect", parents=[common])
    p.add_argument("--user"); p.add_argument("--password"); p.add_argument("--server"); p.add_argument("--host"); p.add_argument("--port", type=int, default=443)
    p.add_argument("--token"); p.add_argument("--otp"); p.add_argument("--timeout-seconds", type=int, dest="timeout_seconds")
    p.add_argument("--retries", type=int, default=3); p.add_argument("--no-save", action="store_true")
    p.add_argument("--ai-key", dest="ai_key"); p.add_argument("--ai-model", dest="ai_model"); p.add_argument("--ai-base-url", dest="ai_base_url")
    p.add_argument("--ai-team", dest="ai_team"); p.add_argument("--decision-model", dest="decision_model"); p.set_defaults(func=cmd_connect)

    for n, fn in (("whoami", cmd_whoami), ("disconnect", cmd_disconnect), ("status", cmd_status), ("check", cmd_check), ("subscribed", cmd_subscribed), ("time", cmd_time), ("ping", cmd_ping), ("version", cmd_version)):
        sub.add_parser(n, parents=[common]).set_defaults(func=fn)

    p = sub.add_parser("account", parents=[common]); p.add_argument("--details", action="store_true"); p.set_defaults(func=cmd_account)
    p = sub.add_parser("symbols", parents=[common]); p.add_argument("--filter"); p.add_argument("--limit", type=int); p.set_defaults(func=cmd_symbols)
    p = sub.add_parser("quote", parents=[common]); p.add_argument("symbols", nargs="+"); p.set_defaults(func=cmd_quote)
    p = sub.add_parser("marketwatch", parents=[common]); p.add_argument("symbols", nargs="+"); p.set_defaults(func=cmd_marketwatch)
    p = sub.add_parser("params", parents=[common]); p.add_argument("symbol"); p.set_defaults(func=cmd_params)
    p = sub.add_parser("sessions", parents=[common]); p.add_argument("symbols", nargs="+"); p.set_defaults(func=cmd_sessions)
    p = sub.add_parser("margin", parents=[common]); p.add_argument("symbol"); p.add_argument("lots", type=float); p.add_argument("--type", type=int, default=0); p.add_argument("--price", type=float); p.set_defaults(func=cmd_margin)
    p = sub.add_parser("positions", parents=[common]); p.add_argument("--sort", type=int); p.add_argument("--ascending", action="store_true"); p.set_defaults(func=cmd_positions)
    p = sub.add_parser("position", parents=[common]); p.add_argument("ticket", type=int); p.set_defaults(func=cmd_position)
    p = sub.add_parser("order", parents=[common]); p.add_argument("symbol"); p.add_argument("volume", type=float); p.add_argument("--side", required=True, choices=SIDES); p.add_argument("--type", default="market", choices=ORDER_TYPES); p.add_argument("--price", type=float); p.add_argument("--sl", type=float); p.add_argument("--tp", type=float); p.add_argument("--slippage", type=int); p.add_argument("--comment"); p.add_argument("--stop-limit-price", type=float, dest="stop_limit_price"); p.add_argument("--expiration"); p.add_argument("--expiration-type", type=int, dest="expiration_type"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(func=cmd_order)
    p = sub.add_parser("close", parents=[common]); p.add_argument("ticket", type=int); p.add_argument("--lots", type=float); p.add_argument("--price", type=float); p.add_argument("--slippage", type=int); p.add_argument("--comment"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(func=cmd_close)
    p = sub.add_parser("modify", parents=[common]); p.add_argument("ticket", type=int); p.add_argument("--sl", type=float, default=0.0); p.add_argument("--tp", type=float, default=0.0); p.add_argument("--price", type=float); p.set_defaults(func=cmd_modify)
    p = sub.add_parser("history", parents=[common]); p.add_argument("--from", dest="frm"); p.add_argument("--to"); p.add_argument("--days", type=float, default=7); p.add_argument("--sort", type=int); p.add_argument("--ascending", action="store_true"); p.add_argument("--filter", nargs="*"); p.set_defaults(func=cmd_history)
    p = sub.add_parser("subscribe", parents=[common]); p.add_argument("symbols", nargs="+"); p.add_argument("--interval", type=int); p.set_defaults(func=cmd_subscribe)
    p = sub.add_parser("unsubscribe", parents=[common]); p.add_argument("symbols", nargs="*"); p.add_argument("--all", action="store_true"); p.set_defaults(func=cmd_unsubscribe)
    p = sub.add_parser("stream", parents=[common]); p.add_argument("symbols", nargs="*"); p.add_argument("--duration", type=float); p.add_argument("--interval", type=int); p.set_defaults(func=cmd_stream)
    p = sub.add_parser("profit", parents=[common]); p.add_argument("--duration", type=float); p.set_defaults(func=cmd_profit)
    p = sub.add_parser("ticks", parents=[common]); p.add_argument("symbol"); p.add_argument("--date", required=True); p.add_argument("--duration", type=float, default=30); p.set_defaults(func=cmd_ticks)
    p = sub.add_parser("ws", parents=[common]); p.add_argument("path"); p.add_argument("--duration", type=float); p.set_defaults(func=cmd_ws)
    p = sub.add_parser("search", parents=[common]); p.add_argument("company"); p.set_defaults(func=cmd_search)
    p = sub.add_parser("price-history", parents=[common]); p.add_argument("symbol"); p.add_argument("--timeframe", type=int, default=240); p.add_argument("--today", action="store_true"); p.add_argument("--month"); p.add_argument("--day", type=int); p.add_argument("--history", action="store_true"); p.add_argument("--from", dest="frm"); p.add_argument("--to"); p.set_defaults(func=cmd_price_history)
    p = sub.add_parser("stats", parents=[common]); p.add_argument("--from", dest="frm"); p.set_defaults(func=cmd_stats)
    p = sub.add_parser("raw", parents=[common]); p.add_argument("path"); p.add_argument("params", nargs="*"); p.add_argument("--no-id", action="store_false", dest="need_id"); p.set_defaults(func=cmd_raw)
    p = sub.add_parser("calendar", parents=[common]); p.add_argument("--days", type=int, default=1); p.add_argument("--source", choices=list(CALENDAR_SOURCES)); p.set_defaults(func=cmd_calendar)
    p = sub.add_parser("ai", parents=[common]); p.add_argument("prompt", nargs="*"); p.add_argument("--model"); p.set_defaults(func=cmd_ai)

    p = sub.add_parser("trader", parents=[common], help="AxiomEdge Decision 1 + Gemini Decision 2 trader")
    p.add_argument("--cycles", type=int); p.add_argument("--once", action="store_true")
    p.add_argument("--interval", type=float); p.add_argument("--timeframe", type=int)
    p.add_argument("--risk", type=float); p.add_argument("--max-positions", dest="max_positions", type=int); p.add_argument("--max-assets", dest="max_assets", type=int)
    p.add_argument("--demo", action="store_true"); p.add_argument("--live", action="store_true"); p.add_argument("--yes", action="store_true")
    p.add_argument("--no-ai", dest="no_ai", action="store_true", help="Pure AxiomEdge ML without Decision 2")
    p.add_argument("--model"); p.add_argument("--axiom-url", dest="axiom_url")
    p.add_argument("--halt", action="store_true"); p.add_argument("--resume", action="store_true")
    p.add_argument("--status", action="store_true"); p.add_argument("--journal", action="store_true")
    p.add_argument("--limit", type=int, default=25); p.add_argument("--reset", action="store_true")
    p.add_argument("--watch", action="store_true"); p.add_argument("--duration", type=float); p.set_defaults(func=cmd_trader)

    sub.add_parser("menu", parents=[common]).set_defaults(func=lambda a: App(Console(), a).run())
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    env_arg = next((argv[i + 1] for i, x in enumerate(argv) if x == "--env-file" and i + 1 < len(argv)), None)
    load_all_env_files(env_arg)
    parser = build_parser()
    args = parser.parse_args(argv if argv else ["menu"])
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
