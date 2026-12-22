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
