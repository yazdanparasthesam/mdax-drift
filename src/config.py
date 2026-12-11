"""Global configuration for MDAX Drift — German disclosure-lag strategy."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW   = ROOT / "data" / "raw"
DATA_PROC  = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS    = ROOT / "reports"
STORAGE    = ROOT / "storage"

for p in (DATA_RAW, DATA_PROC, MODELS_DIR, REPORTS, STORAGE):
    p.mkdir(parents=True, exist_ok=True)

# Universe config
UNIVERSE_FILE = ROOT / "src" / "data" / "universe.yaml"
START_DATE    = "2000-01-01"      # deep history for German market backtest
HOLD_DAYS     = 40                # 40 trading days ≈ 8 weeks to capture drift

# Prediction target: forward return over HOLD_DAYS beats MDAX benchmark AND is positive
TARGET_BEAT_BENCHMARK = True      # relative return filter
TARGET_ABS_POSITIVE    = True      # must also be up in absolute terms

# Feature / training
SCALE_NUMERIC = True
TEST_START  = "2023-01-01"        # out-of-sample 2023-present (bull + 2022 bear)
VAL_START   = "2020-01-01"        # validation 2020-2022
# Train is everything before VAL_START

# Model hyperparameters (defaults; Optuna overrides)
XGB_N_EST     = 200
RF_N_EST      = 200
MLP_HIDDEN    = (128, 64, 32)

# Trading simulation
INIT_CAPITAL      = 100_000.0      # EUR
COMMISSION_BPS    = 20             # 0.20% per side
SLIPPAGE_BPS      = 5              # 0.05%
MAX_POSITIONS     = 6              # fewer concurrent positions for event-driven
RISK_FRACTION     = 0.20           # Kelly cap per position
STOP_LOSS_FRAC    = -0.08          # -8% hard stop
TAKE_PROFIT_FRAC  = 0.18           # +18% take profit
TRAILING_STOP     = True
TRAILING_LOCK_AT  = 0.05           # lock after +5%
TRAILING_PULLBACK = 0.03           # 3% off peak
HARD_TIME_EXIT_DAYS = HOLD_DAYS    # exit at the 40-day drift window

# Risk regime (use VDAX-NEW — German VIX equivalent)
VDAX_HIGH_Q = 0.85                 # avoid entries during extreme panic

# News / disclosure lags
NEWS_EN_WINDOW_HOURS = 24          # English coverage window for "german_only" flag
DRIFT_EVENT_WINDOW_DAYS = 5        # signal fresh for 5 trading days post-disclosure

# Germany-specific transaction costs (XETRA)
# XETRA has no stamp duty (unlike LSE / Paris FTT), but Börse Stuttgart / Frankfurt floor fees
XETRA_BPS_EXCHANGE = 0.5           # exchange fee ~0.005% on turnover
# Broker + spread + taxes:
PROFIT_TAX_RATE = 0.26375          # Abgeltungsteuer 25% + Solidaritätszuschlag 5.5% + Kirchensteuer optional
INCLUDE_TAX_IN_SIM = False         # model as pre-tax for simplicity; document in report

# Telegram
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID   = ""

# Benchmark: MDAX index
BENCHMARK_TICKER = "^MDAXI"        # MDAX Performance Index on Yahoo Finance
HEDGE_TICKER     = "^GDAXI"        # DAX for long-short hedging
