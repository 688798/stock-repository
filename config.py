from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "database" / "stock_prediction.db"
MODEL_DIR = BASE_DIR / "deep_models" / "saved"
LOG_DIR = BASE_DIR / "logs"

SECRET_KEY = "stock-prediction-dev-key"
DEFAULT_WINDOW_SIZE = 30
DEFAULT_PREDICT_DAYS = 30
DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 64
FEATURE_COLUMNS = [
    "open_price",
    "close_price",
    "high_price",
    "low_price",
    "volume",
    "amount",
    "pct_change",
    "ma5",
    "ma10",
    "ma20",
    "rsi",
    "macd",
    "macd_signal",
    "macd_hist",
    "volume_ma5",
    "return_rate",
    "log_return",
    "price_range",
    "body_ratio",
    "upper_shadow",
    "lower_shadow",
    "close_ma5_ratio",
    "close_ma10_ratio",
    "close_ma20_ratio",
    "volume_ratio",
    "volatility5",
    "volatility10",
    "momentum3",
    "momentum5",
    "momentum10",
    "bollinger_position",
    "atr14",
    "stoch_k",
    "stoch_d",
]


def ensure_dirs() -> None:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
