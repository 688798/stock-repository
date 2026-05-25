CREATE TABLE IF NOT EXISTS stock_info (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_code TEXT NOT NULL UNIQUE,
    stock_name TEXT,
    market TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'user')),
    display_name TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS stock_daily (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open_price REAL,
    close_price REAL,
    high_price REAL,
    low_price REAL,
    volume INTEGER,
    amount REAL,
    pct_change REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(stock_code, trade_date)
);

CREATE INDEX IF NOT EXISTS idx_stock_daily_code ON stock_daily(stock_code);
CREATE INDEX IF NOT EXISTS idx_stock_daily_date ON stock_daily(trade_date);

CREATE TABLE IF NOT EXISTS stock_indicator (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_code TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    ma5 REAL,
    ma10 REAL,
    ma20 REAL,
    rsi REAL,
    macd REAL,
    macd_signal REAL,
    macd_hist REAL,
    volume_ma5 REAL,
    return_rate REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(stock_code, trade_date)
);

CREATE TABLE IF NOT EXISTS model_train_record (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    stock_code TEXT NOT NULL,
    window_size INTEGER NOT NULL,
    predict_days INTEGER NOT NULL,
    train_start_date TEXT,
    train_end_date TEXT,
    data_start_date TEXT,
    data_end_date TEXT,
    reference_latest_date TEXT,
    feature_columns TEXT,
    model_path TEXT,
    scaler_path TEXT,
    train_loss REAL,
    val_loss REAL,
    train_status TEXT NOT NULL DEFAULT 'finished',
    created_by INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_eval_result (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    train_record_id INTEGER NOT NULL,
    accuracy REAL,
    precision_score REAL,
    recall_score REAL,
    f1_score REAL,
    auc_score REAL,
    confusion_matrix TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(train_record_id) REFERENCES model_train_record(id)
);

CREATE TABLE IF NOT EXISTS prediction_record (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_code TEXT NOT NULL,
    stock_name TEXT,
    model_name TEXT NOT NULL,
    train_record_id INTEGER,
    window_size INTEGER NOT NULL,
    predict_days INTEGER NOT NULL,
    up_probability REAL,
    down_probability REAL,
    predict_label INTEGER,
    predict_result TEXT,
    latest_trade_date TEXT,
    predict_start_date TEXT,
    predict_end_date TEXT,
    reference_window_start_date TEXT,
    reference_window_end_date TEXT,
    model_data_start_date TEXT,
    model_data_end_date TEXT,
    model_reference_latest_date TEXT,
    user_id INTEGER,
    compare_status TEXT,
    actual_start_date TEXT,
    actual_end_date TEXT,
    actual_base_close REAL,
    actual_latest_close REAL,
    actual_change_pct REAL,
    actual_trading_days INTEGER,
    actual_label INTEGER,
    actual_result TEXT,
    is_correct INTEGER,
    actual_summary TEXT,
    compared_at TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(train_record_id) REFERENCES model_train_record(id),
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS system_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    log_type TEXT NOT NULL,
    log_level TEXT NOT NULL DEFAULT 'INFO',
    log_content TEXT NOT NULL,
    related_stock_code TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
