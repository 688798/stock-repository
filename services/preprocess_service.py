from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import FEATURE_COLUMNS
from services.data_fetch_service import get_daily_dataframe
from services.feature_service import compute_indicators


def load_feature_dataframe(
    stock_code: str,
    start_date: str | None = None,
    end_date: str | None = None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    df = get_daily_dataframe(stock_code, start_date, end_date)
    if df.empty:
        raise ValueError("数据库中没有该股票行情数据，请先采集数据")
    df = compute_indicators(df)
    columns = feature_columns or FEATURE_COLUMNS
    for col in columns:
        if col not in df.columns:
            df[col] = 0
    df[columns] = df[columns].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
    return df


def build_dataset(
    stock_code: str,
    window_size: int,
    predict_days: int,
    start_date: str | None = None,
    end_date: str | None = None,
):
    df = load_feature_dataframe(stock_code, start_date, end_date)
    min_rows = window_size + predict_days + 60
    if len(df) < min_rows:
        raise ValueError(f"历史数据不足，至少需要 {min_rows} 个交易日数据")

    y_values: list[int] = []
    dates: list[str] = []
    close = df["close_price"].astype(float).values
    trade_dates = df["trade_date"].astype(str).values
    trade_datetimes = pd.to_datetime(df["trade_date"]).values
    end_indices: list[int] = []

    for end_idx in range(window_size - 1, len(df) - 1):
        target_date = pd.Timestamp(trade_dates[end_idx]) + pd.Timedelta(days=int(predict_days))
        if np.datetime64(target_date) > trade_datetimes[-1]:
            continue
        future_idx = int(np.searchsorted(trade_datetimes, np.datetime64(target_date), side="right") - 1)
        if future_idx <= end_idx:
            continue
        label = 1 if close[future_idx] > close[end_idx] else 0
        y_values.append(label)
        dates.append(trade_dates[end_idx])
        end_indices.append(end_idx)
    if not y_values:
        raise ValueError("可用样本不足，无法按自然日期预测周期生成训练标签")

    feature_values = df[FEATURE_COLUMNS].astype(float).values
    train_end = max(1, int(len(y_values) * 0.7))
    last_train_row = min(len(df) - 1, end_indices[train_end - 1])
    scaler = StandardScaler()
    scaler.fit(feature_values[: last_train_row + 1])
    scaled = scaler.transform(feature_values)

    x_values: list[np.ndarray] = []
    for end_idx in end_indices:
        start_idx = end_idx - window_size + 1
        x_values.append(scaled[start_idx : end_idx + 1])

    return np.asarray(x_values, dtype=np.float32), np.asarray(y_values, dtype=np.int64), dates, scaler, df


def split_dataset(x_values, y_values):
    total = len(x_values)
    train_end = int(total * 0.7)
    val_end = int(total * 0.85)
    return (
        x_values[:train_end],
        y_values[:train_end],
        x_values[train_end:val_end],
        y_values[train_end:val_end],
        x_values[val_end:],
        y_values[val_end:],
    )
