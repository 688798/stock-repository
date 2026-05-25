import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("trade_date").copy()
    open_price = df["open_price"].astype(float)
    close = df["close_price"].astype(float)
    high = df["high_price"].astype(float)
    low = df["low_price"].astype(float)
    volume = df["volume"].astype(float)

    df["ma5"] = close.rolling(5, min_periods=1).mean()
    df["ma10"] = close.rolling(10, min_periods=1).mean()
    df["ma20"] = close.rolling(20, min_periods=1).mean()
    df["volume_ma5"] = volume.rolling(5, min_periods=1).mean()
    df["return_rate"] = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    prev_close = close.shift(1)
    safe_close = close.replace(0, np.nan)
    safe_open = open_price.replace(0, np.nan)
    safe_ma5 = df["ma5"].replace(0, np.nan)
    safe_ma10 = df["ma10"].replace(0, np.nan)
    safe_ma20 = df["ma20"].replace(0, np.nan)
    safe_volume_ma5 = df["volume_ma5"].replace(0, np.nan)

    df["log_return"] = np.log(safe_close / prev_close.replace(0, np.nan))
    df["price_range"] = (high - low) / safe_close
    df["body_ratio"] = (close - open_price) / safe_open
    df["upper_shadow"] = (high - np.maximum(open_price, close)) / safe_close
    df["lower_shadow"] = (np.minimum(open_price, close) - low) / safe_close
    df["close_ma5_ratio"] = close / safe_ma5 - 1
    df["close_ma10_ratio"] = close / safe_ma10 - 1
    df["close_ma20_ratio"] = close / safe_ma20 - 1
    df["volume_ratio"] = volume / safe_volume_ma5 - 1
    df["volatility5"] = df["return_rate"].rolling(5, min_periods=2).std()
    df["volatility10"] = df["return_rate"].rolling(10, min_periods=2).std()
    df["momentum3"] = close / close.shift(3).replace(0, np.nan) - 1
    df["momentum5"] = close / close.shift(5).replace(0, np.nan) - 1
    df["momentum10"] = close / close.shift(10).replace(0, np.nan) - 1

    rolling_mean = close.rolling(20, min_periods=5).mean()
    rolling_std = close.rolling(20, min_periods=5).std()
    upper_band = rolling_mean + 2 * rolling_std
    lower_band = rolling_mean - 2 * rolling_std
    df["bollinger_position"] = (close - lower_band) / (upper_band - lower_band).replace(0, np.nan)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = true_range.rolling(14, min_periods=1).mean() / safe_close

    lowest_low = low.rolling(14, min_periods=1).min()
    highest_high = high.rolling(14, min_periods=1).max()
    df["stoch_k"] = (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    df["stoch_d"] = df["stoch_k"].rolling(3, min_periods=1).mean()
    return df.fillna(0)
