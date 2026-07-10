from __future__ import annotations

import numpy as np
import pandas as pd


def add_moving_averages(df: pd.DataFrame, windows: tuple[int, ...] = (5, 10, 20, 60)) -> pd.DataFrame:
    data = df.copy()
    for window in windows:
        data[f"ma{window}"] = data["close"].rolling(window).mean()
    return data


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    data = df.copy()
    delta = data["close"].diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi"] = 100 - (100 / (1 + rs))
    return data


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    data = df.copy()
    ema_fast = data["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = data["close"].ewm(span=slow, adjust=False).mean()
    data["macd_diff"] = ema_fast - ema_slow
    data["macd_dea"] = data["macd_diff"].ewm(span=signal, adjust=False).mean()
    data["macd"] = 2 * (data["macd_diff"] - data["macd_dea"])
    return data


def add_bollinger(df: pd.DataFrame, period: int = 20, width: float = 2.0) -> pd.DataFrame:
    data = df.copy()
    mid = data["close"].rolling(period).mean()
    std = data["close"].rolling(period).std()
    data["boll_mid"] = mid
    data["boll_upper"] = mid + width * std
    data["boll_lower"] = mid - width * std
    return data


def add_kdj(df: pd.DataFrame, period: int = 9) -> pd.DataFrame:
    data = df.copy()
    low_min = data["low"].rolling(period).min()
    high_max = data["high"].rolling(period).max()
    rsv = (data["close"] - low_min) / (high_max - low_min).replace(0, np.nan) * 100
    data["kdj_k"] = rsv.ewm(com=2, adjust=False).mean()
    data["kdj_d"] = data["kdj_k"].ewm(com=2, adjust=False).mean()
    data["kdj_j"] = 3 * data["kdj_k"] - 2 * data["kdj_d"]
    return data


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    data = add_moving_averages(df)
    data = add_rsi(data)
    data = add_macd(data)
    data = add_bollinger(data)
    data = add_kdj(data)
    return data
