from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data_provider import AStockDataProvider
from .indicators import add_all_indicators


@dataclass
class SixStepParams:
    min_pct_chg: float = 3.0
    max_pct_chg: float = 5.0
    lookback_days: int = 30
    limit_up_pct: float = 9.5
    max_market_value_billion: float = 200.0
    min_volume_ratio: float = 1.0
    min_turnover: float = 5.0
    max_turnover: float = 10.0
    require_intraday_strength: bool = True


def screen_six_step(
    provider: AStockDataProvider,
    params: SixStepParams,
    max_candidates: int = 150,
) -> pd.DataFrame:
    snapshot = provider.fetch_market_snapshot(limit=5000)
    if snapshot.empty:
        return pd.DataFrame()

    base = snapshot[
        snapshot["pct_chg"].between(params.min_pct_chg, params.max_pct_chg)
        & (snapshot["total_market_value_billion"] < params.max_market_value_billion)
        & (snapshot["volume_ratio"] > params.min_volume_ratio)
        & snapshot["turnover_rate"].between(params.min_turnover, params.max_turnover)
    ].copy()

    if base.empty:
        return pd.DataFrame()

    base = base.sort_values(["pct_chg", "volume_ratio"], ascending=False).head(max_candidates)
    passed_rows: list[dict] = []
    end = pd.Timestamp.today().date()
    start = (pd.Timestamp.today() - pd.Timedelta(days=params.lookback_days * 2)).date()

    for row in base.itertuples(index=False):
        bars = provider.fetch_daily_bars(row.code, start, end).tail(params.lookback_days)
        has_limit_up = bool((bars["pct_chg"] >= params.limit_up_pct).any()) if not bars.empty else False
        if not has_limit_up:
            continue

        intraday = provider.intraday_strength(row.code)
        if params.require_intraday_strength and not intraday.passed:
            continue

        passed_rows.append(
            {
                "代码": row.code,
                "名称": row.name,
                "最新价": row.close,
                "涨幅%": row.pct_chg,
                "量比": row.volume_ratio,
                "换手率%": row.turnover_rate,
                "总市值(亿元)": round(row.total_market_value_billion, 2),
                "流通市值(亿元)": round(row.float_market_value_billion, 2),
                "30日内涨停": "是" if has_limit_up else "否",
                "分时强度": "通过" if intraday.passed else "未通过",
                "均线上方占比": round(intraday.above_vwap_ratio * 100, 1),
                "14:30后新高": "是" if intraday.high_after_1430 else "否",
                "回踩支撑": "是" if intraday.support_held else "否",
            }
        )

    return pd.DataFrame(passed_rows)


def prepare_yang_signal(
    bars: pd.DataFrame,
    params: SixStepParams,
    market_value_billion: float | None = None,
) -> pd.Series:
    data = bars.copy()
    volume_ma = data["volume"].rolling(5).mean()
    volume_ratio = data["volume"] / volume_ma.replace(0, np.nan)
    recent_limit = data["pct_chg"].rolling(params.lookback_days).max() >= params.limit_up_pct
    market_ok = True if market_value_billion is None else market_value_billion < params.max_market_value_billion
    signal = (
        data["pct_chg"].between(params.min_pct_chg, params.max_pct_chg)
        & recent_limit.fillna(False)
        & (volume_ratio > params.min_volume_ratio)
        & data["turnover_rate"].between(params.min_turnover, params.max_turnover)
        & market_ok
    )
    return signal.fillna(False)


def build_strategy_signal(name: str, bars: pd.DataFrame, params: dict | None = None) -> pd.Series:
    params = params or {}
    data = add_all_indicators(bars)

    if name == "杨永兴尾盘六步筛选法":
        six_params = params.get("six_step_params", SixStepParams())
        return prepare_yang_signal(data, six_params, params.get("market_value_billion"))

    if name == "MA均线金叉":
        fast = int(params.get("fast", 5))
        slow = int(params.get("slow", 20))
        fast_ma = data["close"].rolling(fast).mean()
        slow_ma = data["close"].rolling(slow).mean()
        return ((fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))).fillna(False)

    if name == "RSI超卖反弹":
        lower = float(params.get("lower", 30))
        return ((data["rsi"] > lower) & (data["rsi"].shift(1) <= lower)).fillna(False)

    if name == "MACD金叉":
        return ((data["macd_diff"] > data["macd_dea"]) & (data["macd_diff"].shift(1) <= data["macd_dea"].shift(1))).fillna(False)

    if name == "布林带下轨反弹":
        return ((data["close"] > data["boll_lower"]) & (data["close"].shift(1) <= data["boll_lower"].shift(1))).fillna(False)

    if name == "KDJ金叉":
        return ((data["kdj_k"] > data["kdj_d"]) & (data["kdj_k"].shift(1) <= data["kdj_d"].shift(1))).fillna(False)

    raise ValueError(f"Unknown strategy: {name}")


STRATEGY_LIBRARY = [
    {
        "name": "杨永兴尾盘六步筛选法",
        "type": "尾盘战法",
        "description": "涨幅、股性、市值、量比、换手和分时强度共振。",
    },
    {"name": "MA均线金叉", "type": "趋势跟踪", "description": "短期均线上穿长期均线时买入。"},
    {"name": "RSI超卖反弹", "type": "反转策略", "description": "RSI 从超卖区向上修复时买入。"},
    {"name": "MACD金叉", "type": "趋势动量", "description": "DIF 上穿 DEA 时买入。"},
    {"name": "布林带下轨反弹", "type": "均值回归", "description": "价格从下轨附近重新站回时买入。"},
    {"name": "KDJ金叉", "type": "短线动量", "description": "K 线上穿 D 线时买入。"},
]
