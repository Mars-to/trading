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
    require_intraday_strength: bool = False


def screen_six_step(
    provider: AStockDataProvider,
    params: SixStepParams,
    max_candidates: int = 150,
    market_limit: int = 5000,
    include_near_misses: bool = True,
) -> pd.DataFrame:
    result, _diagnostics = screen_six_step_with_diagnostics(
        provider,
        params,
        max_candidates=max_candidates,
        market_limit=market_limit,
        include_near_misses=include_near_misses,
    )
    return result


def screen_six_step_with_diagnostics(
    provider: AStockDataProvider,
    params: SixStepParams,
    max_candidates: int = 150,
    market_limit: int = 5000,
    include_near_misses: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    snapshot = provider.fetch_market_snapshot(limit=market_limit)
    diagnostics: list[dict] = []

    def add_step(name: str, frame: pd.DataFrame, note: str = "") -> None:
        diagnostics.append({"步骤": name, "剩余数量": int(len(frame)), "说明": note})

    if snapshot.empty:
        add_step("全市场行情", snapshot, provider.last_status.message)
        return pd.DataFrame(), pd.DataFrame(diagnostics)

    working = snapshot.copy()
    add_step("全市场行情", working, provider.last_status.message)

    working = working[working["pct_chg"].between(params.min_pct_chg, params.max_pct_chg)].copy()
    add_step("涨幅控制", working, f"{params.min_pct_chg:.1f}% - {params.max_pct_chg:.1f}%")

    working = working[working["total_market_value_billion"] < params.max_market_value_billion].copy()
    add_step("市值过滤", working, f"总市值 < {params.max_market_value_billion:.0f}亿元")

    working = working[working["volume_ratio"] > params.min_volume_ratio].copy()
    add_step("量能放大", working, f"量比 > {params.min_volume_ratio:.1f}")

    working = working[working["turnover_rate"].between(params.min_turnover, params.max_turnover)].copy()
    add_step("换手充分", working, f"{params.min_turnover:.1f}% - {params.max_turnover:.1f}%")

    if working.empty:
        return pd.DataFrame(), pd.DataFrame(diagnostics)

    scored = working.sort_values(["pct_chg", "volume_ratio"], ascending=False).head(max_candidates).copy()
    end = pd.Timestamp.today().date()
    start = (pd.Timestamp.today() - pd.Timedelta(days=params.lookback_days * 2)).date()
    rows: list[dict] = []

    for row in scored.itertuples(index=False):
        bars = provider.fetch_daily_bars(row.code, start, end).tail(params.lookback_days)
        has_limit_up = bool((bars["pct_chg"] >= params.limit_up_pct).any()) if not bars.empty else False
        intraday = provider.intraday_strength(row.code)
        passed = has_limit_up and (intraday.passed or not params.require_intraday_strength)

        reason_parts = []
        if not has_limit_up:
            reason_parts.append("近30日无涨停")
        if params.require_intraday_strength and not intraday.passed:
            reason_parts.append("分时未通过")
        if not reason_parts:
            reason_parts.append("通过")

        score = 0
        score += 20 if params.min_pct_chg <= row.pct_chg <= params.max_pct_chg else 0
        score += 20 if has_limit_up else 0
        score += 15 if row.total_market_value_billion < params.max_market_value_billion else 0
        score += 15 if row.volume_ratio > params.min_volume_ratio else 0
        score += 15 if params.min_turnover <= row.turnover_rate <= params.max_turnover else 0
        score += 15 if intraday.passed else int(max(0, min(12, intraday.above_vwap_ratio * 12)))

        if passed or include_near_misses:
            rows.append(
                {
                    "状态": "入选" if passed else "候选",
                    "评分": int(score),
                    "代码": row.code,
                    "名称": row.name,
                    "最新价": row.close,
                    "涨幅%": row.pct_chg,
                    "量比": row.volume_ratio,
                    "换手率%": row.turnover_rate,
                    "总市值(亿元)": round(row.total_market_value_billion, 2),
                    "流通市值(亿元)": round(row.float_market_value_billion, 2),
                    "近30日涨停": "是" if has_limit_up else "否",
                    "分时强度": intraday.note,
                    "均线上方占比%": round(intraday.above_vwap_ratio * 100, 1),
                    "14:30后新高": "是" if intraday.high_after_1430 else "否",
                    "回踩支撑": "是" if intraday.support_held else "否",
                    "未入选原因": "、".join(reason_parts),
                }
            )

    final = pd.DataFrame(rows)
    selected_count = int((final["状态"] == "入选").sum()) if not final.empty else 0
    add_step("历史股性与分时验证", final[final["状态"] == "入选"] if not final.empty else final, f"入选 {selected_count} 只，候选用于排查")

    if not final.empty:
        status_order = final["状态"].map({"入选": 0, "候选": 1}).fillna(2)
        final = final.assign(_status_order=status_order).sort_values(["_status_order", "评分"], ascending=[True, False])
        final = final.drop(columns=["_status_order"]).reset_index(drop=True)

    return final, pd.DataFrame(diagnostics)


def screen_six_step_from_history(
    provider: AStockDataProvider,
    params: SixStepParams,
    codes: list[str],
    end_date: pd.Timestamp | str,
    max_codes: int = 200,
    include_near_misses: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the six-step logic from daily bars, useful when live quote data is unavailable."""

    diagnostics: list[dict] = []
    clean_codes = [code.strip() for code in codes if code.strip()]
    if max_codes > 0:
        clean_codes = clean_codes[:max_codes]

    diagnostics.append({"步骤": "股票池", "剩余数量": len(clean_codes), "说明": "历史模式使用日线数据，选股日为区间最后一个交易日"})
    rows: list[dict] = []
    end = pd.to_datetime(end_date).date()
    start = (pd.to_datetime(end_date) - pd.Timedelta(days=max(90, params.lookback_days * 3))).date()

    for code in clean_codes:
        bars = provider.fetch_daily_bars(code, start, end).sort_values("date").reset_index(drop=True)
        if len(bars) < max(10, params.lookback_days // 2):
            continue
        latest = bars.iloc[-1]
        recent = bars.tail(params.lookback_days)
        volume_ma = bars["volume"].rolling(5).mean().iloc[-1]
        volume_ratio = float(latest["volume"] / volume_ma) if volume_ma and not np.isnan(volume_ma) else 0.0
        market_value = np.nan
        has_limit_up = bool((recent["pct_chg"] >= params.limit_up_pct).any())

        conditions = {
            "涨幅": params.min_pct_chg <= latest["pct_chg"] <= params.max_pct_chg,
            "历史股性": has_limit_up,
            "量比": volume_ratio > params.min_volume_ratio,
            "换手": params.min_turnover <= latest["turnover_rate"] <= params.max_turnover,
        }
        passed = all(conditions.values())
        score = int(sum(conditions.values()) / len(conditions) * 100)
        reason = [name for name, ok in conditions.items() if not ok]

        if passed or include_near_misses:
            rows.append(
                {
                    "状态": "入选" if passed else "候选",
                    "评分": score,
                    "代码": code,
                    "名称": code,
                    "选股日": latest["date"],
                    "收盘价": round(float(latest["close"]), 2),
                    "涨幅%": round(float(latest["pct_chg"]), 2),
                    "量比": round(volume_ratio, 2),
                    "换手率%": round(float(latest["turnover_rate"]), 2),
                    "总市值(亿元)": market_value,
                    "近30日涨停": "是" if has_limit_up else "否",
                    "未入选原因": "通过" if passed else "、".join(reason),
                }
            )

    result = pd.DataFrame(rows)
    if not result.empty:
        order = result["状态"].map({"入选": 0, "候选": 1}).fillna(2)
        result = result.assign(_order=order).sort_values(["_order", "评分", "涨幅%"], ascending=[True, False, False])
        result = result.drop(columns=["_order"]).reset_index(drop=True)

    selected_count = int((result["状态"] == "入选").sum()) if not result.empty else 0
    diagnostics.append({"步骤": "历史日线筛选", "剩余数量": selected_count, "说明": f"完成 {len(clean_codes)} 只股票扫描，入选 {selected_count} 只"})
    return result, pd.DataFrame(diagnostics)


def default_history_codes(provider: AStockDataProvider, limit: int = 300) -> list[str]:
    snapshot = provider.fetch_market_snapshot(limit=limit)
    if not snapshot.empty and "code" in snapshot:
        return snapshot["code"].dropna().astype(str).head(limit).tolist()
    prefixes = ["000", "001", "002", "300", "600", "601", "603", "605"]
    codes: list[str] = []
    for prefix in prefixes:
        for i in range(1, 80):
            codes.append(f"{prefix}{i:03d}")
            if len(codes) >= limit:
                return codes
    return codes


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
    {"name": "杨永兴尾盘六步筛选法", "type": "尾盘战法", "description": "涨幅、股性、市值、量比、换手和分时强度共振。"},
    {"name": "MA均线金叉", "type": "趋势跟踪", "description": "短期均线上穿长期均线时买入。"},
    {"name": "RSI超卖反弹", "type": "反转策略", "description": "RSI 从超卖区向上修复时买入。"},
    {"name": "MACD金叉", "type": "趋势动量", "description": "DIF 上穿 DEA 时买入。"},
    {"name": "布林带下轨反弹", "type": "均值回归", "description": "价格从下轨附近重新站回时买入。"},
    {"name": "KDJ金叉", "type": "短线动量", "description": "K 线上穿 D 线时买入。"},
]
