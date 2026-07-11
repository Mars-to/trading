from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from .data_provider import AStockDataProvider


@dataclass
class SellRules:
    stop_loss: float = 0.04
    take_profit: float = 0.08
    max_holding_days: int = 3
    ma_exit_window: int = 5
    check_intraday_vwap: bool = True


@dataclass
class PositionAdvice:
    code: str
    name: str
    action: str  # 卖出 / 警惕 / 持有
    reasons: list[str] = field(default_factory=list)
    current_price: float = 0.0
    cost_price: float = 0.0
    pnl_pct: float = 0.0
    holding_days: int = 0
    ma_value: float = 0.0
    price_source: str = "unknown"
    intraday_note: str = ""


def evaluate_position(
    provider: AStockDataProvider,
    code: str,
    cost_price: float,
    buy_date: date,
    rules: SellRules,
    name: str = "",
) -> PositionAdvice:
    """按尾盘战法的持仓规则给出 卖出/警惕/持有 建议。

    卖出条件（任一触发）：
      1. 浮亏触及止损线
      2. 浮盈达到止盈目标
      3. 收盘价跌破 N 日均线
      4. 持有交易日数达到上限
    警惕条件：盘中价格跌破分时均价线（仅在分时数据真实可用时判断）。
    """
    end = date.today()
    start = end - timedelta(days=max(120, rules.ma_exit_window * 4))
    bars = provider.fetch_daily_bars(code, start, end).sort_values("date").reset_index(drop=True)
    if bars.empty or bars.attrs.get("synthetic"):
        return PositionAdvice(code=code, name=name or code, action="数据不可用", reasons=["无法获取真实日线数据"], cost_price=cost_price)

    latest = bars.iloc[-1]
    ma = bars["close"].rolling(rules.ma_exit_window).mean().iloc[-1]
    holding_days = int((pd.to_datetime(bars["date"]) > pd.to_datetime(buy_date)).sum())

    current_price = float(latest["close"])
    price_source = f"日线收盘（{bars.attrs.get('source', 'unknown')}）"
    intraday_note = ""
    below_vwap = False
    intraday = provider.fetch_intraday_bars(code)
    if not intraday.empty and not intraday.attrs.get("synthetic"):
        last_tick = intraday.iloc[-1]
        current_price = float(last_tick["price"])
        price_source = f"分时最新价（{intraday.attrs.get('source', 'unknown')}）"
        vwap = float(last_tick["avg_price"])
        below_vwap = current_price < vwap * 0.995
        intraday_note = f"分时均价 {vwap:.2f}"
    else:
        intraday_note = "分时不可用，仅按日线判断"

    pnl_pct = current_price / cost_price - 1 if cost_price > 0 else 0.0

    sell_reasons: list[str] = []
    warn_reasons: list[str] = []
    if rules.stop_loss > 0 and pnl_pct <= -rules.stop_loss:
        sell_reasons.append(f"触及止损线（{pnl_pct:.1%} ≤ -{rules.stop_loss:.1%}）")
    if rules.take_profit > 0 and pnl_pct >= rules.take_profit:
        sell_reasons.append(f"达到止盈目标（{pnl_pct:.1%} ≥ +{rules.take_profit:.1%}）")
    if pd.notna(ma) and float(latest["close"]) < float(ma):
        sell_reasons.append(f"收盘跌破 MA{rules.ma_exit_window}（{float(latest['close']):.2f} < {float(ma):.2f}）")
    if rules.max_holding_days > 0 and holding_days >= rules.max_holding_days:
        sell_reasons.append(f"持有已满 {holding_days} 个交易日（上限 {rules.max_holding_days}）")
    if rules.check_intraday_vwap and below_vwap:
        warn_reasons.append("盘中价格跌破分时均价线，短线转弱")

    if sell_reasons:
        action = "卖出"
        reasons = sell_reasons + warn_reasons
    elif warn_reasons:
        action = "警惕"
        reasons = warn_reasons
    else:
        action = "持有"
        reasons = ["未触发任何卖出条件"]

    return PositionAdvice(
        code=code,
        name=name or code,
        action=action,
        reasons=reasons,
        current_price=round(current_price, 2),
        cost_price=cost_price,
        pnl_pct=pnl_pct,
        holding_days=holding_days,
        ma_value=round(float(ma), 2) if pd.notna(ma) else 0.0,
        price_source=price_source,
        intraday_note=intraday_note,
    )


def evaluate_positions(
    provider: AStockDataProvider,
    positions: list[dict],
    rules: SellRules,
) -> list[PositionAdvice]:
    advices: list[PositionAdvice] = []
    for pos in positions:
        code = str(pos.get("code", "")).strip()
        if not code:
            continue
        try:
            cost = float(pos.get("cost", 0))
            buy_date = pd.to_datetime(pos.get("buy_date", date.today())).date()
        except Exception:
            continue
        advices.append(evaluate_position(provider, code, cost, buy_date, rules, name=str(pos.get("name", ""))))
    return advices
