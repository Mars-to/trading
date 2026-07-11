from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd

from .data_provider import AStockDataProvider
from .strategies import SixStepParams, prepare_yang_signal


@dataclass
class PortfolioConfig:
    initial_cash: float = 200_000.0
    max_positions: int = 5
    fee_rate: float = 0.0003
    slippage: float = 0.002
    stop_loss: float = 0.04
    take_profit: float = 0.08
    max_holding_days: int = 3
    ma_exit_window: int = 5
    limit_threshold: float = 9.7  # 涨跌幅绝对值超过该值视为涨/跌停，按不可成交处理


def run_portfolio_backtest(
    provider: AStockDataProvider,
    codes: list[str],
    start: date,
    end: date,
    params: SixStepParams,
    config: PortfolioConfig,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """组合级历史回测：每个交易日对股票池跑六步筛选（日线口径），
    信号日收盘买入，按 止损/止盈/破MA/时间止损 卖出，处理涨跌停不可成交。

    这是验证"这套买卖规则历史上到底赚不赚钱"的核心工具。
    注意：日线口径的量比为 当日成交量/前5日均量，与盘中实时量比口径不同；
    分时强度无法用历史日线复现，不参与历史信号。结果偏乐观程度已尽量压缩
    （滑点、涨跌停、盘中触发都已建模），但仍不等于实盘。
    """
    clean_codes = list(dict.fromkeys(c.strip() for c in codes if c.strip()))
    if not clean_codes:
        raise ValueError("股票池为空。")

    fetch_start = pd.to_datetime(start) - pd.Timedelta(days=max(120, params.lookback_days * 3))

    def load(code: str):
        try:
            bars = provider.fetch_daily_bars(code, fetch_start.date(), end)
            if bars.empty or bars.attrs.get("synthetic") or len(bars) < 30:
                return code, None
            bars = bars.sort_values("date").reset_index(drop=True)
            bars["signal"] = prepare_yang_signal(bars, params)
            bars[f"ma{config.ma_exit_window}"] = bars["close"].rolling(config.ma_exit_window).mean()
            return code, bars.set_index("date")
        except Exception:
            return code, None

    panel: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for idx, (code, bars) in enumerate(executor.map(load, clean_codes)):
            if bars is None:
                skipped.append(code)
            else:
                panel[code] = bars
            if progress:
                progress((idx + 1) / len(clean_codes) * 0.5, f"加载日线 {idx + 1}/{len(clean_codes)}")

    if not panel:
        raise ValueError("股票池内没有可用的真实日线数据（数据源可能已降级）。")

    all_dates = sorted({d for bars in panel.values() for d in bars.index})
    calendar = [d for d in all_dates if pd.to_datetime(start) <= d <= pd.to_datetime(end)]
    if len(calendar) < 5:
        raise ValueError("回测区间内交易日不足。")

    cash = config.initial_cash
    positions: dict[str, dict] = {}
    trades: list[dict] = []
    equity_records: list[dict] = []
    ma_col = f"ma{config.ma_exit_window}"

    def close_position(code: str, exit_price: float, exit_date, reason: str) -> None:
        pos = positions.pop(code)
        sell_price = exit_price * (1 - config.slippage)
        gross = pos["shares"] * sell_price
        sell_amount = gross - gross * config.fee_rate
        nonlocal cash
        cash += sell_amount
        pnl = sell_amount - pos["buy_amount"]
        trades.append(
            {
                "代码": code,
                "买入日期": pos["entry_date"],
                "买入价": round(pos["entry_price"], 2),
                "卖出日期": exit_date,
                "卖出价": round(sell_price, 2),
                "持有天数": pos["holding_days"],
                "收益率%": round((sell_amount / pos["buy_amount"] - 1) * 100, 2),
                "盈亏": round(pnl, 2),
                "退出原因": reason,
            }
        )

    for day_idx, day in enumerate(calendar):
        # ---- 先处理持仓卖出 ----
        for code in list(positions.keys()):
            bars = panel[code]
            if day not in bars.index:
                continue  # 停牌，跳过
            row = bars.loc[day]
            pos = positions[code]
            pos["holding_days"] += 1
            open_, high, low, close = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            pct_chg = float(row["pct_chg"]) if pd.notna(row["pct_chg"]) else 0.0

            if pct_chg <= -config.limit_threshold:
                continue  # 跌停无法卖出，持有到次日

            entry = pos["entry_price"]
            stop_price = entry * (1 - config.stop_loss)
            take_price = entry * (1 + config.take_profit)
            exit_price = None
            reason = None
            if config.stop_loss > 0 and open_ <= stop_price:
                exit_price, reason = open_, "止损（跳空低开）"
            elif config.stop_loss > 0 and low <= stop_price:
                exit_price, reason = stop_price, "止损"
            elif config.take_profit > 0 and open_ >= take_price:
                exit_price, reason = open_, "止盈（跳空高开）"
            elif config.take_profit > 0 and high >= take_price:
                exit_price, reason = take_price, "止盈"
            elif pd.notna(row.get(ma_col)) and close < float(row[ma_col]):
                exit_price, reason = close, f"跌破MA{config.ma_exit_window}"
            elif pos["holding_days"] >= config.max_holding_days:
                exit_price, reason = close, "持有到期"

            if exit_price is not None:
                close_position(code, exit_price, day, reason)

        # ---- 再处理当日信号买入（尾盘收盘价成交）----
        if day_idx < len(calendar) - 1:  # 最后一天不开新仓
            signals: list[tuple[str, float, float]] = []
            for code, bars in panel.items():
                if code in positions or day not in bars.index:
                    continue
                row = bars.loc[day]
                pct_chg = float(row["pct_chg"]) if pd.notna(row["pct_chg"]) else 0.0
                if bool(row["signal"]) and pct_chg < config.limit_threshold:
                    signals.append((code, pct_chg, float(row["close"])))
            # 涨幅高者优先（更接近尾盘战法里"强者恒强"的排序）
            signals.sort(key=lambda item: item[1], reverse=True)

            equity_now = cash + sum(
                pos["shares"] * float(panel[c].loc[day, "close"]) if day in panel[c].index else pos["shares"] * pos["entry_price"]
                for c, pos in positions.items()
            )
            slot_capital = equity_now / config.max_positions

            for code, _pct, close in signals:
                if len(positions) >= config.max_positions:
                    break
                budget = min(cash, slot_capital)
                buy_price = close * (1 + config.slippage)
                shares = int((budget / (1 + config.fee_rate)) / buy_price / 100) * 100
                if shares <= 0:
                    continue
                cost = shares * buy_price
                buy_amount = cost + cost * config.fee_rate
                if buy_amount > cash:
                    continue
                cash -= buy_amount
                positions[code] = {
                    "shares": shares,
                    "entry_price": buy_price,
                    "entry_date": day,
                    "buy_amount": buy_amount,
                    "holding_days": 0,
                }

        # ---- 记录当日净值 ----
        position_value = 0.0
        for code, pos in positions.items():
            bars = panel[code]
            price = float(bars.loc[day, "close"]) if day in bars.index else pos["entry_price"]
            position_value += pos["shares"] * price
        equity_records.append({"date": day, "equity": cash + position_value, "cash": cash, "position_value": position_value, "持仓数": len(positions)})
        if progress:
            progress(0.5 + (day_idx + 1) / len(calendar) * 0.5, f"回测 {pd.to_datetime(day).date()}")

    # 期末强制平仓
    last_day = calendar[-1]
    for code in list(positions.keys()):
        bars = panel[code]
        valid = bars.index[bars.index <= last_day]
        price = float(bars.loc[valid[-1], "close"]) if len(valid) else positions[code]["entry_price"]
        close_position(code, price, last_day, "期末平仓")
    if equity_records:
        equity_records[-1]["equity"] = cash
        equity_records[-1]["cash"] = cash
        equity_records[-1]["position_value"] = 0.0

    equity_curve = pd.DataFrame(equity_records)
    trades_df = pd.DataFrame(trades)
    return {
        "equity_curve": equity_curve,
        "drawdown_curve": _drawdown(equity_curve),
        "trades": trades_df,
        "metrics": _metrics(equity_curve, trades_df, config.initial_cash),
        "universe_size": len(panel),
        "skipped_codes": skipped,
    }


def _drawdown(equity_curve: pd.DataFrame) -> pd.DataFrame:
    curve = equity_curve[["date", "equity"]].copy()
    curve["cummax"] = curve["equity"].cummax()
    curve["drawdown"] = curve["equity"] / curve["cummax"] - 1
    return curve[["date", "drawdown"]]


def _metrics(equity_curve: pd.DataFrame, trades: pd.DataFrame, initial_cash: float) -> dict:
    equity = equity_curve["equity"]
    total_return = equity.iloc[-1] / initial_cash - 1
    daily_returns = equity.pct_change().dropna()
    days = max((pd.to_datetime(equity_curve["date"].iloc[-1]) - pd.to_datetime(equity_curve["date"].iloc[0])).days, 1)
    annual_return = (1 + total_return) ** (365 / days) - 1
    max_drawdown = _drawdown(equity_curve)["drawdown"].min()
    sharpe = 0.0
    if daily_returns.std() and not np.isnan(daily_returns.std()):
        sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252)

    wins = trades[trades["盈亏"] > 0] if not trades.empty else pd.DataFrame()
    losses = trades[trades["盈亏"] < 0] if not trades.empty else pd.DataFrame()
    win_rate = len(wins) / len(trades) if len(trades) else 0.0
    avg_win = wins["盈亏"].mean() if len(wins) else 0.0
    avg_loss = abs(losses["盈亏"].mean()) if len(losses) else 0.0

    return {
        "总收益率": total_return,
        "年化收益率": annual_return,
        "最大回撤": max_drawdown,
        "夏普比率": sharpe,
        "胜率": win_rate,
        "盈亏比": avg_win / avg_loss if avg_loss else 0.0,
        "交易次数": len(trades),
        "平均持有天数": trades["持有天数"].mean() if not trades.empty else 0.0,
        "平均单笔收益率%": trades["收益率%"].mean() if not trades.empty else 0.0,
    }
