from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .strategies import build_strategy_signal


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    fee_rate: float = 0.0003
    holding_days: int = 3
    stop_loss: float = 0.04
    take_profit: float = 0.08


def run_backtest(
    bars: pd.DataFrame,
    strategy_name: str,
    config: BacktestConfig,
    strategy_params: dict | None = None,
) -> dict:
    if bars.empty or len(bars) < 30:
        raise ValueError("回测数据不足，至少需要 30 个交易日。")

    data = bars.sort_values("date").reset_index(drop=True).copy()
    signal = build_strategy_signal(strategy_name, data, strategy_params)
    data["signal"] = signal

    cash = config.initial_cash
    shares = 0
    entry_price = 0.0
    entry_date = None
    holding_count = 0
    equity_records: list[dict] = []
    trade_records: list[dict] = []

    for i, row in data.iterrows():
        close = float(row["close"])
        current_date = row["date"]

        if shares > 0:
            holding_count += 1
            pnl_pct = close / entry_price - 1
            exit_reason = None
            if pnl_pct <= -config.stop_loss:
                exit_reason = "止损"
            elif pnl_pct >= config.take_profit:
                exit_reason = "止盈"
            elif holding_count >= config.holding_days:
                exit_reason = "持有到期"

            if exit_reason:
                gross = shares * close
                fee = gross * config.fee_rate
                cash = gross - fee
                profit = cash - config.initial_cash if len(trade_records) == 0 else gross - fee - trade_records[-1]["买入金额"]
                trade_records[-1].update(
                    {
                        "卖出日期": current_date,
                        "卖出价": round(close, 2),
                        "卖出金额": round(gross - fee, 2),
                        "收益率%": round(pnl_pct * 100 - config.fee_rate * 100 * 2, 2),
                        "盈亏": round(profit, 2),
                        "退出原因": exit_reason,
                    }
                )
                shares = 0
                entry_price = 0.0
                entry_date = None
                holding_count = 0

        can_buy = shares == 0 and bool(row["signal"])
        if can_buy and i < len(data) - 1:
            fee_adjusted_cash = cash * (1 - config.fee_rate)
            shares = int(fee_adjusted_cash / close / 100) * 100
            if shares > 0:
                cost = shares * close
                fee = cost * config.fee_rate
                cash -= cost + fee
                entry_price = close
                entry_date = current_date
                holding_count = 0
                trade_records.append(
                    {
                        "买入日期": entry_date,
                        "买入价": round(entry_price, 2),
                        "买入金额": round(cost + fee, 2),
                        "卖出日期": pd.NaT,
                        "卖出价": np.nan,
                        "卖出金额": np.nan,
                        "收益率%": np.nan,
                        "盈亏": np.nan,
                        "退出原因": "持仓中",
                    }
                )

        market_value = shares * close
        equity = cash + market_value
        equity_records.append({"date": current_date, "equity": equity, "cash": cash, "position_value": market_value})

    if shares > 0:
        last = data.iloc[-1]
        close = float(last["close"])
        gross = shares * close
        fee = gross * config.fee_rate
        cash += gross - fee
        pnl_pct = close / entry_price - 1
        profit = gross - fee - trade_records[-1]["买入金额"]
        trade_records[-1].update(
            {
                "卖出日期": last["date"],
                "卖出价": round(close, 2),
                "卖出金额": round(gross - fee, 2),
                "收益率%": round(pnl_pct * 100 - config.fee_rate * 100 * 2, 2),
                "盈亏": round(profit, 2),
                "退出原因": "期末平仓",
            }
        )
        equity_records[-1]["equity"] = cash
        equity_records[-1]["cash"] = cash
        equity_records[-1]["position_value"] = 0.0

    equity_curve = pd.DataFrame(equity_records)
    trades = pd.DataFrame(trade_records)
    metrics = calculate_metrics(equity_curve, trades, config.initial_cash)
    drawdown_curve = calculate_drawdown(equity_curve)
    return {"equity_curve": equity_curve, "drawdown_curve": drawdown_curve, "trades": trades, "metrics": metrics, "bars": data}


def calculate_metrics(equity_curve: pd.DataFrame, trades: pd.DataFrame, initial_cash: float) -> dict:
    equity = equity_curve["equity"]
    total_return = equity.iloc[-1] / initial_cash - 1
    daily_returns = equity.pct_change().dropna()
    days = max((equity_curve["date"].iloc[-1] - equity_curve["date"].iloc[0]).days, 1)
    annual_return = (1 + total_return) ** (365 / days) - 1
    max_drawdown = calculate_drawdown(equity_curve)["drawdown"].min()
    sharpe = 0.0
    if daily_returns.std() and not np.isnan(daily_returns.std()):
        sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252)

    closed = trades.dropna(subset=["收益率%"]) if not trades.empty else pd.DataFrame()
    wins = closed[closed["盈亏"] > 0] if not closed.empty else pd.DataFrame()
    losses = closed[closed["盈亏"] < 0] if not closed.empty else pd.DataFrame()
    win_rate = len(wins) / len(closed) if len(closed) else 0.0
    avg_win = wins["盈亏"].mean() if len(wins) else 0.0
    avg_loss = abs(losses["盈亏"].mean()) if len(losses) else 0.0
    profit_loss_ratio = avg_win / avg_loss if avg_loss else 0.0

    return {
        "总收益率": total_return,
        "年化收益率": annual_return,
        "最大回撤": max_drawdown,
        "夏普比率": sharpe,
        "胜率": win_rate,
        "盈亏比": profit_loss_ratio,
        "交易次数": len(closed),
    }


def calculate_drawdown(equity_curve: pd.DataFrame) -> pd.DataFrame:
    curve = equity_curve[["date", "equity"]].copy()
    curve["cummax"] = curve["equity"].cummax()
    curve["drawdown"] = curve["equity"] / curve["cummax"] - 1
    return curve[["date", "drawdown"]]
