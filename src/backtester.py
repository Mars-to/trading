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
    slippage: float = 0.002
    limit_threshold: float = 9.7  # 涨跌幅绝对值超过该值视为涨/跌停，按不可成交处理


def run_backtest(
    bars: pd.DataFrame,
    strategy_name: str,
    config: BacktestConfig,
    strategy_params: dict | None = None,
) -> dict:
    if bars.empty or len(bars) < 30:
        raise ValueError("回测数据不足，至少需要 30 个交易日。")

    data = bars.sort_values("date").reset_index(drop=True).copy()
    data["signal"] = build_strategy_signal(strategy_name, data, strategy_params)

    cash = config.initial_cash
    shares = 0
    entry_price = 0.0
    holding_count = 0
    equity_records: list[dict] = []
    trade_records: list[dict] = []

    for i, row in data.iterrows():
        open_ = float(row["open"]) if "open" in row and pd.notna(row["open"]) else float(row["close"])
        high = float(row["high"]) if "high" in row and pd.notna(row["high"]) else float(row["close"])
        low = float(row["low"]) if "low" in row and pd.notna(row["low"]) else float(row["close"])
        close = float(row["close"])
        pct_chg = float(row["pct_chg"]) if "pct_chg" in row and pd.notna(row["pct_chg"]) else 0.0
        current_date = row["date"]

        if shares > 0:
            holding_count += 1
            exit_price = None
            exit_reason = None

            if pct_chg <= -config.limit_threshold:
                # 跌停按无法成交处理，持有到下一个交易日再判断。
                pass
            else:
                stop_price = entry_price * (1 - config.stop_loss)
                take_price = entry_price * (1 + config.take_profit)
                if config.stop_loss > 0 and open_ <= stop_price:
                    exit_price, exit_reason = open_, "止损（跳空低开）"
                elif config.stop_loss > 0 and low <= stop_price:
                    exit_price, exit_reason = stop_price, "止损"
                elif config.take_profit > 0 and open_ >= take_price:
                    exit_price, exit_reason = open_, "止盈（跳空高开）"
                elif config.take_profit > 0 and high >= take_price:
                    exit_price, exit_reason = take_price, "止盈"
                elif holding_count >= config.holding_days:
                    exit_price, exit_reason = close, "持有到期"

            if exit_reason and exit_price is not None:
                sell_price = exit_price * (1 - config.slippage)
                gross = shares * sell_price
                fee = gross * config.fee_rate
                sell_amount = gross - fee
                profit = sell_amount - trade_records[-1]["买入金额"]
                pnl_pct = sell_amount / trade_records[-1]["买入金额"] - 1
                cash += sell_amount
                trade_records[-1].update(
                    {
                        "卖出日期": current_date,
                        "卖出价": round(sell_price, 2),
                        "卖出金额": round(sell_amount, 2),
                        "收益率%": round(pnl_pct * 100, 2),
                        "盈亏": round(profit, 2),
                        "退出原因": exit_reason,
                    }
                )
                shares = 0
                entry_price = 0.0
                holding_count = 0

        # 信号日收盘买入（尾盘战法即尾盘确认后买入）；涨停封板视为买不进。
        if shares == 0 and bool(row["signal"]) and i < len(data) - 1 and pct_chg < config.limit_threshold:
            buy_price = close * (1 + config.slippage)
            shares = int((cash / (1 + config.fee_rate)) / buy_price / 100) * 100
            if shares > 0:
                cost = shares * buy_price
                fee = cost * config.fee_rate
                buy_amount = cost + fee
                cash -= buy_amount
                entry_price = buy_price
                holding_count = 0
                trade_records.append(
                    {
                        "买入日期": current_date,
                        "买入价": round(entry_price, 2),
                        "买入金额": round(buy_amount, 2),
                        "卖出日期": pd.NaT,
                        "卖出价": np.nan,
                        "卖出金额": np.nan,
                        "收益率%": np.nan,
                        "盈亏": np.nan,
                        "退出原因": "持仓中",
                    }
                )

        market_value = shares * close
        equity_records.append({"date": current_date, "equity": cash + market_value, "cash": cash, "position_value": market_value})

    if shares > 0:
        last = data.iloc[-1]
        sell_price = float(last["close"]) * (1 - config.slippage)
        gross = shares * sell_price
        fee = gross * config.fee_rate
        sell_amount = gross - fee
        profit = sell_amount - trade_records[-1]["买入金额"]
        pnl_pct = sell_amount / trade_records[-1]["买入金额"] - 1
        cash += sell_amount
        trade_records[-1].update(
            {
                "卖出日期": last["date"],
                "卖出价": round(sell_price, 2),
                "卖出金额": round(sell_amount, 2),
                "收益率%": round(pnl_pct * 100, 2),
                "盈亏": round(profit, 2),
                "退出原因": "期末平仓",
            }
        )
        equity_records[-1]["equity"] = cash
        equity_records[-1]["cash"] = cash
        equity_records[-1]["position_value"] = 0.0

    equity_curve = pd.DataFrame(equity_records)
    trades = pd.DataFrame(trade_records)
    return {
        "equity_curve": equity_curve,
        "drawdown_curve": calculate_drawdown(equity_curve),
        "trades": trades,
        "metrics": calculate_metrics(equity_curve, trades, config.initial_cash),
        "bars": data,
    }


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
