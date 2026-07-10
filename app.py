from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtester import BacktestConfig, run_backtest
from src.data_provider import AStockDataProvider
from src.strategies import (
    STRATEGY_LIBRARY,
    SixStepParams,
    default_history_codes,
    screen_six_step_from_history,
    screen_six_step_with_diagnostics,
)


st.set_page_config(
    page_title="杨永兴尾盘战法量化系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
:root {
  --primary: #185c55;
  --accent: #c7872c;
  --ink: #18211f;
  --muted: #5e6b68;
  --line: #d9e0dd;
  --panel: #f8faf9;
}
.block-container { padding-top: 1.4rem; max-width: 1320px; }
h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
[data-testid="stSidebar"] { background: #f3f7f5; border-right: 1px solid var(--line); }
.metric-tile {
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 14px 16px;
  background: var(--panel);
  min-height: 82px;
}
.metric-label { color: var(--muted); font-size: 13px; }
.metric-value { color: var(--ink); font-size: 24px; font-weight: 700; margin-top: 4px; }
.rule {
  border-left: 4px solid var(--primary);
  background: #f7fbfa;
  padding: 12px 14px;
  margin: 10px 0;
  border-radius: 6px;
}
.risk-box {
  border: 1px solid #e2b7a3;
  background: #fff8f4;
  padding: 16px;
  border-radius: 8px;
  color: #4b2720;
}
.small-muted { color: var(--muted); font-size: 13px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_provider() -> AStockDataProvider:
    return AStockDataProvider()


def make_six_step_params(prefix: str = "", intraday_default: bool = False) -> SixStepParams:
    c1, c2, c3 = st.columns(3)
    with c1:
        min_pct = st.number_input("最低涨幅%", 0.0, 20.0, 3.0, 0.1, key=f"{prefix}min_pct")
        max_pct = st.number_input("最高涨幅%", 0.0, 20.0, 5.0, 0.1, key=f"{prefix}max_pct")
        lookback = st.number_input("历史股性周期", 5, 120, 30, 1, key=f"{prefix}lookback")
    with c2:
        limit_up = st.number_input("涨停判定阈值%", 5.0, 20.0, 9.5, 0.1, key=f"{prefix}limit_up")
        max_mv = st.number_input("总市值上限(亿元)", 10.0, 1000.0, 200.0, 10.0, key=f"{prefix}max_mv")
        min_volume_ratio = st.number_input("最低量比", 0.1, 10.0, 1.0, 0.1, key=f"{prefix}volume_ratio")
    with c3:
        min_turnover = st.number_input("最低换手率%", 0.0, 50.0, 5.0, 0.1, key=f"{prefix}min_turnover")
        max_turnover = st.number_input("最高换手率%", 0.0, 50.0, 10.0, 0.1, key=f"{prefix}max_turnover")
        require_intraday = st.toggle("强制分时通过", intraday_default, key=f"{prefix}intraday")
    return SixStepParams(
        min_pct_chg=min_pct,
        max_pct_chg=max_pct,
        lookback_days=int(lookback),
        limit_up_pct=limit_up,
        max_market_value_billion=max_mv,
        min_volume_ratio=min_volume_ratio,
        min_turnover=min_turnover,
        max_turnover=max_turnover,
        require_intraday_strength=require_intraday,
    )


def metric_tile(label: str, value: str) -> None:
    st.markdown(
        f"<div class='metric-tile'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def page_strategy_intro() -> None:
    st.title("杨永兴尾盘战法量化系统")
    st.caption("尾盘强势确认、历史股性和交易活跃度结合的 A 股量化研究工具")
    rules = [
        ("涨幅控制", "选股当日涨幅在 3%-5% 之间，避免过弱和过度一致的标的。"),
        ("历史股性", "近 30 个交易日内至少出现 1 次涨停，说明股票具备短线弹性。"),
        ("流通盘", "总市值小于 200 亿元，优先关注更容易被资金推动的中小市值股票。"),
        ("量能放大", "当日量比大于 1，确认成交活跃度较近期均值提升。"),
        ("换手充分", "当日换手率在 5%-10% 之间，过滤交易不足或过热分歧的标的。"),
        ("强势分时", "价格多数时间在分时均线上方，14:30 后刷新日内新高，回踩不破支撑。"),
    ]
    for title, body in rules:
        st.markdown(f"<div class='rule'><b>{title}</b><br>{body}</div>", unsafe_allow_html=True)


def page_screener() -> None:
    st.title("选股")
    provider = get_provider()
    mode = st.segmented_control("选股数据模式", ["实时快照模式", "历史日线模式"], default="实时快照模式")
    params = make_six_step_params("screen_", intraday_default=False)

    include_near_misses = st.toggle("显示候选原因", True)
    if mode == "实时快照模式":
        control_cols = st.columns(2)
        with control_cols[0]:
            market_limit = st.slider("扫描股票数量", 500, 5000, 3000, 100)
        with control_cols[1]:
            max_candidates = st.slider("验证候选数量", 20, 300, 120, 10)
        st.caption("实时模式适合交易时段和尾盘观察。若接口临时不可用，系统会自动切到演示兜底并显示数据源状态。")
    else:
        control_cols = st.columns(3)
        with control_cols[0]:
            history_limit = st.slider("历史扫描数量", 20, 500, 120, 20)
        with control_cols[1]:
            history_end = st.date_input("历史选股日", date.today())
        with control_cols[2]:
            use_custom_codes = st.toggle("手动输入股票池", False)
        custom_codes = ""
        if use_custom_codes:
            custom_codes = st.text_area("股票代码，用逗号分隔", "000001,000002,600000,600519,300750")
        st.caption("历史模式只依赖日线 K 线。没有实时行情或非交易时段，也能按区间最后一个交易日跑筛选。")

    if st.button("开始选股", type="primary", use_container_width=True):
        if mode == "实时快照模式":
            with st.spinner("正在获取行情、K线和分时数据..."):
                result, diagnostics = screen_six_step_with_diagnostics(
                    provider,
                    params,
                    max_candidates=max_candidates,
                    market_limit=market_limit,
                    include_near_misses=include_near_misses,
                )
        else:
            with st.spinner("正在获取历史日线并筛选..."):
                if use_custom_codes:
                    codes = [part.strip() for part in custom_codes.replace("，", ",").split(",") if part.strip()]
                else:
                    codes = default_history_codes(provider, history_limit)
                result, diagnostics = screen_six_step_from_history(
                    provider,
                    params,
                    codes,
                    history_end,
                    max_codes=history_limit,
                    include_near_misses=include_near_misses,
                )
        st.session_state["screen_result"] = result
        st.session_state["screen_diagnostics"] = diagnostics
        st.session_state["screen_source"] = provider.last_status.message
        st.session_state["screen_mode"] = mode

    source_message = st.session_state.get("screen_source")
    if source_message:
        st.info(f"{st.session_state.get('screen_mode', mode)}：{source_message}")

    diagnostics = st.session_state.get("screen_diagnostics", pd.DataFrame())
    if not diagnostics.empty:
        st.subheader("筛选漏斗")
        cols = st.columns(min(len(diagnostics), 5))
        for idx, row in diagnostics.iterrows():
            with cols[idx % len(cols)]:
                metric_tile(str(row["步骤"]), str(row["剩余数量"]))
        st.dataframe(diagnostics, use_container_width=True, hide_index=True)

    result = st.session_state.get("screen_result", pd.DataFrame())
    if result.empty:
        st.warning("当前参数下没有入选或候选股票。请放宽涨幅、市值、换手率，或提高扫描股票数量。")
        return

    selected = result[result["状态"] == "入选"]
    candidates = result[result["状态"] != "入选"]
    st.subheader(f"选股结果：入选 {len(selected)} 只，候选 {len(candidates)} 只")

    tab_selected, tab_all = st.tabs(["入选优先", "完整明细"])
    with tab_selected:
        display = result.head(80)
        st.dataframe(display, use_container_width=True, hide_index=True)
    with tab_all:
        st.dataframe(result, use_container_width=True, hide_index=True)

    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("导出 CSV", csv, "yang_yongxing_screen_result.csv", "text/csv", use_container_width=True)


def page_backtest() -> None:
    st.title("回测")
    provider = get_provider()
    left, right = st.columns([1, 2])
    with left:
        code = st.text_input("股票代码", "000001")
        strategy_name = st.selectbox("回测策略", [item["name"] for item in STRATEGY_LIBRARY])
        initial_cash = st.number_input("初始本金", 10_000.0, 100_000_000.0, 100_000.0, 10_000.0)
        fee_rate = st.number_input("手续费率", 0.0, 0.01, 0.0003, 0.0001, format="%.4f")
        start_date = st.date_input("开始日期", date.today() - timedelta(days=365 * 2))
        end_date = st.date_input("结束日期", date.today())
        holding_days = st.number_input("持有天数", 1, 30, 3, 1)
        stop_loss = st.number_input("止损比例%", 0.0, 50.0, 4.0, 0.5) / 100
        take_profit = st.number_input("止盈比例%", 0.0, 100.0, 8.0, 0.5) / 100
        strategy_params = {}
        if strategy_name == "杨永兴尾盘六步筛选法":
            st.markdown("**策略参数**")
            strategy_params["six_step_params"] = make_six_step_params("bt_", intraday_default=False)
        elif strategy_name == "MA均线金叉":
            strategy_params["fast"] = st.number_input("短均线", 2, 60, 5, 1)
            strategy_params["slow"] = st.number_input("长均线", 5, 250, 20, 1)
        elif strategy_name == "RSI超卖反弹":
            strategy_params["lower"] = st.number_input("RSI 超卖阈值", 5, 50, 30, 1)
        run = st.button("运行回测", type="primary", use_container_width=True)

    with right:
        if not run:
            st.info("设置参数后点击运行回测。")
            return

        try:
            with st.spinner("正在加载历史行情并计算绩效..."):
                bars = provider.fetch_daily_bars(code, start_date, end_date)
                config = BacktestConfig(
                    initial_cash=initial_cash,
                    fee_rate=fee_rate,
                    holding_days=holding_days,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                )
                result = run_backtest(bars, strategy_name, config, strategy_params)
        except Exception as exc:
            st.error(f"回测失败：{exc}")
            return

        st.caption(f"行情数据源：{bars.attrs.get('source', 'unknown')}，样本 {len(bars)} 个交易日")
        metrics = result["metrics"]
        metric_cols = st.columns(4)
        metric_items = [
            ("总收益率", f"{metrics['总收益率']:.2%}"),
            ("年化收益率", f"{metrics['年化收益率']:.2%}"),
            ("最大回撤", f"{metrics['最大回撤']:.2%}"),
            ("夏普比率", f"{metrics['夏普比率']:.2f}"),
            ("胜率", f"{metrics['胜率']:.2%}"),
            ("盈亏比", f"{metrics['盈亏比']:.2f}"),
            ("交易次数", f"{metrics['交易次数']}"),
        ]
        for idx, (label, value) in enumerate(metric_items):
            with metric_cols[idx % 4]:
                metric_tile(label, value)

        equity_fig = go.Figure()
        equity_fig.add_trace(go.Scatter(x=result["equity_curve"]["date"], y=result["equity_curve"]["equity"], mode="lines", name="净值"))
        equity_fig.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=20), title="净值曲线")
        st.plotly_chart(equity_fig, use_container_width=True)

        dd_fig = go.Figure()
        dd_fig.add_trace(go.Scatter(x=result["drawdown_curve"]["date"], y=result["drawdown_curve"]["drawdown"], mode="lines", fill="tozeroy", name="回撤"))
        dd_fig.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=20), title="回撤曲线", yaxis_tickformat=".0%")
        st.plotly_chart(dd_fig, use_container_width=True)

        st.subheader("交易记录")
        trades = result["trades"]
        if trades.empty:
            st.warning("当前区间没有触发交易。可以放宽策略参数，或切换 MA/MACD/KDJ 等策略做对照。")
        else:
            st.dataframe(trades, use_container_width=True, hide_index=True)


def page_strategy_library() -> None:
    st.title("策略库")
    st.caption("内置策略均可在回测页直接选择并运行。")
    cols = st.columns(2)
    for idx, item in enumerate(STRATEGY_LIBRARY):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class='metric-tile' style='margin-bottom: 12px; min-height: 112px;'>
                  <div class='metric-label'>{item['type']}</div>
                  <div style='font-size: 19px; font-weight: 700; margin-top: 6px;'>{item['name']}</div>
                  <div class='small-muted' style='margin-top: 8px;'>{item['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_risk() -> None:
    st.title("风险提示")
    st.markdown(
        """
        <div class='risk-box'>
        <b>本系统仅用于学习研究，不构成投资建议。</b><br><br>
        策略回测结果不代表未来收益。数据源可能存在延迟、缺失、复权差异或接口变动。
        实盘交易还会受到滑点、成交量、涨跌停、停牌、交易制度和个人风险承受能力影响。
        使用者应自行判断并承担全部投资风险。
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.sidebar.title("导航")
    page = st.sidebar.radio("页面", ["策略说明", "选股", "回测", "策略库", "风险提示"])
    st.sidebar.markdown("---")
    st.sidebar.caption("数据源：A 股直连接口 + 演示兜底")

    if page == "策略说明":
        page_strategy_intro()
    elif page == "选股":
        page_screener()
    elif page == "回测":
        page_backtest()
    elif page == "策略库":
        page_strategy_library()
    else:
        page_risk()


if __name__ == "__main__":
    main()
