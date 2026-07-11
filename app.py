from __future__ import annotations

from datetime import date, datetime, timedelta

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
  --primary-2: #267365;
  --accent: #c7872c;
  --ink: #18211f;
  --muted: #5e6b68;
  --line: #d9e0dd;
  --panel: #f8faf9;
  --panel-2: #eef7f3;
  --danger: #b64b3a;
  --blue: #2e69bd;
}
.stApp { background: #f7faf9; }
header[data-testid="stHeader"] { display: none; }
#MainMenu { visibility: hidden; }
.block-container {
  padding-top: 2.25rem;
  max-width: 960px;
  padding-bottom: 2rem;
}
@media (min-width: 1500px) {
  .block-container { max-width: 1120px; }
}
h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
[data-testid="stSidebar"] {
  background: #eef6f3;
  border-right: 1px solid var(--line);
  width: 260px !important;
  min-width: 260px !important;
  max-width: 260px !important;
}
[data-testid="stSidebar"] > div:first-child {
  width: 260px !important;
  min-width: 260px !important;
  max-width: 260px !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  color: var(--ink);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
.side-brand {
  padding: 8px 6px 24px 6px;
}
.side-brand-title {
  color: var(--ink);
  font-size: 23px;
  line-height: 1.2;
  font-weight: 800;
}
.side-brand-subtitle {
  color: var(--muted);
  font-size: 14px;
  margin-top: 6px;
}
[data-testid="stSidebar"] .stButton > button {
  min-height: 46px;
  justify-content: flex-start;
  padding-left: 24px;
  border-radius: 8px;
  margin: 2px 0 6px 0;
  font-size: 17px;
}
[data-testid="stSidebar"] .stButton > button p {
  width: 100%;
  text-align: left;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background: #d8efe8;
  border-color: #d8efe8;
  color: var(--primary);
  box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
  background: transparent;
  border-color: transparent;
  color: var(--muted);
}
[data-testid="stSidebar"] .stButton > button:hover {
  border-color: #c7ddd6;
  color: var(--primary);
}
.side-source-card {
  border: 1px solid var(--line);
  background: #fff;
  border-radius: 8px;
  padding: 15px 17px;
  margin-top: 28px;
}
.side-source-label {
  color: var(--muted);
  font-size: 13px;
}
.side-source-value {
  color: var(--ink);
  font-size: 15px;
  font-weight: 700;
  margin-top: 8px;
}
.source-pill {
  display: inline-flex;
  align-items: center;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: #f7fbfa;
  color: var(--primary);
  font-size: 13px;
  font-weight: 700;
  padding: 5px 10px;
  margin: 0 6px 8px 0;
}
.hero-bar {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  margin-bottom: 18px;
  flex-wrap: wrap;
}
.hero-title {
  font-size: 34px;
  line-height: 1.12;
  font-weight: 800;
  color: var(--ink);
  margin: 0 0 6px 0;
}
.hero-subtitle {
  color: var(--muted);
  font-size: 16px;
  margin: 0;
}
.status-card {
  min-width: 260px;
  max-width: 100%;
  border: 1px solid var(--line);
  background: #fff;
  border-radius: 10px;
  padding: 14px 18px;
  display: flex;
  justify-content: space-between;
  gap: 18px;
  align-items: center;
  flex-wrap: wrap;
}
.status-main {
  color: var(--primary);
  font-weight: 700;
  font-size: 15px;
  max-width: 230px;
}
.status-time {
  color: #806421;
  font-weight: 700;
  font-size: 15px;
}
.metric-tile {
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 14px 16px;
  background: var(--panel);
  min-height: 82px;
}
.metric-label { color: var(--muted); font-size: 13px; }
.metric-value { color: var(--ink); font-size: 24px; font-weight: 700; margin-top: 4px; }
.metric-value.green { color: var(--primary); }
.metric-value.amber { color: var(--accent); }
.metric-value.blue { color: var(--blue); }
.metric-value.red { color: var(--danger); }
.panel-title {
  font-size: 22px;
  font-weight: 800;
  color: var(--ink);
  margin: 0 0 12px 0;
}
.panel-caption {
  color: var(--muted);
  font-size: 14px;
  margin: -4px 0 12px 0;
}
.funnel-step {
  border: 1px solid var(--line);
  background: #fbfdfc;
  border-radius: 8px;
  min-height: 56px;
  padding: 10px 14px;
}
.funnel-name { color: var(--muted); font-size: 14px; }
.funnel-count { color: var(--primary); font-size: 24px; line-height: 1.1; font-weight: 800; }
.mode-note {
  color: var(--muted);
  font-size: 14px;
  padding: 4px 2px 0 2px;
}
.empty-workbench {
  border: 1px solid var(--line);
  background: #fff;
  border-radius: 10px;
  padding: 24px;
  min-height: 180px;
}
.empty-title {
  color: var(--ink);
  font-size: 22px;
  font-weight: 800;
  margin-bottom: 8px;
}
.empty-copy {
  color: var(--muted);
  font-size: 15px;
  line-height: 1.7;
}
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
div[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--line);
  border-radius: 10px;
  background: #fff;
}
.stButton > button {
  border-radius: 8px;
  border: 1px solid var(--primary);
  background: var(--primary);
  color: white;
  font-weight: 700;
}
.stDownloadButton > button {
  border-radius: 8px;
  border: 1px solid var(--line);
  background: #fff;
  color: var(--primary);
  font-weight: 700;
}
div[data-testid="stDataFrame"] {
  border-radius: 8px;
  overflow: hidden;
}
div[data-testid="stButtonGroup"] button[data-selected="true"] {
  background: #e5f4ef !important;
  border-color: var(--primary) !important;
  color: var(--primary) !important;
}
div[data-testid="stButtonGroup"] button[role="radio"] {
  border-radius: 8px !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_provider() -> AStockDataProvider:
    return AStockDataProvider()


def make_six_step_params(prefix: str = "", intraday_default: bool = False) -> SixStepParams:
    c1, c2, c3 = st.columns(3, gap="small")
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


def metric_tile_colored(label: str, value: str, tone: str = "") -> None:
    st.markdown(
        f"<div class='metric-tile'><div class='metric-label'>{label}</div><div class='metric-value {tone}'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, status: str = "数据源：东方财富 / 历史K线", status_time: str | None = "ONLINE") -> None:
    if status_time is None:
        status_time = datetime.now().strftime("%H:%M:%S")
    st.markdown(
        f"""
        <div class="hero-bar">
          <div>
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
          </div>
          <div class="status-card">
            <div class="status-main">{status}</div>
            <div class="status-time">{status_time}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel_title(title: str, caption: str | None = None) -> None:
    st.markdown(f"<div class='panel-title'>{title}</div>", unsafe_allow_html=True)
    if caption:
        st.markdown(f"<div class='panel-caption'>{caption}</div>", unsafe_allow_html=True)


def sidebar_nav() -> str:
    pages = ["策略说明", "选股", "回测", "策略库", "风险提示"]
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "选股"

    st.sidebar.markdown(
        """
        <div class="side-brand">
          <div class="side-brand-title">杨永兴尾盘战法</div>
          <div class="side-brand-subtitle">量化系统</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for page_name in pages:
        is_active = st.session_state["active_page"] == page_name
        if st.sidebar.button(page_name, key=f"nav_{page_name}", type="primary" if is_active else "secondary", use_container_width=True):
            st.session_state["active_page"] = page_name
            st.rerun()

    st.sidebar.markdown(
        """
        <div class="side-source-card">
          <div class="side-source-label">数据源</div>
          <div class="side-source-value">东方财富 / 腾讯 / 新浪</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return st.session_state["active_page"]


def render_data_source_support(provider: AStockDataProvider) -> None:
    with st.container(border=True):
        panel_title("多数据源支撑", "按顺序自动兜底：主源失败后尝试备用源，最后才进入演示数据。")
        st.markdown(
            """
            <span class="source-pill">东方财富：实时 / 历史 / 分时</span>
            <span class="source-pill">腾讯行情：实时 / 历史</span>
            <span class="source-pill">新浪行情：实时 / 分时</span>
            <span class="source-pill">演示数据：离线兜底</span>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(provider.source_capabilities(), use_container_width=True, hide_index=True)
        status = provider.last_status
        if status.source != "unknown":
            st.info(f"最近命中：{status.message}")
            if status.attempts:
                st.caption("；".join(status.attempts[:4]))


def render_funnel(diagnostics: pd.DataFrame) -> None:
    if diagnostics.empty:
        return
    cols = st.columns(min(len(diagnostics), 6))
    for idx, row in diagnostics.iterrows():
        with cols[idx % len(cols)]:
            st.markdown(
                f"""
                <div class="funnel-step">
                  <div class="funnel-name">{row['步骤']}</div>
                  <div class="funnel-count">{row['剩余数量']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def style_result_table(df: pd.DataFrame):
    def color_status(value) -> str:
        if value == "入选":
            return "color: #0f8a62; font-weight: 700;"
        if value == "候选":
            return "color: #b87519; font-weight: 700;"
        return ""

    def color_pct(value) -> str:
        try:
            return "color: #0f8a62; font-weight: 600;" if float(value) >= 0 else "color: #b64b3a; font-weight: 600;"
        except Exception:
            return ""

    styler = df.style
    if "状态" in df.columns:
        styler = styler.map(color_status, subset=["状态"])
    if "涨幅%" in df.columns:
        styler = styler.map(color_pct, subset=["涨幅%"])
    return styler


def page_strategy_intro() -> None:
    page_header("杨永兴尾盘战法量化系统", "尾盘强势确认、历史股性和交易活跃度结合的 A 股量化研究工具", "策略说明", "LEARN")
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
    provider = get_provider()
    source_message = st.session_state.get("screen_source", "数据源：待运行")
    page_header("选股工作台", "实时快照 / 历史日线双模式，展示筛选漏斗与候选原因", source_message, None)

    with st.container(border=True):
        panel_title("策略控制台", "调整六步筛选法参数，默认显示候选原因，避免结果黑盒。")
        mode = st.segmented_control("选股数据模式", ["实时快照模式", "历史日线模式"], default="实时快照模式")
        params = make_six_step_params("screen_", intraday_default=False)

        include_near_misses = st.toggle("显示候选原因", True)
        if mode == "实时快照模式":
            control_cols = st.columns(2)
            with control_cols[0]:
                market_limit = st.slider("扫描股票数量", 500, 5000, 3000, 100)
            with control_cols[1]:
                max_candidates = st.slider("验证候选数量", 20, 300, 120, 10)
            st.markdown("<div class='mode-note'>实时模式适合交易时段和尾盘观察。若接口临时不可用，系统会自动切到演示兜底并显示数据源状态。</div>", unsafe_allow_html=True)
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
            st.markdown("<div class='mode-note'>历史模式只依赖日线 K 线。没有实时行情或非交易时段，也能按区间最后一个交易日跑筛选。</div>", unsafe_allow_html=True)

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

    render_data_source_support(provider)

    diagnostics = st.session_state.get("screen_diagnostics", pd.DataFrame())
    if not diagnostics.empty:
        with st.container(border=True):
            panel_title("筛选漏斗", "每一步剩余数量都可追踪，便于判断是数据问题还是条件过严。")
            render_funnel(diagnostics)
            st.dataframe(diagnostics, use_container_width=True, hide_index=True)

    has_run = "screen_result" in st.session_state
    result = st.session_state.get("screen_result", pd.DataFrame())
    if result.empty:
        with st.container(border=True):
            if has_run:
                st.warning("当前参数下没有入选或候选股票。请放宽涨幅、市值、换手率，或提高扫描股票数量。")
            else:
                st.markdown(
                    """
                    <div class="empty-workbench">
                      <div class="empty-title">等待选股运行</div>
                      <div class="empty-copy">
                        当前工作台已经准备好。建议先使用实时快照模式扫描 3000 只股票；如果接口临时波动或非交易时段，
                        切换到历史日线模式也可以跑出筛选漏斗和候选原因。
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        return

    selected = result[result["状态"] == "入选"]
    candidates = result[result["状态"] != "入选"]

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            panel_title(f"入选 / 候选结果", f"入选 {len(selected)} 只，候选 {len(candidates)} 只")
            tab_selected, tab_all = st.tabs(["入选优先", "完整明细"])
            with tab_selected:
                display = result.head(80)
                st.dataframe(style_result_table(display), use_container_width=True, hide_index=True)
            with tab_all:
                st.dataframe(style_result_table(result), use_container_width=True, hide_index=True)

            csv = result.to_csv(index=False).encode("utf-8-sig")
            st.download_button("导出 CSV", csv, "yang_yongxing_screen_result.csv", "text/csv", use_container_width=True)

    with right:
        with st.container(border=True):
            panel_title("策略健康度", "以结果数量和分时覆盖观察当前策略状态。")
            total = max(len(result), 1)
            selected_rate = len(selected) / total
            metric_cols = st.columns(3)
            with metric_cols[0]:
                metric_tile_colored("入选率", f"{selected_rate:.2%}", "green")
            with metric_cols[1]:
                metric_tile_colored("候选数", str(len(candidates)), "amber")
            with metric_cols[2]:
                if "分时强度" in result.columns:
                    intraday_ok = result["分时强度"].astype(str).str.contains("通过").mean()
                    metric_tile_colored("分时覆盖", f"{intraday_ok:.0%}", "blue")
                else:
                    metric_tile_colored("历史扫描", str(len(result)), "blue")
            fig = go.Figure()
            if "评分" in result.columns and not result.empty:
                fig.add_trace(go.Bar(x=result.head(12)["代码"], y=result.head(12)["评分"], marker_color="#185c55", name="评分"))
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=20), yaxis_range=[0, 100], showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


def page_backtest() -> None:
    page_header("策略回测报告", "配置股票、资金和策略参数，生成净值、回撤与交易记录", "历史K线回测", "REPORT")
    provider = get_provider()
    left, right = st.columns([1, 2])
    with left:
        with st.container(border=True):
            panel_title("回测控制台", "所有参数集中在左侧，右侧只展示结果。")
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
            with st.container(border=True):
                panel_title("等待回测", "设置参数后点击运行回测。")
                st.info("建议先用 MA均线金叉 或 MACD金叉 做对照，再看尾盘六步筛选法。")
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

        with st.container(border=True):
            panel_title("绩效概览", f"行情数据源：{bars.attrs.get('source', 'unknown')}，样本 {len(bars)} 个交易日")
            metrics = result["metrics"]
            metric_cols = st.columns(4)
            metric_items = [
                ("总收益率", f"{metrics['总收益率']:.2%}", "green" if metrics["总收益率"] >= 0 else "red"),
                ("年化收益率", f"{metrics['年化收益率']:.2%}", "green" if metrics["年化收益率"] >= 0 else "red"),
                ("最大回撤", f"{metrics['最大回撤']:.2%}", "red"),
                ("夏普比率", f"{metrics['夏普比率']:.2f}", "blue"),
                ("胜率", f"{metrics['胜率']:.2%}", "green"),
                ("盈亏比", f"{metrics['盈亏比']:.2f}", "amber"),
                ("交易次数", f"{metrics['交易次数']}", ""),
            ]
            for idx, (label, value, tone) in enumerate(metric_items):
                with metric_cols[idx % 4]:
                    metric_tile_colored(label, value, tone)

        chart_left, chart_right = st.columns([1.35, 1], gap="large")
        with chart_left:
            with st.container(border=True):
                panel_title("净值曲线")
                equity_fig = go.Figure()
                equity_fig.add_trace(go.Scatter(x=result["equity_curve"]["date"], y=result["equity_curve"]["equity"], mode="lines", name="净值", line=dict(color="#185c55", width=3), fill="tozeroy", fillcolor="rgba(24,92,85,0.12)"))
                equity_fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
                st.plotly_chart(equity_fig, use_container_width=True)

        with chart_right:
            with st.container(border=True):
                panel_title("回撤曲线")
                dd_fig = go.Figure()
                dd_fig.add_trace(go.Scatter(x=result["drawdown_curve"]["date"], y=result["drawdown_curve"]["drawdown"], mode="lines", fill="tozeroy", name="回撤", line=dict(color="#b64b3a", width=3), fillcolor="rgba(182,75,58,0.15)"))
                dd_fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%", plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
                st.plotly_chart(dd_fig, use_container_width=True)

        with st.container(border=True):
            panel_title("交易记录")
            trades = result["trades"]
            if trades.empty:
                st.warning("当前区间没有触发交易。可以放宽策略参数，或切换 MA/MACD/KDJ 等策略做对照。")
            else:
                st.dataframe(trades, use_container_width=True, hide_index=True)


def page_strategy_library() -> None:
    page_header("策略库", "内置经典指标策略，可作为尾盘战法的对照组", "策略数量：6", "LIB")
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
    page_header("风险提示", "把系统当研究工具，而不是交易承诺", "仅学习研究", "RISK")
    with st.container(border=True):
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
    page = sidebar_nav()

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
