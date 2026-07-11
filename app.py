from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.backtester import BacktestConfig, run_backtest
from src.data_provider import AStockDataProvider
from src.portfolio_backtester import PortfolioConfig, run_portfolio_backtest
from src.position_monitor import SellRules, evaluate_positions
from src.strategies import (
    STRATEGY_LIBRARY,
    SixStepParams,
    build_strategy_signal,
    default_history_codes,
    screen_six_step_from_history,
    screen_six_step_with_diagnostics,
)

POSITIONS_PATH = Path(__file__).resolve().parent / "positions.json"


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


def render_source_warning(provider: AStockDataProvider) -> None:
    source = provider.last_status.source
    if source == "demo":
        st.error(
            "🚨 **当前数据为演示数据（随机生成）**：所有真实行情源均不可用，"
            "下方任何选股/信号结果都不可用于实际交易！请检查网络后重试。"
        )
    elif source == "sina":
        st.warning(
            "⚠️ **数据源已降级到新浪**：缺少市值、换手率、量比字段（相关过滤未生效，"
            "结果表中已标注\"数据未验证项\"），分时验证不可用。结果仅供参考，勿直接按此下单。"
        )


def load_positions() -> list[dict]:
    if POSITIONS_PATH.exists():
        try:
            return json.loads(POSITIONS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_positions(positions: list[dict]) -> None:
    POSITIONS_PATH.write_text(json.dumps(positions, ensure_ascii=False, indent=2), encoding="utf-8")


def sidebar_nav() -> str:
    pages = ["策略说明", "选股", "持仓监控", "组合回测", "个股详情", "回测", "策略库", "风险提示"]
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


def clean_stock_code(code: str) -> str:
    return str(code).strip().upper().replace(".SH", "").replace(".SZ", "")


def option_from_result_row(row: pd.Series) -> str:
    code = clean_stock_code(row.get("代码", ""))
    name = str(row.get("名称", code))
    status = str(row.get("状态", ""))
    score = row.get("评分", "")
    suffix = f" | {status}" if status else ""
    score_text = f" | 评分 {score}" if score != "" else ""
    return f"{code} {name}{suffix}{score_text}"


def extract_code_from_option(option: str) -> str:
    return clean_stock_code(option.split()[0]) if option else ""


def build_stock_detail_figure(bars: pd.DataFrame) -> go.Figure:
    data = bars.sort_values("date").copy()
    for window in (5, 10, 20):
        data[f"ma{window}"] = data["close"].rolling(window).mean()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
        specs=[[{"type": "candlestick"}], [{"type": "bar"}]],
    )
    fig.add_trace(
        go.Candlestick(
            x=data["date"],
            open=data["open"],
            high=data["high"],
            low=data["low"],
            close=data["close"],
            name="日K",
            increasing_line_color="#0f8a62",
            decreasing_line_color="#b64b3a",
        ),
        row=1,
        col=1,
    )
    ma_colors = {5: "#185c55", 10: "#2e69bd", 20: "#c7872c"}
    for window, color in ma_colors.items():
        fig.add_trace(
            go.Scatter(
                x=data["date"],
                y=data[f"ma{window}"],
                mode="lines",
                name=f"MA{window}",
                line=dict(color=color, width=1.8),
            ),
            row=1,
            col=1,
        )
    volume_color = data["close"].ge(data["open"]).map({True: "#9bd3bf", False: "#e2a497"})
    fig.add_trace(
        go.Bar(x=data["date"], y=data["volume"], name="成交量", marker_color=volume_color),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=560,
        margin=dict(l=8, r=8, t=20, b=8),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02, x=0),
    )
    fig.update_yaxes(title_text="价格", row=1, col=1)
    fig.update_yaxes(title_text="成交量", row=2, col=1)
    return fig


def render_stock_detail(provider: AStockDataProvider, code: str, name: str | None = None, key: str = "detail") -> None:
    clean_code = clean_stock_code(code)
    if not clean_code:
        st.info("请选择或输入股票代码查看日线详情。")
        return

    lookback_days = st.slider("日线区间", 60, 720, 240, 30, key=f"{key}_lookback")
    end = date.today()
    start = end - timedelta(days=lookback_days * 2)
    try:
        with st.spinner(f"正在加载 {clean_code} 日线数据..."):
            bars = provider.fetch_daily_bars(clean_code, start, end)
    except Exception as exc:
        st.error(f"加载个股日线失败：{exc}")
        return

    if bars.empty:
        st.warning("没有获取到该股票的日线数据。")
        return

    data = bars.sort_values("date").tail(lookback_days).reset_index(drop=True)
    latest = data.iloc[-1]
    title_name = name or clean_code
    panel_title(f"{clean_code} {title_name} 日线详情", f"数据源：{data.attrs.get('source', bars.attrs.get('source', 'unknown'))}，样本 {len(data)} 个交易日")

    metric_cols = st.columns(4)
    pct = float(latest.get("pct_chg", 0))
    with metric_cols[0]:
        metric_tile_colored("最新收盘", f"{float(latest['close']):.2f}", "green" if pct >= 0 else "red")
    with metric_cols[1]:
        metric_tile_colored("当日涨幅", f"{pct:.2f}%", "green" if pct >= 0 else "red")
    with metric_cols[2]:
        metric_tile_colored("换手率", f"{float(latest.get('turnover_rate', 0)):.2f}%", "blue")
    with metric_cols[3]:
        metric_tile_colored("成交量", f"{float(latest.get('volume', 0)) / 10000:.1f}万", "amber")

    st.plotly_chart(build_stock_detail_figure(data), use_container_width=True)

    detail_cols = ["date", "open", "high", "low", "close", "pct_chg", "turnover_rate", "volume", "amount"]
    existing = [col for col in detail_cols if col in data.columns]
    st.dataframe(data[existing].tail(30), use_container_width=True, hide_index=True)


def screen_strategy_library_from_history(
    provider: AStockDataProvider,
    strategy_name: str,
    codes: list[str],
    end_date: date,
    max_codes: int,
    recent_signal_days: int,
    strategy_params: dict | None = None,
    include_watchlist: bool = True,
) -> pd.DataFrame:
    rows: list[dict] = []
    clean_codes = [clean_stock_code(code) for code in codes if clean_stock_code(code)]
    clean_codes = clean_codes[:max_codes]
    start = pd.to_datetime(end_date).date() - timedelta(days=420)

    for code in clean_codes:
        try:
            bars = provider.fetch_daily_bars(code, start, end_date).sort_values("date").reset_index(drop=True)
            if len(bars) < 35:
                continue
            signals = build_strategy_signal(strategy_name, bars, strategy_params)
            recent = signals.tail(recent_signal_days)
            latest = bars.iloc[-1]
            hit_latest = bool(signals.iloc[-1])
            hit_recent = bool(recent.any())
            if not hit_recent and not include_watchlist:
                continue

            signal_date = bars.loc[signals[signals].index[-1], "date"] if signals.any() else pd.NaT
            distance = (pd.to_datetime(latest["date"]) - pd.to_datetime(signal_date)).days if pd.notna(signal_date) else None
            score = 100 if hit_latest else max(0, 90 - int(distance or 99) * 8) if hit_recent else 50
            rows.append(
                {
                    "状态": "入选" if hit_latest else "候选" if hit_recent else "观察",
                    "评分": score,
                    "代码": code,
                    "名称": code,
                    "策略": strategy_name,
                    "信号日期": signal_date,
                    "收盘价": round(float(latest["close"]), 2),
                    "涨幅%": round(float(latest.get("pct_chg", 0)), 2),
                    "换手率%": round(float(latest.get("turnover_rate", 0)), 2),
                    "数据源": bars.attrs.get("source", "unknown"),
                    "说明": "当日触发" if hit_latest else "近期触发" if hit_recent else "未触发，观察池",
                }
            )
        except Exception:
            continue

    result = pd.DataFrame(rows)
    if not result.empty:
        order = result["状态"].map({"入选": 0, "候选": 1, "观察": 2}).fillna(3)
        result = result.assign(_order=order).sort_values(["_order", "评分", "涨幅%"], ascending=[True, False, False])
        result = result.drop(columns=["_order"]).reset_index(drop=True)
    return result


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
    render_source_warning(provider)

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

    with st.container(border=True):
        panel_title("股票详情", "从选股结果中选择一只股票，查看日线、均线、成交量和最近明细。")
        options = [option_from_result_row(row) for _, row in result.head(120).iterrows()]
        selected_option = st.selectbox("选择股票查看详情", options, key="screen_stock_detail_select")
        selected_code = extract_code_from_option(selected_option)
        selected_name = ""
        matched = result[result["代码"].astype(str) == selected_code]
        if not matched.empty:
            selected_name = str(matched.iloc[0].get("名称", selected_code))
        render_stock_detail(provider, selected_code, selected_name, key="screen_stock_detail")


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


def page_stock_detail() -> None:
    page_header("个股详情", "独立输入股票代码，查看日线走势、均线和成交量", "日线分析", "DETAIL")
    provider = get_provider()
    with st.container(border=True):
        panel_title("股票查询", "支持 000001、600000、300750 等 A 股代码。")
        c1, c2 = st.columns([1, 1])
        with c1:
            code = st.text_input("股票代码", "000001", key="standalone_detail_code")
        with c2:
            name = st.text_input("股票名称备注", "", key="standalone_detail_name")

    with st.container(border=True):
        render_stock_detail(provider, code, name or code, key="standalone_detail")


def page_strategy_library() -> None:
    page_header("策略库", "内置经典指标策略，可作为尾盘战法的对照组", "策略数量：6", "LIB")
    provider = get_provider()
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

    with st.container(border=True):
        panel_title("独立策略选股", "不依赖尾盘六步筛选，可直接选择任意内置策略扫描股票池。")
        c1, c2, c3 = st.columns(3)
        with c1:
            strategy_name = st.selectbox("选择策略", [item["name"] for item in STRATEGY_LIBRARY], key="lib_strategy_name")
            scan_limit = st.slider("扫描股票数量", 20, 500, 120, 20, key="lib_scan_limit")
        with c2:
            end_date = st.date_input("选股日期", date.today(), key="lib_end_date")
            recent_signal_days = st.slider("近期信号窗口", 1, 20, 5, 1, key="lib_signal_days")
        with c3:
            pool_mode = st.segmented_control("股票池", ["默认股票池", "手动股票池"], default="默认股票池", key="lib_pool_mode")
            include_watchlist = st.toggle("显示观察池", False, key="lib_include_watchlist")

        custom_codes = ""
        if pool_mode == "手动股票池":
            custom_codes = st.text_area("股票代码，用逗号分隔", "000001,000002,600000,600519,300750", key="lib_custom_codes")

        strategy_params: dict = {}
        if strategy_name == "杨永兴尾盘六步筛选法":
            st.markdown("**尾盘战法参数**")
            strategy_params["six_step_params"] = make_six_step_params("lib_yang_", intraday_default=False)
        elif strategy_name == "MA均线金叉":
            p1, p2 = st.columns(2)
            with p1:
                strategy_params["fast"] = st.number_input("短均线", 2, 60, 5, 1, key="lib_ma_fast")
            with p2:
                strategy_params["slow"] = st.number_input("长均线", 5, 250, 20, 1, key="lib_ma_slow")
        elif strategy_name == "RSI超卖反弹":
            strategy_params["lower"] = st.number_input("RSI 超卖阈值", 5, 50, 30, 1, key="lib_rsi_lower")

        if st.button("运行独立选股", type="primary", use_container_width=True, key="lib_run_screen"):
            with st.spinner("正在按策略库规则扫描股票池..."):
                if pool_mode == "手动股票池":
                    codes = [part.strip() for part in custom_codes.replace("，", ",").split(",") if part.strip()]
                else:
                    codes = default_history_codes(provider, scan_limit)
                lib_result = screen_strategy_library_from_history(
                    provider,
                    strategy_name,
                    codes,
                    end_date,
                    scan_limit,
                    recent_signal_days,
                    strategy_params,
                    include_watchlist,
                )
            st.session_state["lib_screen_result"] = lib_result
            st.session_state["lib_screen_strategy"] = strategy_name

    lib_result = st.session_state.get("lib_screen_result", pd.DataFrame())
    if not lib_result.empty:
        selected = lib_result[lib_result["状态"] == "入选"]
        candidates = lib_result[lib_result["状态"] != "入选"]
        with st.container(border=True):
            panel_title("独立选股结果", f"{st.session_state.get('lib_screen_strategy', '策略')}：入选 {len(selected)} 只，候选/观察 {len(candidates)} 只")
            st.dataframe(style_result_table(lib_result), use_container_width=True, hide_index=True)
            csv = lib_result.to_csv(index=False).encode("utf-8-sig")
            st.download_button("导出独立选股 CSV", csv, "strategy_library_screen_result.csv", "text/csv", use_container_width=True)

        with st.container(border=True):
            panel_title("股票详情", "从独立选股结果中选择股票，查看该股日线走势。")
            options = [option_from_result_row(row) for _, row in lib_result.head(120).iterrows()]
            selected_option = st.selectbox("选择股票查看详情", options, key="lib_stock_detail_select")
            selected_code = extract_code_from_option(selected_option)
            matched = lib_result[lib_result["代码"].astype(str) == selected_code]
            selected_name = str(matched.iloc[0].get("名称", selected_code)) if not matched.empty else selected_code
            render_stock_detail(provider, selected_code, selected_name, key="lib_stock_detail")
    elif "lib_screen_result" in st.session_state:
        with st.container(border=True):
            st.warning("当前策略和股票池没有筛出结果。可以放宽信号窗口，或开启观察池。")


def page_positions() -> None:
    page_header("持仓监控", "输入持仓，系统按尾盘战法纪律实时给出 卖出 / 警惕 / 持有 信号", "卖点信号", None)
    provider = get_provider()

    with st.container(border=True):
        panel_title("卖出纪律参数", "任一卖出条件触发即提示卖出，警惕信号提示短线转弱。")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            stop_loss = st.number_input("止损%", 0.0, 50.0, 4.0, 0.5, key="pos_stop") / 100
        with c2:
            take_profit = st.number_input("止盈%", 0.0, 100.0, 8.0, 0.5, key="pos_take") / 100
        with c3:
            max_days = st.number_input("最长持有交易日", 1, 30, 3, 1, key="pos_days")
        with c4:
            ma_window = st.number_input("均线止损周期", 3, 60, 5, 1, key="pos_ma")
        with c5:
            check_vwap = st.toggle("盘中均价线预警", True, key="pos_vwap")
        rules = SellRules(
            stop_loss=stop_loss,
            take_profit=take_profit,
            max_holding_days=int(max_days),
            ma_exit_window=int(ma_window),
            check_intraday_vwap=check_vwap,
        )

    with st.container(border=True):
        panel_title("我的持仓", "编辑后自动保存到本地 positions.json，下次打开自动加载。")
        if "positions" not in st.session_state:
            st.session_state["positions"] = load_positions()
        default_rows = st.session_state["positions"] or [{"code": "", "name": "", "cost": 0.0, "buy_date": date.today().isoformat()}]
        edited = st.data_editor(
            pd.DataFrame(default_rows),
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "code": st.column_config.TextColumn("代码", help="如 000001"),
                "name": st.column_config.TextColumn("名称备注"),
                "cost": st.column_config.NumberColumn("成本价", min_value=0.0, format="%.2f"),
                "buy_date": st.column_config.TextColumn("买入日期", help="YYYY-MM-DD"),
            },
            key="pos_editor",
        )
        positions = [row for row in edited.to_dict("records") if str(row.get("code", "")).strip()]
        if positions != st.session_state["positions"]:
            st.session_state["positions"] = positions
            save_positions(positions)

        run_check = st.button("检查卖点信号", type="primary", use_container_width=True, key="pos_check")

    if run_check and positions:
        with st.spinner("正在获取行情并评估持仓..."):
            advices = evaluate_positions(provider, positions, rules)
        render_source_warning(provider)

        sell_count = sum(1 for a in advices if a.action == "卖出")
        warn_count = sum(1 for a in advices if a.action == "警惕")
        metric_cols = st.columns(3)
        with metric_cols[0]:
            metric_tile_colored("建议卖出", str(sell_count), "red" if sell_count else "green")
        with metric_cols[1]:
            metric_tile_colored("警惕", str(warn_count), "amber")
        with metric_cols[2]:
            metric_tile_colored("持有", str(len(advices) - sell_count - warn_count), "green")

        for advice in advices:
            tone = {"卖出": "🔴", "警惕": "🟡", "持有": "🟢"}.get(advice.action, "⚪")
            with st.container(border=True):
                head_cols = st.columns([2, 1, 1, 1, 1])
                with head_cols[0]:
                    st.markdown(f"### {tone} {advice.code} {advice.name} — **{advice.action}**")
                with head_cols[1]:
                    metric_tile_colored("现价", f"{advice.current_price:.2f}", "")
                with head_cols[2]:
                    metric_tile_colored("盈亏", f"{advice.pnl_pct:+.2%}", "green" if advice.pnl_pct >= 0 else "red")
                with head_cols[3]:
                    metric_tile_colored(f"MA{rules.ma_exit_window}", f"{advice.ma_value:.2f}", "blue")
                with head_cols[4]:
                    metric_tile_colored("已持有", f"{advice.holding_days}日", "amber")
                for reason in advice.reasons:
                    st.markdown(f"- {reason}")
                st.caption(f"价格来源：{advice.price_source}；{advice.intraday_note}")
    elif run_check:
        st.info("请先在上方表格填入持仓（代码、成本价、买入日期）。")


def page_portfolio_backtest() -> None:
    page_header("组合回测", "每个历史交易日全池跑六步筛选，按纪律买卖，验证策略真实胜率", "策略验证", "VERIFY")
    provider = get_provider()

    with st.container(border=True):
        panel_title("回测配置", "已建模：滑点、手续费、涨停买不进、跌停卖不出、盘中触发止损止盈。")
        c1, c2, c3 = st.columns(3)
        with c1:
            start_date = st.date_input("开始日期", date.today() - timedelta(days=365), key="pf_start")
            end_date = st.date_input("结束日期", date.today(), key="pf_end")
            initial_cash = st.number_input("初始本金", 50_000.0, 100_000_000.0, 200_000.0, 50_000.0, key="pf_cash")
        with c2:
            max_positions = st.number_input("最大同时持仓数", 1, 20, 5, 1, key="pf_slots")
            stop_loss = st.number_input("止损%", 0.0, 50.0, 4.0, 0.5, key="pf_stop") / 100
            take_profit = st.number_input("止盈%", 0.0, 100.0, 8.0, 0.5, key="pf_take") / 100
        with c3:
            max_holding = st.number_input("最长持有交易日", 1, 30, 3, 1, key="pf_days")
            ma_exit = st.number_input("均线止损周期", 3, 60, 5, 1, key="pf_ma")
            slippage = st.number_input("滑点%", 0.0, 2.0, 0.2, 0.05, key="pf_slip") / 100

        pool_mode = st.segmented_control("股票池", ["自动股票池", "手动股票池"], default="自动股票池", key="pf_pool_mode")
        if pool_mode == "自动股票池":
            pool_size = st.slider("股票池大小（自动取实时快照前 N 只）", 50, 500, 150, 50, key="pf_pool_size")
            custom_codes = ""
        else:
            pool_size = 0
            custom_codes = st.text_area("股票代码，用逗号分隔", "000001,000002,600000,600519,300750", key="pf_codes")

        st.markdown("**六步筛选参数（日线口径）**")
        params = make_six_step_params("pf_six_", intraday_default=False)
        run = st.button("运行组合回测", type="primary", use_container_width=True, key="pf_run")

    if not run:
        st.info(
            "组合回测用日线数据逐日复现六步筛选（量比=当日量/前5日均量，分时强度无法复现故不参与），"
            "回答的核心问题是：**这套选股+买卖纪律历史上到底赚不赚钱、胜率多少**。建议先跑一年、150 只股票池。"
        )
        return

    if pool_mode == "手动股票池":
        codes = [part.strip() for part in custom_codes.replace("，", ",").split(",") if part.strip()]
    else:
        with st.spinner("正在获取股票池..."):
            codes = default_history_codes(provider, pool_size)
    if not codes:
        st.error("股票池为空，无法回测。")
        return

    config = PortfolioConfig(
        initial_cash=initial_cash,
        max_positions=int(max_positions),
        stop_loss=stop_loss,
        take_profit=take_profit,
        max_holding_days=int(max_holding),
        ma_exit_window=int(ma_exit),
        slippage=slippage,
    )
    progress_bar = st.progress(0.0, "准备中...")
    try:
        result = run_portfolio_backtest(
            provider,
            codes,
            start_date,
            end_date,
            params,
            config,
            progress=lambda pct, msg: progress_bar.progress(min(pct, 1.0), msg),
        )
    except Exception as exc:
        progress_bar.empty()
        st.error(f"组合回测失败：{exc}")
        return
    progress_bar.empty()
    render_source_warning(provider)

    metrics = result["metrics"]
    with st.container(border=True):
        panel_title("组合绩效", f"股票池实际可用 {result['universe_size']} 只（{len(result['skipped_codes'])} 只无真实数据被剔除）")
        metric_cols = st.columns(4)
        metric_items = [
            ("总收益率", f"{metrics['总收益率']:.2%}", "green" if metrics["总收益率"] >= 0 else "red"),
            ("年化收益率", f"{metrics['年化收益率']:.2%}", "green" if metrics["年化收益率"] >= 0 else "red"),
            ("最大回撤", f"{metrics['最大回撤']:.2%}", "red"),
            ("夏普比率", f"{metrics['夏普比率']:.2f}", "blue"),
            ("胜率", f"{metrics['胜率']:.2%}", "green" if metrics["胜率"] >= 0.5 else "amber"),
            ("盈亏比", f"{metrics['盈亏比']:.2f}", "amber"),
            ("交易次数", f"{metrics['交易次数']}", ""),
            ("平均单笔收益", f"{metrics['平均单笔收益率%']:.2f}%", "green" if metrics["平均单笔收益率%"] >= 0 else "red"),
        ]
        for idx, (label, value, tone) in enumerate(metric_items):
            with metric_cols[idx % 4]:
                metric_tile_colored(label, value, tone)

    chart_left, chart_right = st.columns([1.35, 1], gap="large")
    with chart_left:
        with st.container(border=True):
            panel_title("组合净值曲线")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=result["equity_curve"]["date"], y=result["equity_curve"]["equity"], mode="lines", name="净值", line=dict(color="#185c55", width=3), fill="tozeroy", fillcolor="rgba(24,92,85,0.12)"))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
            st.plotly_chart(fig, use_container_width=True)
    with chart_right:
        with st.container(border=True):
            panel_title("回撤曲线")
            dd_fig = go.Figure()
            dd_fig.add_trace(go.Scatter(x=result["drawdown_curve"]["date"], y=result["drawdown_curve"]["drawdown"], mode="lines", fill="tozeroy", name="回撤", line=dict(color="#b64b3a", width=3), fillcolor="rgba(182,75,58,0.15)"))
            dd_fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%", plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
            st.plotly_chart(dd_fig, use_container_width=True)

    with st.container(border=True):
        panel_title("交易明细", "逐笔买卖记录，含退出原因，可导出复盘。")
        trades = result["trades"]
        if trades.empty:
            st.warning("回测区间内没有触发任何交易。可放宽筛选参数或扩大股票池。")
        else:
            st.dataframe(trades, use_container_width=True, hide_index=True)
            csv = trades.to_csv(index=False).encode("utf-8-sig")
            st.download_button("导出交易明细 CSV", csv, "portfolio_backtest_trades.csv", "text/csv", use_container_width=True)
            reason_stats = trades.groupby("退出原因").agg(次数=("盈亏", "size"), 平均盈亏=("盈亏", "mean"), 胜率=("盈亏", lambda s: (s > 0).mean())).reset_index()
            st.markdown("**按退出原因统计**")
            st.dataframe(reason_stats, use_container_width=True, hide_index=True)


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
    elif page == "持仓监控":
        page_positions()
    elif page == "组合回测":
        page_portfolio_backtest()
    elif page == "个股详情":
        page_stock_detail()
    elif page == "回测":
        page_backtest()
    elif page == "策略库":
        page_strategy_library()
    else:
        page_risk()


if __name__ == "__main__":
    main()
