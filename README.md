# 杨永兴尾盘战法量化系统

一个基于 Python + Streamlit 的 A 股量化选股与回测平台，内置“六步筛选法”、经典技术指标策略、绩效分析、图表展示和 CSV 导出。

> 风险提示：本系统仅用于学习研究，不构成任何投资建议。市场有风险，投资需谨慎。

## 功能概览

- 策略说明页：展示杨永兴六步筛选法规则。
- 选股页：支持参数调整、自动选股、结果导出。
- 个股详情页：支持独立输入股票代码，查看日 K、MA 均线、成交量和最近日线明细。
- 回测页：支持股票代码、资金、手续费、时间区间和策略参数配置。
- 策略库页：内置 MA、RSI、MACD、布林带、KDJ 等经典策略，并支持独立策略选股。
- 风险提示页：说明模型风险、数据风险、交易风险。

## 数据源说明

项目按 `a-stock-data` 的思路实现了数据源适配层，并加入多源自动兜底：

- 东方财富：主数据源，支持实时快照、历史 K 线、分时数据。
- 腾讯行情：备用数据源，支持实时快照、历史 K 线。
- 新浪行情：备用数据源，支持实时快照、分时兜底。
- 演示数据：离线兜底，确保页面、选股和回测流程可以直接运行。

系统请求顺序为：东方财富 -> 腾讯行情 / 新浪行情 -> 演示数据。选股页会展示最近命中的数据源和数据源能力矩阵。

## 安装依赖

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 启动系统

```bash
streamlit run app.py
```

默认浏览器会打开本地地址。如果没有自动打开，请访问终端显示的 Local URL。

## 使用 Docker 启动

```bash
docker compose up --build
```

启动后访问：

```text
http://localhost:8501
```

停止服务：

```bash
docker compose down
```

## 项目结构

```text
.
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── src
    ├── __init__.py
    ├── backtester.py
    ├── data_provider.py
    ├── indicators.py
    └── strategies.py
```

## 后续扩展建议

- 将 `a-stock-data/SKILL.md` 中的涨停池、资金流、龙虎榜、题材归因端点接入 `src/data_provider.py`。
- 增加数据库缓存，减少实时接口请求压力。
- 增加多股票组合回测、滑点模型、停牌处理和涨跌停无法成交处理。
