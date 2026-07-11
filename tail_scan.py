"""尾盘定时选股 + 推送。

每个交易日 14:35 左右运行（配合 Windows 计划任务，见 tools/register_tail_scan_task.ps1），
跑一遍杨永兴六步筛选，把入选结果推送到 Server酱 / 钉钉 / 企业微信，并保存 CSV 到 scans/。

用法：
    python tail_scan.py                 # 正常运行（非交易日/数据源降级会拒绝推送选股结果）
    python tail_scan.py --force         # 跳过交易日检查（调试用）
    python tail_scan.py --dry-run       # 只打印不推送

推送配置（三选一或全配，留空则跳过该渠道）：scan_config.json
    {
      "serverchan_key": "SCT...",           # https://sct.ftqq.com 微信推送
      "dingtalk_webhook": "https://oapi.dingtalk.com/robot/send?access_token=...",
      "wecom_webhook": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=..."
    }
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_provider import AStockDataProvider
from src.strategies import SixStepParams, screen_six_step_with_diagnostics

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "scan_config.json"
SCAN_DIR = PROJECT_DIR / "scans"


def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[warn] 读取 {CONFIG_PATH.name} 失败：{exc}")
    return {}


def push_serverchan(key: str, title: str, body: str) -> None:
    resp = requests.post(f"https://sctapi.ftqq.com/{key}.send", data={"title": title, "desp": body}, timeout=10)
    print(f"[push] Server酱: {resp.status_code}")


def push_dingtalk(webhook: str, title: str, body: str) -> None:
    payload = {"msgtype": "markdown", "markdown": {"title": title, "text": f"### {title}\n\n{body}"}}
    resp = requests.post(webhook, json=payload, timeout=10)
    print(f"[push] 钉钉: {resp.status_code} {resp.text[:100]}")


def push_wecom(webhook: str, title: str, body: str) -> None:
    payload = {"msgtype": "markdown", "markdown": {"content": f"### {title}\n{body}"}}
    resp = requests.post(webhook, json=payload, timeout=10)
    print(f"[push] 企业微信: {resp.status_code} {resp.text[:100]}")


def push_all(config: dict, title: str, body: str, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] 标题：{title}\n{body}")
        return
    pushed = False
    if config.get("serverchan_key"):
        push_serverchan(config["serverchan_key"], title, body)
        pushed = True
    if config.get("dingtalk_webhook"):
        push_dingtalk(config["dingtalk_webhook"], title, body)
        pushed = True
    if config.get("wecom_webhook"):
        push_wecom(config["wecom_webhook"], title, body)
        pushed = True
    if not pushed:
        print("[info] 未配置推送渠道（scan_config.json），结果仅打印：")
        print(f"{title}\n{body}")


def format_result(result: pd.DataFrame, source_message: str) -> str:
    selected = result[result["状态"] == "入选"] if not result.empty else pd.DataFrame()
    lines = [f"数据源：{source_message}", ""]
    if selected.empty:
        lines.append("今日六步筛选**无入选股票**。")
        candidates = result[result["状态"] == "候选"].head(5) if not result.empty else pd.DataFrame()
        if not candidates.empty:
            lines.append("")
            lines.append("接近入选的候选（供参考）：")
            for _, row in candidates.iterrows():
                lines.append(f"- {row['代码']} {row['名称']} 涨幅{row['涨幅%']:.1f}% 评分{row['评分']}（{row['未入选原因']}）")
    else:
        lines.append(f"**入选 {len(selected)} 只**（按评分排序）：")
        lines.append("")
        for _, row in selected.head(10).iterrows():
            unverified = row.get("数据未验证项", "无")
            tail = f" ⚠未验证:{unverified}" if unverified not in ("无", "", None) else ""
            lines.append(
                f"- **{row['代码']} {row['名称']}** 现价{row['最新价']} 涨幅{row['涨幅%']:.1f}% "
                f"量比{row['量比']} 换手{row['换手率%']}% 评分{row['评分']}{tail}"
            )
        lines.append("")
        lines.append("买点：14:45 前确认分时仍强（价在均价线上方）后买入。")
        lines.append("卖点纪律：-4%止损 / +8%止盈 / 跌破MA5 / 持有满3日，任一触发即卖。")
    lines.append("")
    lines.append("_仅量化信号，不构成投资建议。_")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="尾盘六步筛选定时扫描")
    parser.add_argument("--force", action="store_true", help="跳过交易日/时段检查")
    parser.add_argument("--dry-run", action="store_true", help="只打印不推送")
    parser.add_argument("--market-limit", type=int, default=5000, help="扫描股票数量")
    parser.add_argument("--max-candidates", type=int, default=120, help="进入验证的候选数量")
    args = parser.parse_args()

    now = datetime.now()
    if not args.force and now.weekday() >= 5:
        print("[skip] 周末，不运行。")
        return 0

    config = load_config()
    provider = AStockDataProvider()
    params = SixStepParams(require_intraday_strength=True)

    print(f"[run] {now:%Y-%m-%d %H:%M:%S} 开始尾盘扫描...")
    result, diagnostics = screen_six_step_with_diagnostics(
        provider,
        params,
        max_candidates=args.max_candidates,
        market_limit=args.market_limit,
        include_near_misses=True,
    )
    print(diagnostics.to_string(index=False))

    source = provider.last_status.source
    title = f"尾盘选股 {now:%m-%d}"
    if source in ("demo", "sina"):
        # 数据源降级时绝不推送选股结果，防止按假数据/半验证数据下单。
        body = f"⚠️ 数据源已降级（{provider.last_status.message}），本次选股结果不可信，已取消推送。请人工核实行情接口。"
        push_all(config, f"{title}（数据源异常）", body, args.dry_run)
        return 1

    SCAN_DIR.mkdir(exist_ok=True)
    csv_path = SCAN_DIR / f"scan_{now:%Y%m%d_%H%M}.csv"
    if not result.empty:
        result.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[save] {csv_path}")

    body = format_result(result, provider.last_status.message)
    selected_count = int((result["状态"] == "入选").sum()) if not result.empty else 0
    push_all(config, f"{title}：入选 {selected_count} 只", body, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
