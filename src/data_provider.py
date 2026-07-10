from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable

import numpy as np
import pandas as pd
import requests


EASTMONEY_TOKEN = "bd1d9ddb04089700cf9c27f6f7426281"


@dataclass(frozen=True)
class IntradaySignal:
    passed: bool
    above_vwap_ratio: float
    high_after_1430: bool
    support_held: bool
    note: str


@dataclass(frozen=True)
class DataSourceStatus:
    source: str
    message: str


class AStockDataProvider:
    """A-stock data adapter with Eastmoney live data and deterministic demo fallback."""

    def __init__(self, timeout: int = 8) -> None:
        self.timeout = timeout
        self.last_status = DataSourceStatus("unknown", "尚未请求数据")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
                ),
                "Referer": "https://quote.eastmoney.com/",
            }
        )

    def fetch_market_snapshot(self, limit: int = 5000) -> pd.DataFrame:
        url = "https://push2.eastmoney.com/api/qt/clist/get"
        try:
            rows: list[dict] = []
            page_size = 100
            pages = max(1, int(np.ceil(limit / page_size)))
            for page in range(1, pages + 1):
                params = {
                    "pn": page,
                    "pz": page_size,
                    "po": 1,
                    "np": 1,
                    "ut": EASTMONEY_TOKEN,
                    "fltt": 2,
                    "invt": 2,
                    "fid": "f3",
                    "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
                    "fields": "f12,f14,f2,f3,f4,f5,f6,f7,f8,f10,f20,f21,f22,f23",
                }
                payload = self.session.get(url, params=params, timeout=self.timeout).json()
                page_rows = payload.get("data", {}).get("diff") or []
                if not page_rows:
                    break
                rows.extend(page_rows)
                if len(rows) >= limit:
                    break

            if not rows:
                raise ValueError("empty market snapshot")

            data = pd.DataFrame(rows[:limit]).rename(
                columns={
                    "f12": "code",
                    "f14": "name",
                    "f2": "close",
                    "f3": "pct_chg",
                    "f4": "change",
                    "f5": "volume",
                    "f6": "amount",
                    "f7": "amplitude",
                    "f8": "turnover_rate",
                    "f10": "volume_ratio",
                    "f20": "total_market_value",
                    "f21": "float_market_value",
                    "f22": "speed",
                    "f23": "pb",
                }
            )
            result = self._normalise_snapshot(data)
            result.attrs["source"] = "eastmoney"
            self.last_status = DataSourceStatus("eastmoney", f"东方财富实时快照，已获取 {len(result)} 只股票")
            return result
        except Exception as exc:
            result = self._demo_snapshot(limit=min(limit, 500))
            result.attrs["source"] = "demo"
            self.last_status = DataSourceStatus("demo", f"实时数据不可用，已切换演示数据：{exc}")
            return result

    def fetch_daily_bars(self, code: str, start: date | str, end: date | str) -> pd.DataFrame:
        url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        params = {
            "secid": self._secid(code),
            "ut": EASTMONEY_TOKEN,
            "klt": 101,
            "fqt": 1,
            "beg": self._date_to_ymd(start),
            "end": self._date_to_ymd(end),
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        }
        try:
            payload = self.session.get(url, params=params, timeout=self.timeout).json()
            klines = payload.get("data", {}).get("klines") or []
            if not klines:
                raise ValueError("empty kline")
            records = [line.split(",") for line in klines]
            data = pd.DataFrame(
                records,
                columns=[
                    "date",
                    "open",
                    "close",
                    "high",
                    "low",
                    "volume",
                    "amount",
                    "amplitude",
                    "pct_chg",
                    "change",
                    "turnover_rate",
                ],
            )
            data["date"] = pd.to_datetime(data["date"])
            numeric_cols = [c for c in data.columns if c != "date"]
            data[numeric_cols] = data[numeric_cols].apply(pd.to_numeric, errors="coerce")
            data["code"] = code
            result = data.dropna(subset=["close"]).reset_index(drop=True)
            result.attrs["source"] = "eastmoney"
            return result
        except Exception:
            result = self._demo_daily_bars(code, start, end)
            result.attrs["source"] = "demo"
            return result

    def fetch_intraday_bars(self, code: str) -> pd.DataFrame:
        url = "https://push2his.eastmoney.com/api/qt/stock/trends2/get"
        params = {
            "secid": self._secid(code),
            "fields1": "f1,f2,f3,f4,f5,f6,f7,f8",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
            "iscr": 0,
            "iscca": 0,
            "ndays": 1,
        }
        try:
            payload = self.session.get(url, params=params, timeout=self.timeout).json()
            trends = payload.get("data", {}).get("trends") or []
            if not trends:
                raise ValueError("empty intraday")
            records = [line.split(",") for line in trends]
            data = pd.DataFrame(
                records,
                columns=["datetime", "price", "volume", "amount", "avg_price", "unknown1", "unknown2", "unknown3"],
            )
            data["datetime"] = pd.to_datetime(data["datetime"])
            for col in ["price", "volume", "amount", "avg_price"]:
                data[col] = pd.to_numeric(data[col], errors="coerce")
            result = data.dropna(subset=["price", "avg_price"]).reset_index(drop=True)
            result.attrs["source"] = "eastmoney"
            return result
        except Exception:
            result = self._demo_intraday_bars(code)
            result.attrs["source"] = "demo"
            return result

    def intraday_strength(self, code: str) -> IntradaySignal:
        data = self.fetch_intraday_bars(code)
        if data.empty or len(data) < 30:
            return IntradaySignal(False, 0, False, False, "分时数据不足")

        above_vwap_ratio = float((data["price"] >= data["avg_price"]).mean())
        cutoff = data["datetime"].dt.time >= datetime.strptime("14:30", "%H:%M").time()
        high_until_1430 = data.loc[~cutoff, "price"].max()
        high_after_1430 = bool((data.loc[cutoff, "price"] > high_until_1430).any()) if cutoff.any() else False

        support = data["avg_price"].rolling(20, min_periods=5).mean()
        after_refresh = data.loc[cutoff].copy()
        after_support = support.loc[after_refresh.index] if not after_refresh.empty else pd.Series(dtype=float)
        support_held = bool((after_refresh["price"] >= after_support * 0.995).all()) if not after_refresh.empty else False
        passed = above_vwap_ratio >= 0.85 and high_after_1430 and support_held
        note = "通过" if passed else "未通过"
        if data.attrs.get("source") == "demo":
            note += "（演示分时）"
        return IntradaySignal(passed, above_vwap_ratio, high_after_1430, support_held, note)

    def _normalise_snapshot(self, data: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [
            "close",
            "pct_chg",
            "change",
            "volume",
            "amount",
            "amplitude",
            "turnover_rate",
            "volume_ratio",
            "total_market_value",
            "float_market_value",
            "speed",
            "pb",
        ]
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data["total_market_value_billion"] = data["total_market_value"] / 100_000_000
        data["float_market_value_billion"] = data["float_market_value"] / 100_000_000
        return data.dropna(subset=["code", "close", "pct_chg"]).reset_index(drop=True)

    def _secid(self, code: str) -> str:
        clean = code.strip().upper().replace(".SH", "").replace(".SZ", "")
        market = 1 if clean.startswith(("6", "9")) else 0
        return f"{market}.{clean}"

    def _date_to_ymd(self, value: date | str) -> str:
        if isinstance(value, str):
            return value.replace("-", "")
        return value.strftime("%Y%m%d")

    def _demo_snapshot(self, limit: int) -> pd.DataFrame:
        rng = np.random.default_rng(20260710)
        codes = self._demo_codes(limit)
        data = pd.DataFrame(
            {
                "code": codes,
                "name": [f"演示股票{i + 1:03d}" for i in range(len(codes))],
                "close": rng.uniform(8, 58, len(codes)).round(2),
                "pct_chg": rng.uniform(-2, 7, len(codes)).round(2),
                "change": rng.uniform(-1, 3, len(codes)).round(2),
                "volume": rng.integers(50_000, 3_000_000, len(codes)),
                "amount": rng.uniform(50_000_000, 1_800_000_000, len(codes)).round(0),
                "amplitude": rng.uniform(2, 11, len(codes)).round(2),
                "turnover_rate": rng.uniform(2, 15, len(codes)).round(2),
                "volume_ratio": rng.uniform(0.5, 3.2, len(codes)).round(2),
                "total_market_value": rng.uniform(30, 420, len(codes)) * 100_000_000,
                "float_market_value": rng.uniform(20, 280, len(codes)) * 100_000_000,
                "speed": rng.uniform(-1, 2, len(codes)).round(2),
                "pb": rng.uniform(0.8, 7, len(codes)).round(2),
            }
        )
        return self._normalise_snapshot(data)

    def _demo_daily_bars(self, code: str, start: date | str, end: date | str) -> pd.DataFrame:
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        dates = pd.bdate_range(start_dt, end_dt)
        if len(dates) < 2:
            dates = pd.bdate_range(end=end_dt, periods=120)
        seed = int("".join(filter(str.isdigit, code))[-6:] or 1)
        rng = np.random.default_rng(seed)
        drift = rng.normal(0.0004, 0.0008, len(dates))
        shock = rng.normal(0, 0.022, len(dates))
        close = 20 * np.exp(np.cumsum(drift + shock))
        if len(close) > 12:
            limit_idx = max(1, len(close) - 20)
            close[limit_idx] = close[limit_idx - 1] * 1.101
        open_ = close * (1 + rng.normal(0, 0.01, len(dates)))
        high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.035, len(dates)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.035, len(dates)))
        pct_chg = pd.Series(close).pct_change().fillna(0) * 100
        turnover = rng.uniform(2, 14, len(dates))
        volume = rng.integers(80_000, 2_500_000, len(dates))
        amount = volume * close * 100
        return pd.DataFrame(
            {
                "date": dates,
                "open": open_.round(2),
                "close": close.round(2),
                "high": high.round(2),
                "low": low.round(2),
                "volume": volume,
                "amount": amount.round(0),
                "amplitude": ((high - low) / close * 100).round(2),
                "pct_chg": pct_chg.round(2),
                "change": pd.Series(close).diff().fillna(0).round(2),
                "turnover_rate": turnover.round(2),
                "code": code,
            }
        )

    def _demo_intraday_bars(self, code: str) -> pd.DataFrame:
        seed = int("".join(filter(str.isdigit, code))[-6:] or 1) + 99
        rng = np.random.default_rng(seed)
        day = pd.Timestamp.today().normalize()
        times = list(pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=121, freq="min"))
        times += list(pd.date_range(day + pd.Timedelta(hours=13), periods=121, freq="min"))
        base = 18 + seed % 20
        trend = np.linspace(0, 0.9, len(times))
        noise = rng.normal(0, 0.05, len(times)).cumsum() / 8
        late_push = np.zeros(len(times))
        start = int(len(times) * 0.85)
        late_push[start:] = np.linspace(0, 0.55, len(times) - start)
        price = base + trend + noise + late_push
        avg_price = pd.Series(price).expanding().mean().to_numpy() * 0.998
        return pd.DataFrame(
            {
                "datetime": times,
                "price": price.round(2),
                "volume": rng.integers(1000, 60000, len(times)),
                "amount": (price * rng.integers(1000, 60000, len(times)) * 100).round(0),
                "avg_price": avg_price.round(2),
            }
        )

    def _demo_codes(self, limit: int) -> list[str]:
        prefixes = ["000", "001", "002", "300", "600", "601", "603", "605"]
        codes: list[str] = []
        for prefix in prefixes:
            for i in range(1, 1000):
                codes.append(f"{prefix}{i:03d}")
                if len(codes) >= limit:
                    return codes
        return codes


def trading_days_between(start: date, end: date) -> int:
    return len(pd.bdate_range(start, end))


def ensure_iterable_codes(codes: str | Iterable[str]) -> list[str]:
    if isinstance(codes, str):
        return [part.strip() for part in codes.replace("，", ",").split(",") if part.strip()]
    return [str(code).strip() for code in codes if str(code).strip()]
