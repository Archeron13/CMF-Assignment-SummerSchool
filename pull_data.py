from __future__ import annotations

import re
import time
from enum import StrEnum
from pathlib import Path

import ccxt
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential


DATA_DIR = Path("data")
OHLCV_COLUMNS = ["timestamp", "datetime", "open", "high", "low", "close", "volume"]


class Timeframe(StrEnum):
    ONE_MINUTE = "1m"
    THREE_MINUTES = "3m"
    FIVE_MINUTES = "5m"
    FIFTEEN_MINUTES = "15m"
    THIRTY_MINUTES = "30m"
    ONE_HOUR = "1h"
    TWO_HOURS = "2h"
    FOUR_HOURS = "4h"
    SIX_HOURS = "6h"
    EIGHT_HOURS = "8h"
    TWELVE_HOURS = "12h"
    ONE_DAY = "1d"
    THREE_DAYS = "3d"
    ONE_WEEK = "1w"
    ONE_MONTH = "1M"


class ExchangeName(StrEnum):
    BINANCE = "binance"
    BITFINEX = "bitfinex"
    BITGET = "bitget"
    BITSTAMP = "bitstamp"
    BYBIT = "bybit"
    COINBASE = "coinbase"
    GATEIO = "gateio"
    HTX = "htx"
    KRAKEN = "kraken"
    KUCOIN = "kucoin"
    MEXC = "mexc"
    OKX = "okx"


class PullConfig(BaseModel):
    pair: str = Field(min_length=1)
    timeframe: Timeframe = Timeframe.FIFTEEN_MINUTES
    months: int = Field(default=12, ge=1)
    exchange: ExchangeName = ExchangeName.BINANCE

    @field_validator("pair")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be empty")
        return value


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _build_exchange(exchange_name: ExchangeName) -> ccxt.Exchange:
    exchange_id = exchange_name.lower().strip()
    if not hasattr(ccxt, exchange_id):
        raise ValueError(f"Unsupported ccxt exchange: {exchange_name}")

    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})
    if not exchange.has.get("fetchOHLCV"):
        raise ValueError(f"Exchange does not support OHLCV fetching: {exchange_name}")
    return exchange


def _desired_start_ms(months: int) -> int:
    start = pd.Timestamp.now(tz="UTC") - pd.DateOffset(months=months)
    return int(start.timestamp() * 1000)


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    missing = set(OHLCV_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Existing file {path} is missing columns: {sorted(missing)}")

    df = df[OHLCV_COLUMNS].copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


def _rows_to_frame(rows: list[list[float | int]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = df["timestamp"].astype("int64")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df[OHLCV_COLUMNS]


@retry(
    retry=retry_if_exception_type((ccxt.NetworkError, ccxt.RequestTimeout, ccxt.ExchangeNotAvailable, ccxt.DDoSProtection)),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    reraise=True,
)
def _safe_fetch_ohlcv(
    exchange: ccxt.Exchange,
    pair: str,
    timeframe: Timeframe,
    since: int,
    limit: int,
) -> list[list[float | int]]:
    return exchange.fetch_ohlcv(pair, timeframe=timeframe.value, since=since, limit=limit)


def _fetch_range(
    exchange: ccxt.Exchange,
    pair: str,
    timeframe: Timeframe,
    start_ms: int,
    end_ms: int,
    timeframe_ms: int,
) -> pd.DataFrame:
    rows: list[list[float | int]] = []
    since = start_ms
    limit = 1000

    while since <= end_ms:
        batch = _safe_fetch_ohlcv(exchange, pair, timeframe, since, limit)
        if not batch:
            break

        filtered = [row for row in batch if start_ms <= int(row[0]) <= end_ms]
        rows.extend(filtered)

        last_ts = int(batch[-1][0])
        next_since = last_ts + timeframe_ms
        if next_since <= since:
            break
        since = next_since

        if since > int(time.time() * 1000):
            break

    return _rows_to_frame(rows)


def _missing_ranges(existing: pd.DataFrame, start_ms: int, end_ms: int, timeframe_ms: int) -> list[tuple[int, int]]:
    if existing.empty:
        return [(start_ms, end_ms)]

    first_ts = int(existing["timestamp"].min())
    last_ts = int(existing["timestamp"].max())
    ranges: list[tuple[int, int]] = []

    if start_ms < first_ts:
        ranges.append((start_ms, first_ts - timeframe_ms))

    next_after_existing = last_ts + timeframe_ms
    if next_after_existing <= end_ms:
        ranges.append((next_after_existing, end_ms))

    return [(start, end) for start, end in ranges if start <= end]


def pull_data(
    pair: str,
    timeframe: Timeframe | str = Timeframe.FIFTEEN_MINUTES,
    months: int = 12,
    exchange: ExchangeName | str = ExchangeName.BINANCE,
) -> Path:
    config = PullConfig(pair=pair, timeframe=timeframe, months=months, exchange=exchange)
    client = _build_exchange(config.exchange)

    client.load_markets()
    if config.pair not in client.markets:
        raise ValueError(f"Pair {config.pair!r} is not available on {client.id}")

    timeframe_ms = int(client.parse_timeframe(config.timeframe.value) * 1000)
    start_ms = _desired_start_ms(config.months)
    end_ms = int(time.time() * 1000)

    output_dir = DATA_DIR / _safe_name(client.id)
    output_path = output_dir / f"{_safe_name(config.pair)}_{_safe_name(config.timeframe.value)}.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = _read_existing(output_path)
    fetched_frames = [
        _fetch_range(client, config.pair, config.timeframe, start, end, timeframe_ms)
        for start, end in _missing_ranges(existing, start_ms, end_ms, timeframe_ms)
    ]

    frames = [existing, *fetched_frames]
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OHLCV_COLUMNS)
    if not merged.empty:
        merged = merged.drop_duplicates(subset=["timestamp"], keep="last")
        merged = merged.sort_values("timestamp")
        merged = merged[merged["timestamp"] >= start_ms]
        merged["datetime"] = pd.to_datetime(merged["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        merged = merged[OHLCV_COLUMNS]

    merged.to_csv(output_path, index=False)
    return output_path
