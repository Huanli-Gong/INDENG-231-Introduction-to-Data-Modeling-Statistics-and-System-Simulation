"""Load Nasdaq-100 daily OHLCV CSV into aligned wide panels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

_REQUIRED_COLUMNS = ("ticker", "date", "open", "high", "low", "close", "volume")


@dataclass
class MarketData:
    """Wide OHLCV panels indexed by trading day x ticker."""

    long_form: pd.DataFrame
    close: pd.DataFrame          # NaN where the stock did not trade that day
    close_filled: pd.DataFrame   # forward-filled close for valuation
    daily_returns: pd.DataFrame
    has_price: pd.DataFrame
    tradable: pd.DataFrame
    dates: pd.DatetimeIndex
    tickers: list[str]
    full_history_tickers: list[str]


def _pivot(long_form: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        long_form.pivot(index="date", columns="ticker", values=column)
        .sort_index()
        .sort_index(axis=1)
    )


def load_market_data(path: str | Path) -> MarketData:
    path = Path(path)
    frame = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in _REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    frame = frame[list(_REQUIRED_COLUMNS)].sort_values(["date", "ticker"]).reset_index(drop=True)

    close = _pivot(frame, "close")
    close_filled = close.ffill()
    has_price = close.notna()
    tradable = has_price.copy()
    daily_returns = close.pct_change(fill_method=None).fillna(0.0)

    counts = has_price.sum(axis=0)
    full_length = int(counts.max())
    full_history_tickers = sorted(counts[counts == full_length].index.tolist())

    return MarketData(
        long_form=frame,
        close=close,
        close_filled=close_filled,
        daily_returns=daily_returns,
        has_price=has_price,
        tradable=tradable,
        dates=close.index,
        tickers=close.columns.tolist(),
        full_history_tickers=full_history_tickers,
    )


def summarize_market_data(data: MarketData) -> dict[str, Any]:
    return {
        "num_rows": int(len(data.long_form)),
        "num_tickers": int(len(data.tickers)),
        "num_trading_days": int(len(data.dates)),
        "start_date": data.dates[0],
        "end_date": data.dates[-1],
        "num_full_history_tickers": int(len(data.full_history_tickers)),
        "fields": ["open", "high", "low", "close", "volume"],
    }
