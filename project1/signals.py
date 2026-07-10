"""Signals and weight construction for daily-close strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import MarketData


# ----- Signal math ------------------------------------------------------------

def sma(data: MarketData, window: int) -> pd.DataFrame:
    rolled = data.close_filled.rolling(window=window, min_periods=window).mean()
    enough_history = (
        data.has_price.astype(int)
        .rolling(window=window, min_periods=window)
        .sum()
        .eq(window)
    )
    return rolled.where(enough_history)


def trailing_return(data: MarketData, days: int) -> pd.DataFrame:
    r = data.close_filled.div(data.close_filled.shift(days)).sub(1.0)
    ok = data.has_price & data.has_price.shift(days, fill_value=False)
    return r.where(ok)


def rolling_volatility(data: MarketData, window: int) -> pd.DataFrame:
    sigma = data.daily_returns.rolling(window=window, min_periods=window).std()
    ok = (
        data.has_price.astype(int)
        .rolling(window=window + 1, min_periods=window + 1)
        .sum()
        .eq(window + 1)
    )
    return sigma.where(ok)


def rsi(data: MarketData, ticker: str, window: int) -> pd.Series:
    px = data.close_filled[ticker]
    delta = px.diff()
    avg_gain = delta.clip(lower=0.0).rolling(window=window, min_periods=window).mean()
    avg_loss = (-delta.clip(upper=0.0)).rolling(window=window, min_periods=window).mean()
    rs = avg_gain.div(avg_loss.replace(0.0, np.nan))
    out = 100.0 - (100.0 / (1.0 + rs))
    enough_history = (
        data.has_price[ticker].astype(int).rolling(window + 1).sum().eq(window + 1)
    )
    return out.where(enough_history)


def cross_section_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    mu = frame.mean(axis=1)
    sd = frame.std(axis=1).replace(0.0, np.nan)
    return frame.sub(mu, axis=0).div(sd, axis=0)


def breadth_above_trend(data: MarketData, trend_window: int) -> pd.Series:
    trend = sma(data, trend_window)
    eligible = data.close.notna() & trend.notna()
    num = ((data.close_filled > trend) & eligible).sum(axis=1)
    den = eligible.sum(axis=1).replace(0, np.nan)
    return num.div(den)


def top_k_mask(scores: pd.DataFrame, eligible: pd.DataFrame, k: int) -> pd.DataFrame:
    masked = scores.where(eligible)
    ranks = masked.rank(axis=1, method="first", ascending=False)
    return ((ranks <= k) & eligible).fillna(False)


def first_valid_day(items: list[pd.Series | pd.DataFrame]) -> pd.Timestamp:
    """First common date where every input has at least one non-NaN value."""
    starts: list[pd.Timestamp] = []
    for obj in items:
        idx = obj.dropna().index if isinstance(obj, pd.Series) else obj.dropna(how="all").index
        if len(idx):
            starts.append(pd.Timestamp(idx[0]))
    if not starts:
        raise ValueError("Could not infer first valid date from inputs.")
    return max(starts)


# ----- Weight construction ----------------------------------------------------

def equal_weights(mask: pd.DataFrame) -> pd.DataFrame:
    """Equal weight across the True columns in each row."""
    selected = mask.fillna(False).astype(bool)
    count = selected.sum(axis=1).replace(0, np.nan)
    return selected.div(count, axis=0).fillna(0.0).astype(float)


def inverse_vol_weights(mask: pd.DataFrame, sigma: pd.DataFrame) -> pd.DataFrame:
    """Inverse-volatility weight across True columns; rows normalize to 1 when non-empty."""
    selected = mask.fillna(False).astype(bool)
    inv = (1.0 / sigma.replace(0.0, np.nan)).where(selected)
    denom = inv.abs().sum(axis=1).replace(0.0, np.nan)
    return inv.div(denom, axis=0).fillna(0.0)


def clip_long_only(weights: pd.DataFrame) -> pd.DataFrame:
    """Clip negatives to 0 and scale each row down to a gross of at most 1."""
    x = weights.clip(lower=0.0).fillna(0.0)
    gross = x.sum(axis=1)
    return x.div(gross.where(gross > 1.0, 1.0).replace(0.0, 1.0), axis=0).fillna(0.0)


def clip_long_only_row(row: pd.Series) -> pd.Series:
    return clip_long_only(row.to_frame().T).iloc[0]


def single_ticker_weights(
    data: MarketData, ticker: str, long_signal: pd.Series
) -> pd.DataFrame:
    """Project a 0/1 long signal on one ticker into a full weight panel."""
    weights = pd.DataFrame(0.0, index=data.dates, columns=data.tickers)
    masked = long_signal.astype(float).where(data.tradable[ticker], 0.0)
    weights.loc[masked.index, ticker] = masked
    return weights


def mask_tradable(weights: pd.DataFrame, data: MarketData) -> pd.DataFrame:
    return weights.where(data.tradable, 0.0)
