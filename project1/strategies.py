"""All allocation strategies, grouped by deliverable."""

from __future__ import annotations

import pandas as pd

from config import Config
from data import MarketData
from signals import (
    breadth_above_trend,
    cross_section_zscore,
    equal_weights,
    first_valid_day,
    inverse_vol_weights,
    mask_tradable,
    rolling_volatility,
    rsi,
    single_ticker_weights,
    sma,
    top_k_mask,
    trailing_return,
)
from simulator import StrategyOutput


# ============================================================================
# Deliverable 3: single-stock strategies (long/cash on one ticker)
# ============================================================================

class MomentumStrategy:
    """Long when the trailing return is positive."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.single_stock
        ticker = config.single_stock_ticker
        mom = trailing_return(data, params.momentum_lookback)[ticker]
        weights = single_ticker_weights(data, ticker, (mom > 0.0).fillna(False))
        return StrategyOutput(
            "Momentum",
            weights,
            first_valid_day([mom]),
            {"ticker": ticker, "lookback": params.momentum_lookback},
        )


class MeanReversionStrategy:
    """Enter after a sharp short-horizon drop, hold for a fixed number of days."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.single_stock
        ticker = config.single_stock_ticker
        recent_return = trailing_return(data, params.mean_reversion_lookback)[ticker]
        trigger = recent_return < params.mean_reversion_entry_return
        position = pd.Series(0.0, index=data.dates)
        days_left = 0
        for day in data.dates:
            if pd.isna(recent_return.loc[day]):
                continue
            if days_left > 0:
                position.loc[day] = 1.0
                days_left -= 1
            elif bool(trigger.loc[day]):
                position.loc[day] = 1.0
                days_left = params.mean_reversion_hold_days - 1
        weights = single_ticker_weights(data, ticker, position > 0.0)
        return StrategyOutput(
            "Mean Reversion",
            weights,
            first_valid_day([recent_return]),
            {
                "ticker": ticker,
                "lookback": params.mean_reversion_lookback,
                "entry_return": params.mean_reversion_entry_return,
                "hold_days": params.mean_reversion_hold_days,
            },
        )


class MaCrossoverStrategy:
    """Long when fast SMA exceeds slow SMA."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.single_stock
        ticker = config.single_stock_ticker
        fast = sma(data, params.ma_short_window)[ticker]
        slow = sma(data, params.ma_long_window)[ticker]
        weights = single_ticker_weights(data, ticker, (fast > slow).fillna(False))
        return StrategyOutput(
            "MA Crossover",
            weights,
            first_valid_day([fast, slow]),
            {
                "ticker": ticker,
                "short": params.ma_short_window,
                "long": params.ma_long_window,
            },
        )


class BollingerStrategy:
    """Enter below the lower Bollinger band, exit at the moving average."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.single_stock
        ticker = config.single_stock_ticker
        middle = sma(data, params.bollinger_window)[ticker]
        std = (
            data.close_filled[ticker]
            .rolling(window=params.bollinger_window, min_periods=params.bollinger_window)
            .std()
        )
        enough_history = (
            data.has_price[ticker]
            .astype(int)
            .rolling(params.bollinger_window)
            .sum()
            .eq(params.bollinger_window)
        )
        std = std.where(enough_history)
        lower = middle - params.bollinger_num_std * std
        close_px = data.close_filled[ticker]
        position = pd.Series(0.0, index=data.dates)
        in_trade = False
        for day in data.dates:
            if pd.isna(lower.loc[day]) or pd.isna(middle.loc[day]):
                continue
            if in_trade and close_px.loc[day] >= middle.loc[day]:
                in_trade = False
            elif (not in_trade) and close_px.loc[day] < lower.loc[day]:
                in_trade = True
            position.loc[day] = float(in_trade)
        weights = single_ticker_weights(data, ticker, position > 0.0)
        return StrategyOutput(
            "Bollinger Reversion",
            weights,
            first_valid_day([middle, lower]),
            {
                "ticker": ticker,
                "window": params.bollinger_window,
                "num_std": params.bollinger_num_std,
            },
        )


class RsiStrategy:
    """Long when RSI dips below entry; exit when RSI rises above exit."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.single_stock
        ticker = config.single_stock_ticker
        rsi_values = rsi(data, ticker, params.rsi_window)
        position = pd.Series(0.0, index=data.dates)
        is_long = False
        for day in data.dates:
            if pd.isna(rsi_values.loc[day]):
                continue
            if is_long and rsi_values.loc[day] >= params.rsi_exit_threshold:
                is_long = False
            elif (not is_long) and rsi_values.loc[day] <= params.rsi_entry_threshold:
                is_long = True
            position.loc[day] = float(is_long)
        weights = single_ticker_weights(data, ticker, position > 0.0)
        return StrategyOutput(
            "RSI Timing",
            weights,
            first_valid_day([rsi_values]),
            {
                "ticker": ticker,
                "window": params.rsi_window,
                "entry": params.rsi_entry_threshold,
                "exit": params.rsi_exit_threshold,
            },
        )


# ============================================================================
# Deliverable 4: cross-sectional momentum portfolio
# ============================================================================

class MomentumPortfolioStrategy:
    """Top-K trailing-return basket; weighting mode is 'equal' or 'inv_vol'."""

    def __init__(self, weighting: str) -> None:
        if weighting not in ("equal", "inv_vol"):
            raise ValueError("weighting must be 'equal' or 'inv_vol'")
        self._weighting = weighting

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.portfolio
        mom = trailing_return(data, params.lookback)
        trend = sma(data, params.trend_window)
        sigma = rolling_volatility(data, params.vol_window)
        eligible = (
            data.close.notna()
            & mom.notna()
            & trend.notna()
            & (mom > 0.0)
            & (data.close_filled > trend)
        )
        picks = top_k_mask(mom, eligible, params.top_k)
        if self._weighting == "equal":
            weights = equal_weights(picks)
            start = first_valid_day([mom, trend])
            name = "Portfolio Momentum (Equal Weight)"
        else:
            picks = picks & sigma.notna()
            weights = inverse_vol_weights(picks, sigma)
            start = first_valid_day([mom, trend, sigma])
            name = "Portfolio Momentum (Inverse Vol)"
        return StrategyOutput(
            name,
            mask_tradable(weights, data),
            start,
            {
                "weighting": self._weighting,
                "lookback": params.lookback,
                "top_k": params.top_k,
                "trend_window": params.trend_window,
                "vol_window": params.vol_window,
            },
        )


# ============================================================================
# Deliverable 5: course benchmarks
# ============================================================================

class SmaBenchmark:
    """Benchmark 1: equal weight every stock with short SMA > long SMA."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.sma_benchmark
        fast = sma(data, params.short_window)
        slow = sma(data, params.long_window)
        mask = (fast > slow) & fast.notna() & slow.notna() & data.close.notna()
        return StrategyOutput(
            "Benchmark 1",
            mask_tradable(equal_weights(mask), data),
            first_valid_day([fast, slow]),
            {"short_window": params.short_window, "long_window": params.long_window},
        )


class MomentumBenchmark:
    """Benchmark 2: top-K by trailing return, equal weighted."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.momentum_benchmark
        mom = trailing_return(data, params.lookback)
        eligible = mom.notna() & data.close.notna()
        picks = top_k_mask(mom, eligible, params.top_k)
        return StrategyOutput(
            "Benchmark 2",
            mask_tradable(equal_weights(picks), data),
            first_valid_day([mom]),
            {"lookback": params.lookback, "top_k": params.top_k},
        )


# ============================================================================
# Deliverable 5: custom alpha strategies
# ============================================================================

class Alpha1Strategy:
    """Breadth-gated, trend-filtered momentum sized by inverse volatility."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.alpha1
        mom = trailing_return(data, params.lookback)
        trend = sma(data, params.trend_window)
        sigma = rolling_volatility(data, params.vol_window)
        breadth = breadth_above_trend(data, params.breadth_window)
        risk_on = breadth > params.breadth_threshold
        eligible = (
            data.close.notna()
            & mom.notna()
            & sigma.notna()
            & trend.notna()
            & (data.close_filled > trend)
            & (mom > 0.0)
        )
        picks = top_k_mask(mom, eligible, params.top_k)
        picks = picks.mul(risk_on, axis=0).fillna(False).astype(bool) & sigma.notna()
        return StrategyOutput(
            "New Strategy 1",
            mask_tradable(inverse_vol_weights(picks, sigma), data),
            first_valid_day([mom, trend, sigma, breadth]),
            {
                "lookback": params.lookback,
                "top_k": params.top_k,
                "vol_window": params.vol_window,
                "trend_window": params.trend_window,
                "breadth_window": params.breadth_window,
                "breadth_threshold": params.breadth_threshold,
            },
        )


class Alpha2Strategy:
    """z-scored momentum minus a short-horizon pullback z-score, breadth-gated."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput:
        params = config.alpha2
        long_return = trailing_return(data, params.lookback)
        short_return = trailing_return(data, params.short_pullback_window)
        score = (
            cross_section_zscore(long_return)
            - params.pullback_weight * cross_section_zscore(short_return)
        )
        trend = sma(data, params.trend_window)
        sigma = rolling_volatility(data, params.vol_window)
        breadth = breadth_above_trend(data, params.breadth_window)
        risk_on = breadth > params.breadth_threshold
        eligible = (
            data.close.notna()
            & score.notna()
            & sigma.notna()
            & trend.notna()
            & (data.close_filled > trend)
        )
        picks = top_k_mask(score, eligible, params.top_k)
        picks = picks.mul(risk_on, axis=0).fillna(False).astype(bool) & sigma.notna()
        return StrategyOutput(
            "New Strategy 2",
            mask_tradable(inverse_vol_weights(picks, sigma), data),
            first_valid_day([score, trend, sigma, breadth, long_return, short_return]),
            {
                "lookback": params.lookback,
                "short_pullback_window": params.short_pullback_window,
                "top_k": params.top_k,
                "vol_window": params.vol_window,
                "trend_window": params.trend_window,
                "breadth_window": params.breadth_window,
                "breadth_threshold": params.breadth_threshold,
                "pullback_weight": params.pullback_weight,
            },
        )
