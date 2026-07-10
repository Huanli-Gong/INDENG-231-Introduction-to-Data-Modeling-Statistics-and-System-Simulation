"""Daily-close backtest simulator with share/cash accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from config import Config
from data import MarketData
from signals import clip_long_only, clip_long_only_row


@dataclass
class StrategyOutput:
    """Target-weight panel a strategy hands to the simulator."""

    name: str
    target_weights: pd.DataFrame
    first_trade_date: pd.Timestamp
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktestResult:
    name: str
    nav: pd.Series
    daily_returns: pd.Series
    drawdown: pd.Series
    turnover: pd.Series
    exposure: pd.Series
    cash_weight: pd.Series
    first_trade_date: pd.Timestamp
    params: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Strategy(Protocol):
    """Anything that can emit a daily target-weight panel."""

    def build(self, data: MarketData, config: Config) -> StrategyOutput: ...


class Backtester:
    """Simulate a strategy via daily close marks and full long-only rebalances."""

    def __init__(self, cost_bps: float = 0.0, initial_cash: float = 1.0) -> None:
        self.cost_bps = float(cost_bps)
        self.initial_cash = float(initial_cash)

    def run(
        self,
        strategy_output: StrategyOutput,
        close: pd.DataFrame,
        close_filled: pd.DataFrame,
    ) -> BacktestResult:
        targets = strategy_output.target_weights.reindex(
            index=close.index, columns=close.columns, fill_value=0.0
        )
        targets = clip_long_only(targets)

        nav, daily, dd, turnover, exposure, cash_w = self._walk(
            targets=targets,
            close=close,
            close_for_valuation=close_filled.reindex_like(close),
        )
        data_start = close.dropna(how="all").index[0]
        start = max(pd.Timestamp(strategy_output.first_trade_date), data_start)
        return BacktestResult(
            name=strategy_output.name,
            nav=nav.loc[start:],
            daily_returns=daily.loc[start:],
            drawdown=dd.loc[start:],
            turnover=turnover.loc[start:],
            exposure=exposure.loc[start:],
            cash_weight=cash_w.loc[start:],
            first_trade_date=start,
            params=strategy_output.params,
        )

    def _walk(
        self,
        targets: pd.DataFrame,
        close: pd.DataFrame,
        close_for_valuation: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
        tickers = close.columns
        shares = pd.Series(0.0, index=tickers)
        cash = float(self.initial_cash)

        nav_path: list[float] = []
        turnover_path: list[float] = []
        exposure_path: list[float] = []
        cash_weight_path: list[float] = []

        for day in close.index:
            traded_px = close.loc[day]
            mark_px = close_for_valuation.loc[day]

            market_value = (shares * mark_px).fillna(0.0)
            portfolio_value = float(market_value.sum() + cash)
            if portfolio_value <= 0.0:
                current_weights = pd.Series(0.0, index=tickers)
                current_cash_weight = 1.0
                portfolio_value = 0.0
            else:
                current_weights = (market_value / portfolio_value).fillna(0.0)
                current_cash_weight = cash / portfolio_value

            liquid = traded_px.notna() & (traded_px > 0.0)
            wanted = clip_long_only_row(targets.loc[day])
            wanted = clip_long_only_row(wanted.where(liquid, current_weights))
            assert (wanted >= -1e-12).all()
            assert wanted.sum() <= 1.0 + 1e-12

            target_cash_weight = 1.0 - float(wanted.sum())
            half_turnover = float(
                0.5
                * (
                    pd.concat([wanted, pd.Series({"_cash": target_cash_weight})])
                    - pd.concat([current_weights, pd.Series({"_cash": current_cash_weight})])
                )
                .abs()
                .sum()
            )

            target_shares = (
                (wanted * portfolio_value)
                .div(traded_px.where(liquid), fill_value=0.0)
                .replace([np.inf, -np.inf], 0.0)
                .fillna(0.0)
            )
            shares = target_shares.where(liquid, shares)

            value_after_trade = float((shares * mark_px).fillna(0.0).sum())
            cash = portfolio_value - value_after_trade
            cash -= half_turnover * (self.cost_bps / 10000.0) * portfolio_value
            if cash < 0.0:
                gross = float((shares * mark_px).fillna(0.0).sum())
                if gross > 0.0:
                    shares = shares * max((gross + cash) / gross, 0.0)
                cash = 0.0

            day_value = float((shares * mark_px).fillna(0.0).sum() + cash)
            nav_path.append(day_value)
            turnover_path.append(half_turnover)
            exposure_path.append(float(wanted.sum()))
            cash_weight_path.append(float(cash / day_value) if day_value > 0 else 1.0)

        nav = pd.Series(nav_path, index=close.index, name="nav")
        daily = nav.pct_change(fill_method=None).fillna(0.0)
        drawdown = nav.div(nav.cummax()).sub(1.0)
        return (
            nav,
            daily,
            drawdown,
            pd.Series(turnover_path, index=close.index, name="turnover"),
            pd.Series(exposure_path, index=close.index, name="exposure"),
            pd.Series(cash_weight_path, index=close.index, name="cash_weight"),
        )
