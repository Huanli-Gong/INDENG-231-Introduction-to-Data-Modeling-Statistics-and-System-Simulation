"""Performance metrics for BacktestResult windows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from simulator import BacktestResult


def sharpe_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    vol = daily_returns.std()
    if vol == 0 or np.isnan(vol):
        return float("nan")
    excess = daily_returns.mean() - risk_free_rate / 252.0
    return float(excess * 252.0 / (vol * np.sqrt(252.0)))


def compute_metrics(
    daily_returns: pd.Series,
    nav: pd.Series,
    exposure: pd.Series,
    turnover: pd.Series,
    risk_free_rate: float = 0.0,
) -> dict[str, Any]:
    n = len(daily_returns)
    active_mask = exposure.reindex(daily_returns.index).fillna(False) > 0.0
    active_days = int((exposure > 0.0).sum())
    if len(nav) < 2:
        cumulative = 0.0
        annualized = 0.0
    else:
        cumulative = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
        annualized = float((nav.iloc[-1] / nav.iloc[0]) ** (252.0 / max(n, 1)) - 1.0)
    active_count = int(active_mask.sum())
    active_win_rate = (
        float(((daily_returns > 0.0) & active_mask).sum() / active_count)
        if active_count
        else float("nan")
    )
    max_drawdown = float(nav.div(nav.cummax()).sub(1.0).min()) if len(nav) else float("nan")
    return {
        "start_date": daily_returns.index.min() if n else nav.index.min(),
        "end_date": daily_returns.index.max() if n else nav.index.max(),
        "num_days": int(n),
        "active_days": active_days,
        "cumulative_return": cumulative,
        "annualized_return": annualized,
        "annualized_volatility": float(daily_returns.std() * np.sqrt(252.0)),
        "sharpe": sharpe_ratio(daily_returns, risk_free_rate),
        "max_drawdown": max_drawdown,
        "daily_win_rate": float((daily_returns > 0.0).sum() / max(n, 1)),
        "active_day_win_rate": active_win_rate,
        "average_exposure": float(exposure.mean()),
        "average_turnover": float(turnover.mean()),
    }


def compute_metrics_table(
    results: dict[str, BacktestResult],
    per_strategy_start: dict[str, pd.Timestamp],
    risk_free_rate: float,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    rows: dict[str, dict[str, Any]] = {}
    for name, result in results.items():
        start = per_strategy_start[name]
        nav = result.nav.loc[start:end]
        daily = nav.pct_change(fill_method=None).dropna()
        row = compute_metrics(
            daily,
            nav,
            result.exposure.loc[start:end],
            result.turnover.loc[start:end],
            risk_free_rate,
        )
        row["evaluation_start"] = start
        rows[name] = row
    table = pd.DataFrame(rows).T
    table.index.name = "strategy"
    return table
