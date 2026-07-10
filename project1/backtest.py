"""End-to-end backtest orchestration."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from config import Config, output_paths
from data import load_market_data, summarize_market_data
from utils import write_csv, write_json
from metrics import compute_metrics_table
from plots import plot_drawdown, plot_nav, plot_sharpe_bars
from simulator import Backtester, BacktestResult, Strategy
from strategies import (
    Alpha1Strategy,
    Alpha2Strategy,
    BollingerStrategy,
    MaCrossoverStrategy,
    MeanReversionStrategy,
    MomentumBenchmark,
    MomentumPortfolioStrategy,
    MomentumStrategy,
    RsiStrategy,
    SmaBenchmark,
)


def _run_strategies(
    backtester: Backtester,
    data: Any,
    strategies: list[Strategy],
    config: Config,
) -> dict[str, BacktestResult]:
    results: dict[str, BacktestResult] = {}
    for strategy in strategies:
        output = strategy.build(data, config)
        result = backtester.run(output, data.close, data.close_filled)
        assert result.nav.notna().all(), output.name
        assert (result.nav >= 0).all(), output.name
        results[output.name] = result
    return results


def _common_start(results: dict[str, BacktestResult]) -> pd.Timestamp:
    return max(r.first_trade_date for r in results.values())


def _save_timeseries(
    results: dict[str, BacktestResult], tag: str, output_dir: Path
) -> dict[str, str]:
    nav = pd.concat({k: v.nav for k, v in results.items()}, axis=1)
    daily = pd.concat({k: v.daily_returns for k, v in results.items()}, axis=1)
    dd = pd.concat({k: v.drawdown for k, v in results.items()}, axis=1)
    exposure = pd.concat({k: v.exposure for k, v in results.items()}, axis=1)
    paths = {
        "nav": output_dir / f"{tag}_nav.csv",
        "returns": output_dir / f"{tag}_returns.csv",
        "drawdown": output_dir / f"{tag}_drawdown.csv",
        "exposure": output_dir / f"{tag}_exposure.csv",
    }
    write_csv(nav, paths["nav"])
    write_csv(daily, paths["returns"])
    write_csv(dd, paths["drawdown"])
    write_csv(exposure, paths["exposure"])
    return {k: str(v) for k, v in paths.items()}


def _strategy_manifest(config: Config) -> list[dict[str, str]]:
    s = config.single_stock
    p = config.portfolio
    b1 = config.sma_benchmark
    b2 = config.momentum_benchmark
    return [
        {"strategy": "Momentum", "parameters": f"{s.momentum_lookback}-day trailing return > 0"},
        {
            "strategy": "Mean Reversion",
            "parameters": (
                f"{s.mean_reversion_lookback}-day return < {s.mean_reversion_entry_return:.0%}, "
                f"hold {s.mean_reversion_hold_days} days"
            ),
        },
        {"strategy": "MA Crossover", "parameters": f"SMA({s.ma_short_window}) > SMA({s.ma_long_window})"},
        {
            "strategy": "Bollinger Reversion",
            "parameters": f"{s.bollinger_window}-day band, {s.bollinger_num_std:.0f} std",
        },
        {
            "strategy": "RSI Timing",
            "parameters": (
                f"RSI({s.rsi_window}) <= {s.rsi_entry_threshold:.0f}, "
                f"exit >= {s.rsi_exit_threshold:.0f}"
            ),
        },
        {
            "strategy": "Portfolio Momentum (Equal Weight)",
            "parameters": (
                f"{p.lookback}-day return > 0, close > SMA({p.trend_window}), top {p.top_k}, equal weight"
            ),
        },
        {
            "strategy": "Portfolio Momentum (Inverse Vol)",
            "parameters": (
                f"{p.lookback}-day return > 0, close > SMA({p.trend_window}), top {p.top_k}, inverse-vol sizing"
            ),
        },
        {
            "strategy": "Benchmark 1",
            "parameters": f"SMA({b1.short_window}) > SMA({b1.long_window}), equal weight",
        },
        {
            "strategy": "Benchmark 2",
            "parameters": f"{b2.lookback}-day return top {b2.top_k}, equal weight",
        },
        {"strategy": "New Strategy 1", "parameters": str(asdict(config.alpha1))},
        {"strategy": "New Strategy 2", "parameters": str(asdict(config.alpha2))},
    ]


def _save_figures(
    paths: dict[str, Path],
    single_stock_runs: dict[str, BacktestResult],
    single_stock_start: pd.Timestamp,
    portfolio_runs: dict[str, BacktestResult],
    portfolio_start: pd.Timestamp,
    final_runs: dict[str, BacktestResult],
    final_start: pd.Timestamp,
    final_metrics: pd.DataFrame,
    ticker: str,
) -> dict[str, str]:
    figures = paths["figures"]
    plot_nav(
        pd.concat({k: v.nav.loc[single_stock_start:] for k, v in single_stock_runs.items()}, axis=1),
        f"Single-Stock NAV Comparison ({ticker})",
        figures / "single_stock_nav_comparison.pdf",
        figsize=(11.6, 5.6),
    )
    plot_drawdown(
        pd.concat({k: v.drawdown.loc[single_stock_start:] for k, v in single_stock_runs.items()}, axis=1),
        f"Single-Stock Drawdown Comparison ({ticker})",
        figures / "single_stock_drawdown.pdf",
        figsize=(11.6, 5.6),
    )
    plot_nav(
        pd.concat({k: v.nav.loc[portfolio_start:] for k, v in portfolio_runs.items()}, axis=1),
        "Portfolio Construction NAV Comparison",
        figures / "portfolio_construction_nav.pdf",
    )
    styles = {
        "Benchmark 1": {"linestyle": "--"},
        "Benchmark 2": {"linestyle": "--"},
        "New Strategy 1": {"linestyle": "-"},
        "New Strategy 2": {"linestyle": "-"},
    }
    plot_nav(
        pd.concat({k: v.nav.loc[final_start:] for k, v in final_runs.items()}, axis=1),
        "Deliverable 5 NAV Comparison",
        figures / "d5_nav_comparison.pdf",
        styles=styles,
    )
    plot_drawdown(
        pd.concat({k: v.drawdown.loc[final_start:] for k, v in final_runs.items()}, axis=1),
        "Deliverable 5 Drawdown Comparison",
        figures / "d5_drawdown.pdf",
        styles=styles,
    )
    plot_sharpe_bars(
        final_metrics.loc[
            ["Benchmark 1", "Benchmark 2", "New Strategy 1", "New Strategy 2"], "sharpe"
        ],
        "Deliverable 5 Sharpe Ratios",
        figures / "d5_sharpe_bars.pdf",
    )
    return {
        "single_stock_nav": str(figures / "single_stock_nav_comparison.pdf"),
        "single_stock_drawdown": str(figures / "single_stock_drawdown.pdf"),
        "portfolio_nav": str(figures / "portfolio_construction_nav.pdf"),
        "d5_nav": str(figures / "d5_nav_comparison.pdf"),
        "d5_drawdown": str(figures / "d5_drawdown.pdf"),
        "d5_sharpe": str(figures / "d5_sharpe_bars.pdf"),
    }


def run_backtest(config: Config, save_figures: bool = True) -> dict[str, Any]:
    paths = output_paths(config)
    data = load_market_data(config.data_csv)
    if config.single_stock_ticker not in data.tickers:
        raise ValueError(f"single_stock_ticker {config.single_stock_ticker} not in universe")

    summary = summarize_market_data(data)
    print("Dataset diagnostics")
    print(f"  Tickers: {summary['num_tickers']}")
    print(f"  Trading days: {summary['num_trading_days']}")
    print(f"  Full-history tickers: {summary['num_full_history_tickers']}")
    print(f"  Selected single-stock ticker: {config.single_stock_ticker}")

    backtester = Backtester(cost_bps=config.cost_bps, initial_cash=config.initial_cash)

    single_stock_runs = _run_strategies(
        backtester,
        data,
        [
            MomentumStrategy(),
            MeanReversionStrategy(),
            MaCrossoverStrategy(),
            BollingerStrategy(),
            RsiStrategy(),
        ],
        config,
    )
    portfolio_runs = _run_strategies(
        backtester,
        data,
        [MomentumPortfolioStrategy("equal"), MomentumPortfolioStrategy("inv_vol")],
        config,
    )
    final_runs = _run_strategies(
        backtester,
        data,
        [SmaBenchmark(), MomentumBenchmark(), Alpha1Strategy(), Alpha2Strategy()],
        config,
    )

    single_stock_start = _common_start(single_stock_runs)
    portfolio_start = _common_start(portfolio_runs)
    final_start = _common_start(final_runs)

    rf = config.risk_free_rate
    single_stock_metrics = compute_metrics_table(
        single_stock_runs, {k: single_stock_start for k in single_stock_runs}, rf
    )
    portfolio_metrics = compute_metrics_table(
        portfolio_runs, {k: portfolio_start for k in portfolio_runs}, rf
    )
    final_metrics = compute_metrics_table(
        final_runs, {k: final_start for k in final_runs}, rf
    )
    final_metrics_each = compute_metrics_table(
        final_runs, {k: v.first_trade_date for k, v in final_runs.items()}, rf
    )

    benchmark_high = max(
        final_metrics.loc["Benchmark 1", "sharpe"],
        final_metrics.loc["Benchmark 2", "sharpe"],
    )
    benchmark_pass = bool(
        final_metrics.loc["New Strategy 1", "sharpe"] > benchmark_high
        and final_metrics.loc["New Strategy 2", "sharpe"] > benchmark_high
    )

    print(f"D5 common-start date: {final_start.strftime('%Y-%m-%d')}")
    for name in ["Benchmark 1", "Benchmark 2", "New Strategy 1", "New Strategy 2"]:
        print(f"  {name} Sharpe: {final_metrics.loc[name, 'sharpe']:.4f}")
    print(f"Benchmark pass condition satisfied: {benchmark_pass}")

    assert benchmark_pass, "Deliverable 5 Sharpe requirement failed."

    write_csv(single_stock_metrics, paths["tables"] / "single_stock_metrics.csv")
    write_csv(portfolio_metrics, paths["tables"] / "portfolio_construction_metrics.csv")
    write_csv(final_metrics, paths["tables"] / "d5_common_start_metrics.csv")
    write_csv(final_metrics_each, paths["tables"] / "d5_each_from_own_start_metrics.csv")
    write_csv(pd.DataFrame(_strategy_manifest(config)), paths["tables"] / "strategy_parameters.csv")

    document: dict[str, Any] = {
        "project": {
            "title": "INDENG 231 Project 1",
            "data_period": f"{config.calendar_start} to {config.calendar_end}",
            "selected_single_stock": config.single_stock_ticker,
            "cost_bps": config.cost_bps,
            "risk_free_rate": config.risk_free_rate,
            "benchmark_pass": benchmark_pass,
        },
        "data_summary": summary,
        "parameters": {
            "single_stock_ticker": config.single_stock_ticker,
            "single_stock": asdict(config.single_stock),
            "portfolio": asdict(config.portfolio),
            "sma_benchmark": asdict(config.sma_benchmark),
            "momentum_benchmark": asdict(config.momentum_benchmark),
            "alpha1": asdict(config.alpha1),
            "alpha2": asdict(config.alpha2),
            "strategy_manifest": _strategy_manifest(config),
        },
        "single_stock": {
            "common_start": single_stock_start,
            "metrics_common_start": single_stock_metrics,
            "timeseries_files": _save_timeseries(
                single_stock_runs, "single_stock", paths["timeseries"]
            ),
        },
        "portfolio_construction": {
            "common_start": portfolio_start,
            "metrics_common_start": portfolio_metrics,
            "timeseries_files": _save_timeseries(
                portfolio_runs, "portfolio_construction", paths["timeseries"]
            ),
        },
        "deliverable_5": {
            "common_start": final_start,
            "benchmark_pass": benchmark_pass,
            "metrics_common_start": final_metrics,
            "metrics_each_from_own_start": final_metrics_each,
            "timeseries_files": _save_timeseries(
                final_runs, "deliverable_5", paths["timeseries"]
            ),
            "key_numbers": {
                "Benchmark 1 Sharpe": final_metrics.loc["Benchmark 1", "sharpe"],
                "Benchmark 2 Sharpe": final_metrics.loc["Benchmark 2", "sharpe"],
                "New Strategy 1 Sharpe": final_metrics.loc["New Strategy 1", "sharpe"],
                "New Strategy 2 Sharpe": final_metrics.loc["New Strategy 2", "sharpe"],
            },
        },
        "table_files": {
            "single_stock": str(paths["tables"] / "single_stock_metrics.csv"),
            "portfolio_construction": str(paths["tables"] / "portfolio_construction_metrics.csv"),
            "d5_common_start": str(paths["tables"] / "d5_common_start_metrics.csv"),
            "d5_each_from_own_start": str(paths["tables"] / "d5_each_from_own_start_metrics.csv"),
            "strategy_parameters": str(paths["tables"] / "strategy_parameters.csv"),
        },
        "figure_files": {},
    }

    if save_figures:
        document["figure_files"] = _save_figures(
            paths,
            single_stock_runs,
            single_stock_start,
            portfolio_runs,
            portfolio_start,
            final_runs,
            final_start,
            final_metrics,
            config.single_stock_ticker,
        )

    write_json(document, paths["metadata"])
    print(f"Results metadata written to {paths['metadata']}")
    return document
