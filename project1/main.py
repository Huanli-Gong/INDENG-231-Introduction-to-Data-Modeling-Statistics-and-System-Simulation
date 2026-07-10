"""Command-line entry point for the INDENG 231 Project 1 backtest."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from backtest import run_backtest
from config import Config, default_config


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Nasdaq-100 daily-close backtest study."
    )
    parser.add_argument(
        "--data-csv",
        type=Path,
        default=None,
        help="Path to the input OHLCV CSV (default: nasdaq100_daily_5y.csv next to main.py).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write tables / timeseries / figures (default: ./outputs).",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Single-stock ticker used in deliverable 3 (default: AAPL).",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help="Round-trip transaction cost in basis points of NAV (default: 0).",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=None,
        help="Annualized risk-free rate used in Sharpe (default: 0).",
    )
    parser.add_argument(
        "--initial-cash",
        type=float,
        default=None,
        help="Starting NAV (default: 1.0).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip matplotlib figure generation (faster reruns).",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> Config:
    cfg = default_config()
    overrides: dict[str, object] = {}
    if args.data_csv is not None:
        overrides["data_csv"] = args.data_csv.resolve()
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir.resolve()
    if args.ticker is not None:
        overrides["single_stock_ticker"] = args.ticker
    if args.cost_bps is not None:
        overrides["cost_bps"] = args.cost_bps
    if args.risk_free_rate is not None:
        overrides["risk_free_rate"] = args.risk_free_rate
    if args.initial_cash is not None:
        overrides["initial_cash"] = args.initial_cash
    return replace(cfg, **overrides) if overrides else cfg


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    config = _config_from_args(args)
    run_backtest(config, save_figures=not args.skip_figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
