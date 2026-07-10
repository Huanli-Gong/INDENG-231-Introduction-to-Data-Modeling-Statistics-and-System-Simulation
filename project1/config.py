"""Configuration dataclasses and defaults for the backtest."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SingleStockParams:
    momentum_lookback: int = 20
    mean_reversion_lookback: int = 5
    mean_reversion_entry_return: float = -0.04
    mean_reversion_hold_days: int = 5
    ma_short_window: int = 20
    ma_long_window: int = 50
    bollinger_window: int = 20
    bollinger_num_std: float = 2.0
    rsi_window: int = 14
    rsi_entry_threshold: float = 35.0
    rsi_exit_threshold: float = 55.0


@dataclass(frozen=True)
class PortfolioParams:
    lookback: int = 60
    top_k: int = 10
    trend_window: int = 50
    vol_window: int = 20


@dataclass(frozen=True)
class SmaBenchmarkParams:
    short_window: int = 20
    long_window: int = 50


@dataclass(frozen=True)
class MomentumBenchmarkParams:
    lookback: int = 30
    top_k: int = 10


@dataclass(frozen=True)
class Alpha1Params:
    lookback: int = 90
    top_k: int = 8
    vol_window: int = 24
    trend_window: int = 65
    breadth_window: int = 200
    breadth_threshold: float = 0.55


@dataclass(frozen=True)
class Alpha2Params:
    lookback: int = 90
    short_pullback_window: int = 5
    top_k: int = 8
    vol_window: int = 24
    trend_window: int = 80
    breadth_window: int = 220
    breadth_threshold: float = 0.50
    pullback_weight: float = 0.40


@dataclass
class Config:
    root_dir: Path
    data_csv: Path
    output_dir: Path
    initial_cash: float = 1.0
    cost_bps: float = 0.0
    risk_free_rate: float = 0.0
    calendar_start: str = "2021-04-13"
    calendar_end: str = "2026-04-10"
    single_stock_ticker: str = "AAPL"
    single_stock: SingleStockParams = field(default_factory=SingleStockParams)
    portfolio: PortfolioParams = field(default_factory=PortfolioParams)
    sma_benchmark: SmaBenchmarkParams = field(default_factory=SmaBenchmarkParams)
    momentum_benchmark: MomentumBenchmarkParams = field(default_factory=MomentumBenchmarkParams)
    alpha1: Alpha1Params = field(default_factory=Alpha1Params)
    alpha2: Alpha2Params = field(default_factory=Alpha2Params)


def default_config() -> Config:
    """Default Config with paths anchored next to this file."""
    root = Path(__file__).resolve().parent
    return Config(
        root_dir=root,
        data_csv=root / "nasdaq100_daily_5y.csv",
        output_dir=root / "outputs",
    )


def output_paths(cfg: Config) -> dict[str, Path]:
    return {
        "tables": cfg.output_dir / "tables",
        "timeseries": cfg.output_dir / "timeseries",
        "figures": cfg.output_dir / "figures",
        "metadata": cfg.output_dir / "results_metadata.json",
    }
