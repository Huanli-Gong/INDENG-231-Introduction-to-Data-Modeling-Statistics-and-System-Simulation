# INDENG 231 Project 1 README

Flat Python layout: 10 modules at the repository root, CLI entry in **`main.py`**.

## 1. Running

```bash
cd /path/to/project1
python main.py
```

CLI arguments (all optional):

| Flag | Default | Purpose |
|------|---------|---------|
| `--data-csv PATH` | `nasdaq100_daily_5y.csv` next to `main.py` | input OHLCV CSV |
| `--output-dir PATH` | `./outputs` | tables / timeseries / figures destination |
| `--ticker SYMBOL` | `AAPL` | single-stock ticker (deliverable 3) |
| `--cost-bps FLOAT` | `0` | round-trip transaction cost in basis points of NAV |
| `--risk-free-rate FLOAT` | `0` | annualized risk-free rate for Sharpe |
| `--initial-cash FLOAT` | `1.0` | starting NAV |
| `--skip-figures` | off | skip matplotlib output (faster) |

Examples:

```bash
python main.py --ticker MSFT --cost-bps 1.0 --skip-figures
python main.py --data-csv /tmp/feed.csv --output-dir /tmp/run42
```

## 2. Modules

| File | Role |
|------|------|
| `main.py` | CLI entry; builds a `Config` and calls `run_backtest`. |
| `backtest.py` | End-to-end orchestration of all deliverables. |
| `config.py` | `Config` and parameter dataclasses; `default_config()`, `output_paths()`. |
| `data.py` | `load_market_data()`, `MarketData`, `summarize_market_data()`. |
| `signals.py` | Signal math (SMA, returns, RSI, volatility, breadth, z-score, top-K) and weight helpers (`equal_weights`, `inverse_vol_weights`, `clip_long_only`, `single_ticker_weights`, `mask_tradable`). |
| `simulator.py` | `Backtester`, `StrategyOutput`, `BacktestResult`, `Strategy` (Protocol). |
| `metrics.py` | `sharpe_ratio`, `compute_metrics`, `compute_metrics_table`. |
| `utils.py` | `write_csv`, `write_json` (JSON normalization is internal). |
| `plots.py` | `plot_nav`, `plot_drawdown`, `plot_sharpe_bars` (Agg backend). |
| `strategies.py` | All 10 strategies, grouped by deliverable. |

`strategies.py` sections:

- **Deliverable 3 (single-stock):** `MomentumStrategy`, `MeanReversionStrategy`, `MaCrossoverStrategy`, `BollingerStrategy`, `RsiStrategy`.
- **Deliverable 4 (cross-section):** `MomentumPortfolioStrategy("equal" | "inv_vol")`.
- **Deliverable 5 benchmarks:** `SmaBenchmark`, `MomentumBenchmark`.
- **Deliverable 5 alphas:** `Alpha1Strategy`, `Alpha2Strategy`.

To add a strategy: implement `build(self, data: MarketData, config: Config) -> StrategyOutput` (the `Strategy` Protocol in `simulator.py`), put the class in `strategies.py`, and wire it into `backtest.run_backtest`.

## 3. Trading rules

Long-only, no leverage beyond 100% gross exposure, daily close execution, no lookahead — enforced in `Backtester.run()` together with `signals.clip_long_only*` and missing-price handling inside the walk loop.

## 4. Outputs

After running `python main.py`:

```text
outputs/
  results_metadata.json
  tables/
    single_stock_metrics.csv
    portfolio_construction_metrics.csv
    d5_common_start_metrics.csv
    d5_each_from_own_start_metrics.csv
    strategy_parameters.csv
  timeseries/
    single_stock_{nav,returns,drawdown,exposure}.csv
    portfolio_construction_{nav,returns,drawdown,exposure}.csv
    deliverable_5_{nav,returns,drawdown,exposure}.csv
  figures/
    single_stock_nav_comparison.pdf
    single_stock_drawdown.pdf
    portfolio_construction_nav.pdf
    d5_nav_comparison.pdf
    d5_drawdown.pdf
    d5_sharpe_bars.pdf
```

## 5. Reproducibility checklist

- `python main.py` completes without traceback.
- Terminal shows `Benchmark pass condition satisfied: True`.
- Expected files under `outputs/` exist.

Verified Sharpe ratios from a recent run:

```text
Benchmark 1 Sharpe: 0.7466
Benchmark 2 Sharpe: 1.0806
New Strategy 1 Sharpe: 1.6403
New Strategy 2 Sharpe: 1.5538
```
