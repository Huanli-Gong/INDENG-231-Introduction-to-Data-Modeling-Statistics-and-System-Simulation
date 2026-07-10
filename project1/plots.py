"""Plot helpers: NAV, drawdown, Sharpe bar charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

mpl.rcParams.update(
    {
        "figure.constrained_layout.use": True,
        "figure.figsize": (10, 5),
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.savefig(path)
    plt.close(fig)


def plot_nav(
    nav: pd.DataFrame,
    title: str,
    path: str | Path,
    styles: dict[str, dict[str, Any]] | None = None,
    figsize: tuple[float, float] = (10.8, 5.4),
) -> None:
    path = Path(path)
    normalized = nav.div(nav.iloc[0])
    fig, ax = plt.subplots(figsize=figsize)
    styles = styles or {}
    for col in normalized.columns:
        ax.plot(normalized.index, normalized[col], label=col, **styles.get(col, {}))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized NAV (start = 1.0)")
    if len(normalized.columns) > 3:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    else:
        ax.legend(loc="best")
    _save(fig, path)


def plot_drawdown(
    drawdown: pd.DataFrame,
    title: str,
    path: str | Path,
    styles: dict[str, dict[str, Any]] | None = None,
    figsize: tuple[float, float] = (10.8, 5.4),
) -> None:
    path = Path(path)
    fig, ax = plt.subplots(figsize=figsize)
    styles = styles or {}
    for col in drawdown.columns:
        ax.plot(drawdown.index, drawdown[col], label=col, **styles.get(col, {}))
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    if len(drawdown.columns) > 3:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    else:
        ax.legend(loc="best")
    _save(fig, path)


def plot_sharpe_bars(series: pd.Series, title: str, path: str | Path) -> None:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(9.4, 5.0))
    bars = ax.bar(series.index.tolist(), series.values.tolist())
    ax.set_title(title)
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Sharpe Ratio")
    ax.tick_params(axis="x", labelrotation=30)
    plt.setp(ax.get_xticklabels(), ha="right")
    ymax = max(float(series.max()), 0.0)
    for bar, val in zip(bars, series.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(ymax * 0.03, 0.02),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
