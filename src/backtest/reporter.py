"""Compute backtest performance metrics and render the equity curve plot.

Metrics are computed purely from the equity curve and trade log the
simulator produced — no re-simulation, no cherry-picking of date ranges.
If the strategy underperforms the benchmark, that's the number reported.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.backtest.simulator import TRANSACTION_COST_ROUND_TRIP

TRADING_DAYS_PER_YEAR = 252
RISK_FREE_ANNUAL = 0.06


def total_return(equity: pd.Series) -> float:
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


def annualized_return(equity: pd.Series) -> float:
    n_calendar_days = (equity.index[-1] - equity.index[0]).days
    if n_calendar_days <= 0:
        return float("nan")
    growth = equity.iloc[-1] / equity.iloc[0]
    return float(growth ** (365.0 / n_calendar_days) - 1)


def sharpe_ratio(equity: pd.Series, risk_free_annual: float = RISK_FREE_ANNUAL) -> float:
    daily_returns = equity.pct_change().dropna()
    daily_risk_free = risk_free_annual / TRADING_DAYS_PER_YEAR
    excess = daily_returns - daily_risk_free
    if excess.std() == 0 or pd.isna(excess.std()):
        return float("nan")
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    return float(drawdown.min())


def hit_rate(trades: pd.DataFrame) -> float:
    if len(trades) == 0:
        return float("nan")
    return float((trades["net_return"] > 0).mean())


def average_trade_pnl(trades: pd.DataFrame) -> float:
    if len(trades) == 0:
        return float("nan")
    return float(trades["net_return"].mean())


def total_transaction_cost_drag(trades: pd.DataFrame) -> float:
    """Total value lost to the 0.1% round-trip cost, summed across every
    closed trade (in the same normalized-capital units as entry_value)."""
    if len(trades) == 0:
        return 0.0
    return float((trades["entry_value"] * TRANSACTION_COST_ROUND_TRIP).sum())


def compute_all_metrics(equity: pd.Series, trades: pd.DataFrame) -> dict:
    return {
        "total_return": total_return(equity),
        "annualized_return": annualized_return(equity),
        "sharpe_ratio": sharpe_ratio(equity),
        "max_drawdown": max_drawdown(equity),
        "hit_rate": hit_rate(trades),
        "average_trade_pnl": average_trade_pnl(trades),
        "n_trades": len(trades),
        "total_transaction_cost_drag": total_transaction_cost_drag(trades),
    }


def plot_equity_curves(curves: dict[str, pd.Series], title: str, output_path: Path) -> Path:
    """curves: {label: equity_series}. Saves a static PNG."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, equity in curves.items():
        ax.plot(equity.index, equity.values, label=label)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (normalized, start=1.0)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def format_markdown_table(rows: list[dict], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = "\n".join(
        "| " + " | ".join(str(row.get(col, "")) for col in columns) + " |"
        for row in rows
    )
    return "\n".join([header, separator, body])
