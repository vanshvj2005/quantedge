"""Phase 6 entrypoint: run one backtest variant (mode x hold_days x model)
against the real 2024+ test window, and print/save its report.

Usage:
    python scripts/run_backtest.py --mode staggered --hold-days 10 --model histgb
    python scripts/run_backtest.py --mode single_batch --hold-days 10 --model histgb
    python scripts/run_backtest.py --mode staggered --hold-days 20 --model histgb_20d --labels-suffix _labels_20d
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest import reporter, simulator
from src.models import train

RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "backtest_results"


def run(mode: str, hold_days: int, model_name: str, labels_suffix: str, label: str) -> dict:
    t0 = time.monotonic()
    model = train.load_latest_model(model_name)

    close_pivot = simulator.load_close_pivot()
    predictions = simulator.load_predictions(model, labels_suffix=labels_suffix)
    trading_calendar = close_pivot.index[close_pivot.index >= simulator.dataset.TEST_START]

    simulate_fn = {
        "staggered": simulator.simulate_staggered_tranches,
        "single_batch": simulator.simulate_single_batch,
    }[mode]

    equity, trades = simulate_fn(predictions, close_pivot, trading_calendar, hold_days=hold_days)
    benchmark_equity = simulator.load_benchmark_equity(trading_calendar)

    strategy_metrics = reporter.compute_all_metrics(equity["equity"], trades)
    benchmark_metrics = reporter.compute_all_metrics(
        benchmark_equity["equity"], trades.iloc[0:0]  # benchmark has no discrete trades
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    equity.to_parquet(RESULTS_DIR / f"{label}_equity.parquet")
    trades.to_parquet(RESULTS_DIR / f"{label}_trades.parquet")

    plot_path = reporter.plot_equity_curves(
        {f"Strategy ({label})": equity["equity"], "Nifty 500 buy-and-hold": benchmark_equity["equity"]},
        title=f"{label}: strategy vs. Nifty 500 buy-and-hold",
        output_path=RESULTS_DIR / f"{label}_equity_curve.png",
    )

    elapsed = time.monotonic() - t0
    print(f"\n=== {label} (mode={mode}, hold_days={hold_days}, model={model_name}) ===")
    print(f"n_trading_days={len(trading_calendar)}  elapsed={elapsed:.1f}s")
    print(
        reporter.format_markdown_table(
            [
                {"series": "Strategy", **strategy_metrics},
                {"series": "Nifty 500 buy-and-hold", **benchmark_metrics},
            ],
            ["series", "total_return", "annualized_return", "sharpe_ratio", "max_drawdown",
             "hit_rate", "n_trades", "total_transaction_cost_drag"],
        )
    )
    print(f"Equity curve saved to: {plot_path}")

    return {"label": label, "strategy": strategy_metrics, "benchmark": benchmark_metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["staggered", "single_batch"], default="staggered")
    parser.add_argument("--hold-days", type=int, default=10)
    parser.add_argument("--model", default="histgb")
    parser.add_argument("--labels-suffix", default="_labels")
    parser.add_argument("--label", default=None, help="Name used for saved files/plots")
    args = parser.parse_args()

    label = args.label or f"{args.mode}_{args.hold_days}d_{args.model}"
    run(args.mode, args.hold_days, args.model, args.labels_suffix, label)


if __name__ == "__main__":
    main()
