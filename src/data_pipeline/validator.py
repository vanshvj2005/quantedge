"""Data-quality checks for cached OHLCV Parquet files.

Runs after fetcher.py populates data/raw/. Each check is a plain assertion
against one cached file; nothing here touches the network. The business-day
calendar used for the missing-days check is a generic Mon-Fri calendar, NOT
an NSE holiday calendar — it will slightly over-count "missing" days around
Indian market holidays. That's a deliberate approximation for Phase 1; an
exact holiday calendar is built later in Phase 7's market_state.py.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
MAX_MISSING_DAYS_PCT = 5.0


@dataclass
class ValidationResult:
    ticker: str
    rows: int
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


def _check_negative_prices(df: pd.DataFrame) -> list[str]:
    issues = []
    for col in PRICE_COLUMNS:
        if col not in df.columns:
            continue
        negative_count = (df[col] < 0).sum()
        if negative_count > 0:
            issues.append(f"{negative_count} negative {col} values")
    return issues


def _check_zero_volume(df: pd.DataFrame) -> list[str]:
    if "Volume" not in df.columns:
        return ["missing Volume column"]
    zero_volume_count = (df["Volume"] == 0).sum()
    zero_pct = 100 * zero_volume_count / len(df) if len(df) else 0
    # A handful of zero-volume days can be legitimate (illiquid small-caps,
    # trading halts). Flag only when it's a large enough share to suggest a
    # data problem rather than genuine illiquidity.
    if zero_pct > 2.0:
        return [f"{zero_volume_count} zero-volume days ({zero_pct:.1f}% of rows)"]
    return []


def _check_monotonic_dates(df: pd.DataFrame) -> list[str]:
    issues = []
    if not df.index.is_monotonic_increasing:
        issues.append("dates are not monotonic increasing")
    duplicate_count = df.index.duplicated().sum()
    if duplicate_count > 0:
        issues.append(f"{duplicate_count} duplicate dates")
    return issues


def _check_business_days(df: pd.DataFrame) -> list[str]:
    issues = []
    weekend_count = df.index.weekday.isin([5, 6]).sum()
    if weekend_count > 0:
        issues.append(f"{weekend_count} rows fall on a weekend")
    return issues


def _check_missing_days_per_year(df: pd.DataFrame) -> list[str]:
    issues = []
    for year, year_df in df.groupby(df.index.year):
        year_start = max(pd.Timestamp(year=year, month=1, day=1), df.index.min())
        year_end = min(pd.Timestamp(year=year, month=12, day=31), df.index.max())
        expected_days = len(pd.bdate_range(year_start, year_end))
        if expected_days == 0:
            continue
        actual_days = len(year_df)
        missing_pct = 100 * (expected_days - actual_days) / expected_days
        if missing_pct > MAX_MISSING_DAYS_PCT:
            issues.append(
                f"{year}: {missing_pct:.1f}% missing business days "
                f"({actual_days}/{expected_days}, generic Mon-Fri calendar)"
            )
    return issues


def validate_ticker(ticker: str) -> ValidationResult:
    """Run all quality checks against one cached ticker's Parquet file."""
    path = DATA_RAW_DIR / f"{ticker}.parquet"
    df = pd.read_parquet(path)

    issues = []
    issues += _check_negative_prices(df)
    issues += _check_zero_volume(df)
    issues += _check_monotonic_dates(df)
    issues += _check_business_days(df)
    issues += _check_missing_days_per_year(df)

    return ValidationResult(ticker=ticker, rows=len(df), issues=issues)


def validate_all(tickers: list[str]) -> list[ValidationResult]:
    """Validate every ticker that has a cached Parquet file; skip the rest."""
    results = []
    for ticker in tickers:
        path = DATA_RAW_DIR / f"{ticker}.parquet"
        if not path.exists():
            continue
        results.append(validate_ticker(ticker))
    return results


def print_summary(results: list[ValidationResult]) -> None:
    clean = [r for r in results if r.ok]
    flagged = [r for r in results if not r.ok]

    print(f"\n=== Validator summary: {len(results)} tickers checked ===")
    print(f"Clean: {len(clean)}")
    print(f"Flagged: {len(flagged)}")
    for result in flagged:
        print(f"  {result.ticker} ({result.rows} rows):")
        for issue in result.issues:
            print(f"    - {issue}")
