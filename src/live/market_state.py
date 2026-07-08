"""NSE market-hours awareness: is the market open right now?

Trading hours: 09:15-15:30 IST, Monday-Friday, excluding NSE-notified
trading holidays.

Holiday dates are sourced directly from NSE's own official circulars, not a
third-party holiday-list site -- several third-party aggregators disagreed
with each other and with the official circular on exact dates (e.g. exact
Islamic-calendar holiday dates, or Sunday dates incorrectly listed as if
they mattered for a weekday-only trading calendar). Verified against:
  - 2024: NSE/CMTR/59722 (issued 2023-12-12)
    https://nsearchives.nseindia.com/content/circulars/CMTR59722.pdf
  - 2025: NSE/CMTR/65587 (issued 2024-12-13)
    https://nsearchives.nseindia.com/content/circulars/CMTR65587.pdf
  - 2026: NSE/CMTR/71775 (issued 2025-12-12)
    https://nsearchives.nseindia.com/content/circulars/CMTR71775.pdf

Each list is the equity cash-segment trading holidays that fall on a
weekday only -- holidays that already fall on a Saturday/Sunday are omitted
here since the weekday check already excludes those days.

TODO: NSE publishes next year's circular in December of the prior year.
This list needs a manual refresh (repeat the same fetch-from-
nsearchives.nseindia.com-and-verify process) once 2027's circular is out.
"""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN_TIME = time(9, 15)
MARKET_CLOSE_TIME = time(15, 30)

NSE_TRADING_HOLIDAYS: set[date] = {
    # 2024 -- NSE/CMTR/59722
    date(2024, 1, 26), date(2024, 3, 8), date(2024, 3, 25), date(2024, 3, 29),
    date(2024, 4, 11), date(2024, 4, 17), date(2024, 5, 1), date(2024, 6, 17),
    date(2024, 7, 17), date(2024, 8, 15), date(2024, 10, 2), date(2024, 11, 1),
    date(2024, 11, 15), date(2024, 12, 25),
    # 2025 -- NSE/CMTR/65587
    date(2025, 2, 26), date(2025, 3, 14), date(2025, 3, 31), date(2025, 4, 10),
    date(2025, 4, 14), date(2025, 4, 18), date(2025, 5, 1), date(2025, 8, 15),
    date(2025, 8, 27), date(2025, 10, 2), date(2025, 10, 21), date(2025, 10, 22),
    date(2025, 11, 5), date(2025, 12, 25),
    # 2026 -- NSE/CMTR/71775
    date(2026, 1, 26), date(2026, 3, 3), date(2026, 3, 26), date(2026, 3, 31),
    date(2026, 4, 3), date(2026, 4, 14), date(2026, 5, 1), date(2026, 5, 28),
    date(2026, 6, 26), date(2026, 9, 14), date(2026, 10, 2), date(2026, 10, 20),
    date(2026, 11, 10), date(2026, 11, 24), date(2026, 12, 25),
}


def is_market_open(now: datetime | None = None) -> bool:
    """True if NSE equity cash-segment trading is open at `now`.

    `now` defaults to the current moment. A naive datetime is assumed to
    already be in IST; a timezone-aware one is converted to IST first.
    """
    if now is None:
        now = datetime.now(IST)
    elif now.tzinfo is not None:
        now = now.astimezone(IST)

    if now.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    if now.date() in NSE_TRADING_HOLIDAYS:
        return False
    return MARKET_OPEN_TIME <= now.time() <= MARKET_CLOSE_TIME
