"""Multi-horizon return features.

Every column here is `Close.pct_change(n)`, which by definition only reads
Close[t] and Close[t-n] — never anything after t. No `.shift(-N)` appears
anywhere in this module; the only forward-looking transform in the whole
project is the target label (features.make_targets / forward_returns.py).

Momentum windows are approximated in trading days, not calendar days —
the standard convention (21 trading days/month) rather than date-offset
arithmetic, which would need to handle missing/holiday days at the window
boundary.
"""

import pandas as pd

RETURN_HORIZONS_DAYS = {"ret_1d": 1, "ret_5d": 5, "ret_10d": 10, "ret_20d": 20, "ret_60d": 60}
MOMENTUM_HORIZONS_DAYS = {"mom_3m": 63, "mom_6m": 126, "mom_12m": 252}


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Given a single ticker's OHLCV frame (indexed by Date), return a frame
    of lagged-return and momentum columns aligned to the same index.
    """
    close = df["Close"]
    columns = {}
    for name, horizon in {**RETURN_HORIZONS_DAYS, **MOMENTUM_HORIZONS_DAYS}.items():
        columns[name] = close.pct_change(horizon)
    return pd.DataFrame(columns, index=df.index)
