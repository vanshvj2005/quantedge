"""Technical indicators: moving averages (as normalized distance, not raw
price level), RSI, MACD, Bollinger %B, realized volatility, and 52-week
price position.

Moving averages are stored as `(Close - MA) / MA` rather than raw MA levels.
This model trains cross-sectionally across the full Nifty 500 universe, so a
raw SMA-200 in rupees carries no comparable meaning between a ₹50 stock and a
₹5,000 stock — the normalized distance is scale-free and comparable across
tickers, matching the v1 project's dist_sma* convention.

Every rolling/ewm call below is trailing (pandas default `center=False`) and
every diff/pct_change looks backward only — no `.shift(-N)` or `center=True`
appears anywhere in this module.
"""

import pandas as pd

RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BOLLINGER_WINDOW, BOLLINGER_STD = 20, 2
VOLATILITY_WINDOWS = (20, 60)
FIFTY_TWO_WEEK_TRADING_DAYS = 252


def _dist_from_ma(close: pd.Series, ma: pd.Series) -> pd.Series:
    return (close - ma) / ma


def compute_moving_average_distances(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    return pd.DataFrame(
        {
            "dist_sma20": _dist_from_ma(close, sma20),
            "dist_sma50": _dist_from_ma(close, sma50),
            "dist_sma200": _dist_from_ma(close, sma200),
            "dist_ema12": _dist_from_ma(close, ema12),
            "dist_ema26": _dist_from_ma(close, ema26),
        },
        index=df.index,
    )


def compute_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
    """Wilder's RSI (the original/standard formulation — an EMA with
    alpha=1/period on gains and losses, not a plain SMA-based RSI)."""
    close = df["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return pd.DataFrame({"rsi_14": rsi}, index=df.index)


def compute_macd(df: pd.DataFrame) -> pd.DataFrame:
    """MACD, normalized by Close (i.e. %MACD) rather than a raw rupee value —
    same cross-sectional reasoning as the moving-average distances: a raw
    EMA12-EMA26 difference isn't comparable between a ₹50 stock and a ₹5,000
    stock. The line is normalized first, then the signal EMA and histogram
    are derived from that normalized series, so the "signal = 9-EMA of the
    MACD line" definition still holds internally consistently.
    """
    close = df["Close"]
    ema_fast = close.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False).mean()
    macd_line = (ema_fast - ema_slow) / close
    macd_signal = macd_line.ewm(span=MACD_SIGNAL, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    return pd.DataFrame(
        {"macd_line": macd_line, "macd_signal": macd_signal, "macd_hist": macd_hist},
        index=df.index,
    )


def compute_bollinger_pct_b(df: pd.DataFrame) -> pd.DataFrame:
    """%B: 0 = price at lower band, 1 = price at upper band, can exceed [0,1]."""
    close = df["Close"]
    mid = close.rolling(BOLLINGER_WINDOW).mean()
    std = close.rolling(BOLLINGER_WINDOW).std()
    upper = mid + BOLLINGER_STD * std
    lower = mid - BOLLINGER_STD * std
    pct_b = (close - lower) / (upper - lower)
    return pd.DataFrame({"bb_pct_b": pct_b}, index=df.index)


def compute_volatility(df: pd.DataFrame) -> pd.DataFrame:
    daily_return = df["Close"].pct_change()
    columns = {
        f"vol_{window}d": daily_return.rolling(window).std() for window in VOLATILITY_WINDOWS
    }
    return pd.DataFrame(columns, index=df.index)


def compute_price_position(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    rolling_high = close.rolling(FIFTY_TWO_WEEK_TRADING_DAYS).max()
    rolling_low = close.rolling(FIFTY_TWO_WEEK_TRADING_DAYS).min()
    return pd.DataFrame(
        {
            "dist_52w_high": (close - rolling_high) / rolling_high,
            "dist_52w_low": (close - rolling_low) / rolling_low,
        },
        index=df.index,
    )


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """Combine every technical-indicator group for one ticker's OHLCV frame."""
    return pd.concat(
        [
            compute_moving_average_distances(df),
            compute_rsi(df),
            compute_macd(df),
            compute_bollinger_pct_b(df),
            compute_volatility(df),
            compute_price_position(df),
        ],
        axis=1,
    )
