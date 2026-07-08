"""Thin wrapper around kiteconnect for QuantEdge's live-data layer.

Free-tier Kite Connect requires a fresh access_token generated once per day
via a human browser login: visit get_login_url(), log in with your Zerodha
credentials + 2FA, get redirected to a URL containing `request_token=...`,
then pass that token to authenticate() to exchange it for an access_token.
The browser-login half needs a human in the loop -- it can't be automated
end-to-end from a script.

Every method here is designed to degrade gracefully: if credentials are
missing, Kite is unreachable, or a call ultimately fails, methods return
None/{} and log a clear reason rather than raising or crashing the caller.
This layer is additive -- the rest of QuantEdge works without it.
"""

import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv, set_key
from kiteconnect import KiteConnect
from kiteconnect.exceptions import KiteException, PermissionException

logger = logging.getLogger(__name__)

ENV_PATH = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(ENV_PATH)

MAX_INSTRUMENTS_PER_CALL = 20
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2


def get_login_url(api_key: str | None = None) -> str | None:
    """Step 1 of the daily auth flow: the URL to open in a browser and log
    in with your Zerodha credentials. Returns None if no API key is set.
    """
    api_key = api_key or os.environ.get("KITE_API_KEY")
    if not api_key:
        logger.warning("KITE_API_KEY not set -- cannot build a login URL.")
        return None
    return KiteConnect(api_key=api_key).login_url()


def authenticate(
    request_token: str, api_key: str | None = None, api_secret: str | None = None
) -> KiteConnect | None:
    """Step 2 of the daily auth flow: exchange the request_token from the
    login redirect for an access_token, persist it to .env, and return an
    authenticated client. Returns None (never raises) on missing
    credentials or a failed exchange.
    """
    api_key = api_key or os.environ.get("KITE_API_KEY")
    api_secret = api_secret or os.environ.get("KITE_API_SECRET")
    if not api_key or not api_secret:
        logger.warning("KITE_API_KEY/KITE_API_SECRET not set -- cannot authenticate.")
        return None

    kite = KiteConnect(api_key=api_key)
    try:
        session = kite.generate_session(request_token, api_secret=api_secret)
    except KiteException as exc:
        logger.warning(f"Kite authentication failed: {exc}")
        return None

    _persist_access_token(session["access_token"])
    return kite


def get_client() -> KiteConnect | None:
    """A client built from an already-persisted access_token (e.g. from an
    authenticate() call earlier today). Returns None if not configured --
    does not itself perform the browser login flow.
    """
    api_key = os.environ.get("KITE_API_KEY")
    access_token = os.environ.get("KITE_ACCESS_TOKEN")
    if not api_key or not access_token:
        logger.info("Kite not configured (missing API key or access token) -- live data unavailable.")
        return None
    return KiteConnect(api_key=api_key, access_token=access_token)


def _persist_access_token(access_token: str) -> None:
    ENV_PATH.touch(exist_ok=True)
    set_key(str(ENV_PATH), "KITE_ACCESS_TOKEN", access_token)
    os.environ["KITE_ACCESS_TOKEN"] = access_token


def _call_with_backoff(fn, *args, **kwargs):
    """Retry a Kite API call with exponential backoff on transient
    KiteExceptions -- but fail fast, with no retry, on PermissionException.

    Kite's client doesn't expose a distinct rate-limit exception type --
    inspecting kiteconnect's source shows every API error (rate limiting
    included) surfaces as some KiteException subclass keyed off the
    response's `error_type` field, defaulting to GeneralException. Those are
    treated as potentially transient and retryable.

    PermissionException is different: it means your API plan doesn't
    include this endpoint (e.g. the free Personal tier doesn't include live
    market data -- get_ltp/get_ohlc need the paid Connect plan, see
    docs/KITE_SETUP.md). Retrying that with backoff would just waste time on
    every call, since no amount of retrying changes what your plan allows --
    so this fails immediately with a specific, actionable log message
    instead of silently burning through MAX_RETRIES.
    """
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except PermissionException as exc:
            logger.warning(
                f"Kite call failed with PermissionException (not retrying -- this "
                f"means your API plan doesn't include this endpoint, e.g. the free "
                f"Personal tier lacks live market data; see docs/KITE_SETUP.md): {exc}"
            )
            return None
        except KiteException as exc:
            last_error = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_BASE_SECONDS * (2**attempt))
    logger.warning(f"Kite call failed after {MAX_RETRIES} attempts: {last_error}")
    return None


def _chunk(items: list[str], size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def get_ltp(tickers: list[str], kite: KiteConnect | None = None) -> dict[str, float]:
    """Last traded price for each ticker (format 'NSE:SYMBOL').

    Returns {} if Kite isn't configured or every batch fails -- never
    raises. A batch that fails after retries is skipped (logged), not
    fatal to the rest of the request.
    """
    kite = kite or get_client()
    if kite is None:
        return {}

    result: dict[str, float] = {}
    for batch in _chunk(tickers, MAX_INSTRUMENTS_PER_CALL):
        response = _call_with_backoff(kite.ltp, batch)
        if response is None:
            logger.warning(f"get_ltp: batch failed, skipping {len(batch)} tickers: {batch}")
            continue
        for instrument, data in response.items():
            result[instrument] = data["last_price"]
    return result


def get_ohlc(tickers: list[str], kite: KiteConnect | None = None) -> dict[str, dict]:
    """Today's OHLC + volume for each ticker (format 'NSE:SYMBOL').

    Returns {} if Kite isn't configured or every batch fails -- never
    raises.
    """
    kite = kite or get_client()
    if kite is None:
        return {}

    result: dict[str, dict] = {}
    for batch in _chunk(tickers, MAX_INSTRUMENTS_PER_CALL):
        response = _call_with_backoff(kite.ohlc, batch)
        if response is None:
            logger.warning(f"get_ohlc: batch failed, skipping {len(batch)} tickers: {batch}")
            continue
        result.update(response)
    return result
