"""Tests for kite_client.py using mocked Kite responses -- no real network
calls or credentials required.
"""

from unittest.mock import MagicMock

import pytest
from kiteconnect.exceptions import GeneralException, NetworkException, PermissionException

from src.live import kite_client


@pytest.fixture(autouse=True)
def clean_kite_env(monkeypatch):
    """Every test starts with no Kite env vars set, unless it sets its own."""
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    monkeypatch.delenv("KITE_API_SECRET", raising=False)
    monkeypatch.delenv("KITE_ACCESS_TOKEN", raising=False)


# --- graceful degradation when not configured ---------------------------

def test_get_client_returns_none_when_not_configured():
    assert kite_client.get_client() is None


def test_get_login_url_returns_none_without_api_key():
    assert kite_client.get_login_url() is None


def test_authenticate_returns_none_without_credentials():
    assert kite_client.authenticate(request_token="whatever") is None


def test_get_ltp_returns_empty_dict_when_not_configured():
    assert kite_client.get_ltp(["NSE:RELIANCE"]) == {}


def test_get_ohlc_returns_empty_dict_when_not_configured():
    assert kite_client.get_ohlc(["NSE:RELIANCE"]) == {}


# --- get_client() wiring --------------------------------------------------

def test_get_client_builds_client_when_configured(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "fake_key")
    monkeypatch.setenv("KITE_ACCESS_TOKEN", "fake_token")

    fake_kite_instance = MagicMock()
    fake_kite_class = MagicMock(return_value=fake_kite_instance)
    monkeypatch.setattr(kite_client, "KiteConnect", fake_kite_class)

    client = kite_client.get_client()

    fake_kite_class.assert_called_once_with(api_key="fake_key", access_token="fake_token")
    assert client is fake_kite_instance


# --- authenticate() --------------------------------------------------------

def test_authenticate_persists_access_token(monkeypatch, tmp_path):
    monkeypatch.setenv("KITE_API_KEY", "fake_key")
    monkeypatch.setenv("KITE_API_SECRET", "fake_secret")

    env_path = tmp_path / ".env"
    monkeypatch.setattr(kite_client, "ENV_PATH", env_path)

    fake_kite_instance = MagicMock()
    fake_kite_instance.generate_session.return_value = {"access_token": "new_token_123"}
    monkeypatch.setattr(kite_client, "KiteConnect", MagicMock(return_value=fake_kite_instance))

    result = kite_client.authenticate(request_token="req_tok", api_key="fake_key", api_secret="fake_secret")

    assert result is fake_kite_instance
    fake_kite_instance.generate_session.assert_called_once_with("req_tok", api_secret="fake_secret")
    assert "new_token_123" in env_path.read_text()


def test_authenticate_returns_none_on_kite_exception(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "fake_key")
    monkeypatch.setenv("KITE_API_SECRET", "fake_secret")

    fake_kite_instance = MagicMock()
    fake_kite_instance.generate_session.side_effect = GeneralException("bad request_token")
    monkeypatch.setattr(kite_client, "KiteConnect", MagicMock(return_value=fake_kite_instance))

    result = kite_client.authenticate(request_token="bad_token")

    assert result is None


# --- get_ltp / get_ohlc: batching, retry, graceful per-batch failure ------

def test_get_ltp_batches_at_20_instruments_and_maps_prices():
    tickers = [f"NSE:TICKER{i}" for i in range(45)]  # 3 batches: 20, 20, 5
    fake_kite = MagicMock()
    fake_kite.ltp.side_effect = lambda batch: {t: {"last_price": 100.0 + i} for i, t in enumerate(batch)}

    result = kite_client.get_ltp(tickers, kite=fake_kite)

    assert fake_kite.ltp.call_count == 3
    call_sizes = [len(call.args[0]) for call in fake_kite.ltp.call_args_list]
    assert call_sizes == [20, 20, 5]
    assert len(result) == 45
    assert result["NSE:TICKER0"] == 100.0


def test_get_ltp_retries_on_kite_exception_then_succeeds(monkeypatch):
    monkeypatch.setattr(kite_client.time, "sleep", lambda seconds: None)  # skip real backoff delay
    fake_kite = MagicMock()
    fake_kite.ltp.side_effect = [
        NetworkException("rate limited"),
        NetworkException("rate limited"),
        {"NSE:RELIANCE": {"last_price": 1234.5}},
    ]

    result = kite_client.get_ltp(["NSE:RELIANCE"], kite=fake_kite)

    assert fake_kite.ltp.call_count == 3
    assert result == {"NSE:RELIANCE": 1234.5}


def test_get_ltp_gives_up_after_max_retries_and_returns_partial_results(monkeypatch):
    monkeypatch.setattr(kite_client.time, "sleep", lambda seconds: None)
    fake_kite = MagicMock()
    fake_kite.ltp.side_effect = NetworkException("still rate limited")

    result = kite_client.get_ltp(["NSE:RELIANCE"], kite=fake_kite)

    assert fake_kite.ltp.call_count == kite_client.MAX_RETRIES
    assert result == {}  # failed batch is skipped, not fatal


def test_get_ltp_fails_fast_on_permission_exception_no_retry(monkeypatch):
    """Free-tier accounts (Personal, no Connect market-data plan) get a
    PermissionException from Kite for live-data endpoints -- retrying that
    would never succeed, so it should fail after exactly one attempt, not
    MAX_RETRIES."""
    monkeypatch.setattr(kite_client.time, "sleep", lambda seconds: None)
    fake_kite = MagicMock()
    fake_kite.ltp.side_effect = PermissionException("Insufficient permission for that call.")

    result = kite_client.get_ltp(["NSE:RELIANCE"], kite=fake_kite)

    assert fake_kite.ltp.call_count == 1
    assert result == {}


def test_get_ohlc_maps_response_directly():
    fake_kite = MagicMock()
    fake_kite.ohlc.return_value = {
        "NSE:RELIANCE": {"ohlc": {"open": 1, "high": 2, "low": 0.5, "close": 1.5}, "volume": 1000}
    }

    result = kite_client.get_ohlc(["NSE:RELIANCE"], kite=fake_kite)

    assert result["NSE:RELIANCE"]["volume"] == 1000
