# Kite Connect setup

## A pricing correction, upfront

The original project spec called this the "free tier," but as of this writing
(verified against Zerodha's own pricing page, zerodha.com/products/api) that's
not quite right for what this phase actually needs:

- **Free "Personal API"** covers order/GTT/alert management and portfolio
  data — trading *execution*, not market data.
- **Paid "Connect" plan — ₹500/month per API key** is what includes live
  market data (quotes, LTP, OHLC, historical candles) — which is exactly
  what `get_ltp()`/`get_ohlc()` in this project need.

So live price data for the dashboard requires the ₹500/month plan, not a
literal free tier. Confirm current pricing yourself at
https://zerodha.com/products/api/ before signing up, since pricing can change.
This doesn't change any of the code here — `kite_client.py` degrades
gracefully either way — but you should know the real cost before subscribing.

## 1. Register a Kite Connect app

1. Go to https://developers.kite.trade and log in with your Zerodha
   credentials.
2. Create a new app. You'll need a redirect URL — for local development,
   `http://127.0.0.1` is fine (Kite just needs *something* to redirect to;
   you'll read the `request_token` off that redirect URL manually).
3. Subscribe to the Connect plan (₹500/month, see above) if you want live
   market data, not just execution APIs.
4. Note your **API key** and **API secret** from the app's dashboard.

## 2. Configure `.env`

```bash
cp .env.example .env
```

Fill in:
```
KITE_API_KEY=your_api_key_here
KITE_API_SECRET=your_api_secret_here
```

Leave `KITE_ACCESS_TOKEN` blank — that gets filled in automatically by the
daily login flow below.

## 3. Daily login flow (access tokens expire every day)

This needs a human in the loop each trading day — Kite's login involves your
actual Zerodha password + 2FA, which can't be scripted end-to-end.

```python
from src.live import kite_client

# Step 1: get the login URL and open it in a browser
print(kite_client.get_login_url())
```

1. Open the printed URL in a browser, log in with your Zerodha credentials
   and 2FA.
2. You'll be redirected to your app's redirect URL with a `request_token`
   query parameter, e.g. `http://127.0.0.1/?request_token=AbCdEf123&...`.
   Copy the `request_token` value.
3. Exchange it for an access token:

```python
kite = kite_client.authenticate(request_token="AbCdEf123")
print(kite)  # an authenticated KiteConnect client, or None if it failed
```

This persists `KITE_ACCESS_TOKEN` into your `.env` file automatically. From
then on, `kite_client.get_client()`, `get_ltp()`, and `get_ohlc()` will use it
for the rest of the day, until it expires and you repeat this flow tomorrow.

## If you're on the free Personal tier (no paid Connect plan)

Authentication itself (`authenticate()`) works the same regardless of plan —
it's tied to your Zerodha login, not your API subscription. But `get_ltp()`
and `get_ohlc()` call live-market-data endpoints that the free Personal tier
doesn't include, so expect them to return `{}` with a log line like:

```
Kite call failed with PermissionException (not retrying -- this means your
API plan doesn't include this endpoint, e.g. the free Personal tier lacks
live market data; see docs/KITE_SETUP.md): ...
```

That's expected, not a bug — `kite_client.py` recognizes `PermissionException`
specifically and fails fast (no pointless retries) rather than treating it
like a transient rate-limit error. This is exactly the "Cached" vs "Live"
badge distinction the Phase 8 dashboard spec already anticipates: with the
free tier, the dashboard falls back to last-close prices from the cached
yfinance data everywhere, and that's a fully working, honest mode — nothing
downstream breaks because live data isn't available.

## 4. Verify it worked

```python
from src.live import kite_client

prices = kite_client.get_ltp(["NSE:RELIANCE", "NSE:TCS"])
print(prices)
```

If this prints real prices, you're set. If it prints `{}`, check the log
output — `kite_client` logs a clear reason (missing credentials, expired
token, or a failed API call) rather than crashing silently.

## Graceful degradation

Every function in `kite_client.py` returns `None`/`{}` rather than raising
when Kite isn't configured, the market is closed, or Kite is unreachable —
verified in Phase 7's evidence report. The rest of QuantEdge (ranking,
backtest, dashboard) works fully without this layer; it's purely additive
context on top of the cached historical data.
