"""Initial public-data adapters for UNG and Henry Hub."""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from .contracts import DataValidationError, FetchedFrame, SourceSnapshot, validate_ohlcv

_MAX_PRICE_AGE_DAYS = 4


def _get(url: str, *, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "UNG-Forecast/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise DataValidationError(f"HTTP {response.status}: {url}")
            body = response.read()
    except Exception as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(f"download failed: {url}: {exc}") from exc
    if not body:
        raise DataValidationError(f"empty response: {url}")
    return body


def _snapshot(provider: str, instrument: str, url: str, raw: bytes, published: date) -> SourceSnapshot:
    return SourceSnapshot(
        provider=provider,
        instrument=instrument,
        retrieved_at=datetime.now(timezone.utc),
        published_through=published,
        content_sha256=hashlib.sha256(raw).hexdigest(),
        source_url=url,
    )


def fetch_nasdaq_ung() -> FetchedFrame:
    """Fetch completed daily UNG bars from Nasdaq's public historical endpoint."""
    today = datetime.now(ZoneInfo("America/New_York")).date()
    query = urllib.parse.urlencode({
        "assetclass": "etf", "fromdate": "2007-04-18", "todate": today.isoformat(), "limit": "5000"
    })
    url = f"https://api.nasdaq.com/api/quote/UNG/historical?{query}"
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/",
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
        payload = json.loads(raw)
        rows = payload["data"]["tradesTable"]["rows"]
        frame = pd.DataFrame(rows)
        aliases = {"".join(c for c in str(x).lower() if c.isalnum()): x for x in frame.columns}
        names = {
            "session": aliases.get("date"), "open": aliases.get("open"),
            "high": aliases.get("high"), "low": aliases.get("low"),
            "close": aliases.get("close") or aliases.get("closelast") or aliases.get("lastsaleprice"),
            "volume": aliases.get("volume"),
        }
        if any(value is None for value in names.values()):
            raise ValueError(f"missing Nasdaq columns: {list(frame.columns)}")
        frame = frame[[names[key] for key in names]]
        frame.columns = list(names)
        frame["session"] = pd.to_datetime(frame["session"], errors="raise").dt.normalize()
        for column in ("open", "high", "low", "close", "volume"):
            frame[column] = pd.to_numeric(frame[column].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False), errors="raise")
        frame = frame.set_index("session").sort_index()
    except Exception as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(f"Nasdaq response schema invalid: {exc}") from exc
    frame = validate_ohlcv(frame)
    frame = frame.loc[frame.index.date < today]
    if len(frame) < 500:
        raise DataValidationError(f"Nasdaq returned too little history: {len(frame)} rows")
    latest = frame.index[-1].date()
    if (today - latest).days > _MAX_PRICE_AGE_DAYS:
        raise DataValidationError(f"Nasdaq history is stale: {latest}")
    return FetchedFrame(frame, _snapshot("nasdaq", "UNG", url, raw, latest), raw)


def fetch_alpaca_ung(api_key: str, secret_key: str, *, feed: str = "iex") -> FetchedFrame:
    """Fetch completed daily UNG bars from Alpaca's authenticated stock-bars API."""
    if not api_key or not secret_key:
        raise DataValidationError(
            "Alpaca credentials were not found. In Streamlit Secrets set [alpaca] api_key and "
            "secret_key, or top-level ALPACA_API_KEY and ALPACA_SECRET_KEY, then restart the app."
        )
    if feed not in {"iex", "sip"}:
        raise DataValidationError("Alpaca feed must be either 'iex' or 'sip'")

    today = datetime.now(ZoneInfo("America/New_York")).date()
    base_url = "https://data.alpaca.markets/v2/stocks/UNG/bars"
    params = {
        "timeframe": "1Day",
        "start": "2007-04-18",
        "end": today.isoformat(),
        "limit": "10000",
        "adjustment": "split",
        "feed": feed,
        "sort": "asc",
    }
    page_token = None
    seen_tokens: set[str] = set()
    bars: list[dict] = []
    raw_pages: list[bytes] = []

    while True:
        if page_token:
            if page_token in seen_tokens:
                raise DataValidationError("Alpaca pagination repeated a page token")
            seen_tokens.add(page_token)
            params["page_token"] = page_token
        else:
            params.pop("page_token", None)

        url = f"{base_url}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(url, headers={
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": secret_key,
            "Accept": "application/json",
            "User-Agent": "UNG-Forecast/0.1",
        })
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
            payload = json.loads(raw)
        except Exception as exc:
            raise DataValidationError(f"Alpaca {feed} bars request failed: {exc}") from exc

        raw_pages.append(raw)
        page_bars = payload.get("bars")
        if not isinstance(page_bars, list):
            raise DataValidationError(f"Alpaca response has no bars list: {payload}")
        bars.extend(page_bars)
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not bars:
        raise DataValidationError("Alpaca returned no UNG daily bars")

    try:
        frame = pd.DataFrame({
            "session": pd.to_datetime([bar["t"] for bar in bars], utc=True)
                .tz_convert("America/New_York").tz_localize(None).normalize(),
            "open": [bar["o"] for bar in bars],
            "high": [bar["h"] for bar in bars],
            "low": [bar["l"] for bar in bars],
            "close": [bar["c"] for bar in bars],
            "volume": [bar["v"] for bar in bars],
        }).set_index("session").sort_index()
    except (KeyError, TypeError, ValueError) as exc:
        raise DataValidationError(f"Alpaca bar schema invalid: {exc}") from exc

    frame = validate_ohlcv(frame)
    frame = frame.loc[frame.index.date < today]
    if len(frame) < 500:
        raise DataValidationError(f"Alpaca returned too little completed history: {len(frame)} rows")
    latest = frame.index[-1].date()
    if (today - latest).days > _MAX_PRICE_AGE_DAYS:
        raise DataValidationError(f"Alpaca {feed} history is stale: {latest}")

    raw = b"\n".join(raw_pages)
    url = f"{base_url}?{urllib.parse.urlencode({key: value for key, value in params.items() if key != 'page_token'})}"
    return FetchedFrame(frame, _snapshot(f"alpaca_{feed}", "UNG", url, raw, latest), raw)


def fetch_ung_with_fallback(
    *, alpaca_api_key: str | None = None, alpaca_secret_key: str | None = None,
    alpaca_feed: str = "iex",
) -> FetchedFrame:
    """Try Nasdaq first, then Alpaca when valid Alpaca credentials are configured."""
    try:
        return fetch_nasdaq_ung()
    except DataValidationError as nasdaq_error:
        if not alpaca_api_key or not alpaca_secret_key:
            raise DataValidationError(
                f"Nasdaq price refresh failed and Alpaca fallback is not configured: {nasdaq_error}"
            ) from nasdaq_error
        try:
            return fetch_alpaca_ung(alpaca_api_key, alpaca_secret_key, feed=alpaca_feed)
        except DataValidationError as alpaca_error:
            raise DataValidationError(
                f"Nasdaq refresh failed ({nasdaq_error}); Alpaca fallback also failed ({alpaca_error})"
            ) from alpaca_error
