"""Market data providers: yfinance (default) and DhanHQ v2 intraday API.

Both return clean OHLCV DataFrames indexed by tz-naive DatetimeIndex with
columns: open, high, low, close, volume.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any, Optional

import pandas as pd
import requests
from dotenv import load_dotenv

from engine.scanner import normalize_ohlc

load_dotenv()

SOURCE_YFINANCE = "yfinance"
SOURCE_DHAN = "DhanHQ API"

DHAN_INTRADAY_URL = "https://api.dhan.co/v2/charts/intraday"

# Index / ticker aliases for Yahoo Finance.
YF_ALIASES = {
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "NIFTY 50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "BANKNIFTY50": "^NSEBANK",
    "SENSEX": "^BSESN",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MID_SELECT.NS",
}

# Common NSE security IDs for DhanHQ v2 (numeric IDs are assigned by the exchange).
# Unknown tickers: set DHAN_SECURITY_ID in .env or add the ID in the sidebar.
DHAN_SECURITY_IDS: dict[str, dict[str, str]] = {
    "RELIANCE": {"securityId": "2885", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "TCS": {"securityId": "11536", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "HDFCBANK": {"securityId": "1333", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "ICICIBANK": {"securityId": "4963", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "INFY": {"securityId": "1594", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "SBIN": {"securityId": "3045", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "ITC": {"securityId": "1660", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "LT": {"securityId": "11483", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "AXISBANK": {"securityId": "5900", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "BHARTIARTL": {"securityId": "10604", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "KOTAKBANK": {"securityId": "1922", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "HINDUNILVR": {"securityId": "1394", "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"},
    "NIFTY": {"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
    "NIFTY 50": {"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
    "BANKNIFTY": {"securityId": "25", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
    "BANK NIFTY": {"securityId": "25", "exchangeSegment": "IDX_I", "instrument": "INDEX"},
}


class MarketDataError(RuntimeError):
    """User-facing data-provider error."""


def yahoo_symbol(symbol: str) -> str:
    """Map a user ticker to a Yahoo Finance symbol (NSE default)."""
    s = (symbol or "").strip().upper()
    if not s:
        raise MarketDataError("Ticker is empty. Example: RELIANCE.NS, TCS.NS, NIFTY")
    if s in YF_ALIASES:
        return YF_ALIASES[s]
    if s.startswith("^") or "." in s or "=" in s or "-" in s:
        return s
    # Bare Indian equity ticker -> NSE suffix.
    return f"{s}.NS"


def fetch_yfinance(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Download OHLCV from Yahoo Finance. Handles new MultiIndex columns."""
    import yfinance as yf

    ysym = yahoo_symbol(symbol)
    try:
        raw = yf.download(
            ysym,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # network / parser error
        raise MarketDataError(f"yfinance download failed for {ysym}: {exc}") from exc

    if raw is None or len(raw) == 0:
        raise MarketDataError(
            f"yfinance returned no {interval} candles for {ysym}. "
            "Check the ticker (NSE stocks need .NS, e.g. RELIANCE.NS) or the market hours."
        )
    try:
        return normalize_ohlc(raw)
    except ValueError as exc:
        raise MarketDataError(f"yfinance data for {ysym} could not be normalized: {exc}") from exc


def _dhan_target(symbol: str, security_id: Optional[str] = None) -> dict[str, str]:
    """Resolve securityId / exchangeSegment / instrument for a ticker."""
    s = (symbol or "").strip().upper()
    env_id = (os.getenv("DHAN_SECURITY_ID") or "").strip()
    if security_id is not None and str(security_id).strip():
        sid = str(security_id).strip()
        base = DHAN_SECURITY_IDS.get(s, {"exchangeSegment": "NSE_EQ", "instrument": "EQUITY"})
        return {**base, "securityId": sid}
    if s in DHAN_SECURITY_IDS:
        return dict(DHAN_SECURITY_IDS[s])
    # Strip Yahoo suffix: RELIANCE.NS -> RELIANCE; BSE: 500325.BO stays as-is.
    bare = s.split(".")[0]
    if bare in DHAN_SECURITY_IDS:
        return dict(DHAN_SECURITY_IDS[bare])
    if env_id:
        return {"securityId": env_id, "exchangeSegment": "NSE_EQ", "instrument": "EQUITY"}
    raise MarketDataError(
        f"No DhanHQ security ID is known for '{symbol}'. "
        "Enter the numeric security ID in the sidebar field, or set DHAN_SECURITY_ID in .env. "
        "IDs are listed at https://dhanhq.co/docs/v2/instruments/"
    )


def fetch_dhan_intraday(
    symbol: str,
    interval: str,
    security_id: Optional[str] = None,
    days_back: int = 5,
) -> pd.DataFrame:
    """Fetch intraday candles from DhanHQ v2 `/charts/intraday`."""
    client_id = (os.getenv("DHAN_CLIENT_ID") or "").strip()
    token = (os.getenv("DHAN_ACCESS_TOKEN") or "").strip()
    if not client_id or not token:
        raise MarketDataError(
            "DhanHQ credentials are not configured. Add DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN "
            "to your .env file, then restart Streamlit. Or switch the data source to yfinance."
        )
    target = _dhan_target(symbol, security_id)
    minutes = 15 if interval == "15m" else 1
    now = datetime.now()
    from_dt = now - timedelta(days=max(days_back, 1))
    payload: dict[str, Any] = {
        "securityId": target["securityId"],
        "exchangeSegment": target["exchangeSegment"],
        "instrument": target["instrument"],
        "interval": str(minutes),
        "oi": False,
        "fromDate": from_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "toDate": now.strftime("%Y-%m-%d %H:%M:%S"),
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "access-token": token,
        "client-id": client_id,
    }
    try:
        resp = requests.post(DHAN_INTRADAY_URL, json=payload, headers=headers, timeout=20)
    except requests.RequestException as exc:
        raise MarketDataError(f"DhanHQ request failed: {exc}") from exc

    if resp.status_code == 401:
        raise MarketDataError(
            "DhanHQ rejected the credentials (401). Check DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN in .env. "
            "Access tokens expire daily."
        )
    if resp.status_code == 429:
        raise MarketDataError("DhanHQ rate limit hit (429). Wait a few seconds and retry.")
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = resp.json().get("errorMessage") or resp.json().get("message") or ""
        except Exception:
            detail = resp.text[:200]
        raise MarketDataError(f"DhanHQ error {resp.status_code}: {detail or resp.reason}")

    try:
        body = resp.json()
        ts = body.get("timestamp") or []
        if not ts:
            raise MarketDataError(
                f"DhanHQ returned no {interval} candles for {symbol} (market closed or no data for this range)."
            )
        frame = pd.DataFrame(
            {
                "open": body.get("open", []),
                "high": body.get("high", []),
                "low": body.get("low", []),
                "close": body.get("close", []),
                "volume": body.get("volume", []),
                "timestamp": ts,
            }
        )
    except MarketDataError:
        raise
    except Exception as exc:
        raise MarketDataError(f"DhanHQ response could not be parsed: {exc}") from exc

    frame["timestamp"] = (
        pd.to_datetime(frame["timestamp"], unit="s", utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    frame = frame.set_index("timestamp")
    try:
        return normalize_ohlc(frame)
    except ValueError as exc:
        raise MarketDataError(f"DhanHQ data for {symbol} is empty or invalid: {exc}") from exc


def get_market_data(
    source: str,
    symbol: str,
    security_id: Optional[str] = None,
) -> dict[str, pd.DataFrame]:
    """Fetch both timeframes. Returns {"15m": df, "1m": df}."""
    if source == SOURCE_DHAN:
        df15 = fetch_dhan_intraday(symbol, "15m", security_id=security_id, days_back=5)
        df1 = fetch_dhan_intraday(symbol, "1m", security_id=security_id, days_back=2)
        return {"15m": df15, "1m": df1}
    if source == SOURCE_YFINANCE:
        df15 = fetch_yfinance(symbol, period="5d", interval="15m")
        df1 = fetch_yfinance(symbol, period="1d", interval="1m")
        return {"15m": df15, "1m": df1}
    raise MarketDataError(f"Unknown data source: {source}")
