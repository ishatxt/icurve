"""Read-only enrichment bridge for `atilaahmettaner/tradingmcp`.

The repository is vendored at ``vendor/tradingmcp`` (commit 898ccd3). Its MCP
server needs Python 3.10-3.13 and the `mcp` package, but its core services
(smart-money, news sentiment, Yahoo quote, market snapshot, backtest) use only
the standard library + httpx. This bridge loads those services straight from
``vendor/tradingmcp/src`` so the dashboard works on any Python where the app
runs, and never lets an upstream failure crash the page.

Enrichment is strictly read-only and supplementary. The custom 15m/1m liquidity
and FVG engine in ``engine/scanner.py`` is always the primary signal.
"""
from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Optional

VENDOR_SRC = Path(__file__).resolve().parent.parent / "vendor" / "tradingmcp" / "src"
_COMMIT = "898ccd33fcefedd9df80b4bc111e35a81adc8938"

_import_lock = threading.Lock()
_import_error: Optional[str] = None
_imported = False


def _ensure_path() -> None:
    """Put the vendored tradingmcp src folder on sys.path and load dotenv if present."""
    vendor_env = VENDOR_SRC.parent / ".env"
    if vendor_env.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(vendor_env, override=False)
        except Exception:
            pass
    src = str(VENDOR_SRC)
    if VENDOR_SRC.exists() and src not in sys.path:
        sys.path.insert(0, src)


def _load_modules() -> dict[str, Any]:
    """Lazily import the vendored service modules. Raises on failure."""
    global _imported, _import_error
    with _import_lock:
        if _imported:
            from tradingmcp.core.services import (  # type: ignore
                backtest_service,
                marketaux_service,
                smart_money_service,
                yahoo_finance_service,
            )

            return {
                "backtest": backtest_service,
                "news": marketaux_service,
                "smart_money": smart_money_service,
                "quote": yahoo_finance_service,
            }
        _ensure_path()
        try:
            from tradingmcp.core.services import (  # type: ignore
                backtest_service,
                marketaux_service,
                smart_money_service,
                yahoo_finance_service,
            )
        except Exception as exc:  # pragma: no cover - depends on vendor state
            _import_error = f"{type(exc).__name__}: {exc}"
            raise
        _imported = True
        _import_error = None
        return {
            "backtest": backtest_service,
            "news": marketaux_service,
            "smart_money": smart_money_service,
            "quote": yahoo_finance_service,
        }


def is_available() -> tuple[bool, Optional[str]]:
    """Check whether the vendored tradingmcp services can be imported."""
    try:
        _load_modules()
        return True, None
    except Exception as exc:
        return False, _import_error or f"{type(exc).__name__}: {exc}"


def _call_with_timeout(fn: Callable[[], Any], timeout: float, label: str) -> Any:
    """Run a blocking call in a worker thread and cap its wall time."""
    result: dict[str, Any] = {}

    def _runner() -> None:
        try:
            result["value"] = fn()
        except Exception as exc:  # capture, never propagate into the UI
            result["error"] = f"{type(exc).__name__}: {exc}"

    t = threading.Thread(target=_runner, name=f"tradingmcp-{label}", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return {"error": f"Timed out after {timeout:.0f}s"}
    if "error" in result:
        return {"error": result["error"]}
    return result.get("value", {"error": "No result"})


def _condense_smart_money(raw: Any) -> dict[str, Any]:
    """Keep the readable summary fields from analyze_smart_money."""
    if not isinstance(raw, dict):
        return {"error": "Unexpected smart-money response"}
    if raw.get("error"):
        return {"error": raw.get("error") if isinstance(raw.get("error"), str) else str(raw.get("error"))}
    out: dict[str, Any] = {}
    for key in ("symbol", "signal", "consensus", "summary", "bias", "score", "disclaimer", "note", "source"):
        if key in raw:
            out[key] = raw[key]
    # Include compact per-family readings.
    for key in ("mcdx_style", "banker_fund_oscillator", "volume_flow_composite"):
        val = raw.get(key)
        if isinstance(val, dict):
            out[key] = {
                k: v
                for k, v in val.items()
                if isinstance(v, (str, int, float, bool)) or v is None
            }
    if not out:
        # Fall back to scalar fields only.
        out = {k: v for k, v in raw.items() if isinstance(v, (str, int, float, bool))}
    out["_keys"] = [k for k in raw.keys() if k not in out][:15]
    return out


def _condense_sentiment(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"error": "Unexpected sentiment response"}
    out = {
        k: raw.get(k)
        for k in (
            "symbol",
            "sentiment_score",
            "sentiment_label",
            "posts_analyzed",
            "bullish_count",
            "bearish_count",
            "neutral_count",
            "provider",
            "error",
            "note",
        )
        if raw.get(k) is not None
    }
    posts = raw.get("top_posts") or raw.get("items") or []
    out["headlines"] = [
        {"title": p.get("title", "")[:140], "sentiment": p.get("sentiment", ""), "source": p.get("source", "")}
        for p in posts[:5]
        if isinstance(p, dict)
    ]
    return out


def _condense_quote(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"error": "Unexpected quote response"}
    keep = ("symbol", "price", "current_price", "regularMarketPrice", "change", "change_percent", "currency", "exchange", "market_state", "error", "note", "source")
    out = {k: raw[k] for k in keep if k in raw and raw[k] is not None}
    return out or {k: v for k, v in raw.items() if isinstance(v, (str, int, float, bool))}


def _condense_snapshot(raw: Any) -> dict[str, Any]:
    """Market snapshot can be large; keep a tiny top-level digest."""
    if not isinstance(raw, dict):
        return {"error": "Unexpected snapshot response"}
    if raw.get("error"):
        return {"error": str(raw.get("error"))}
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, (str, int, float, bool)) or val is None:
            out[key] = val
        elif isinstance(val, list):
            out[key] = val[:3]
        elif isinstance(val, dict):
            # Take up to 3 entries per group to keep the payload small.
            out[key] = dict(list(val.items())[:3])
    return out


def get_enrichment(
    symbol: str,
    yahoo_ticker: Optional[str] = None,
    enable: bool = True,
    include_snapshot: bool = True,
    include_backtest: bool = False,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Collect tradingmcp research context. Never raises.

    Args:
        symbol: Display ticker (e.g. RELIANCE.NS).
        yahoo_ticker: Symbol to send to tradingmcp/Yahoo. Defaults to ``symbol``.
        enable: Master switch from the UI.
        include_snapshot: Fetch the global market snapshot.
        include_backtest: Run the optional RSI backtest on daily data.
        timeout: Per-call timeout in seconds.
    """
    if not enable:
        return {"enabled": False, "available": None, "note": "tradingmcp enrichment is turned off."}

    ok, err = is_available()
    if not ok:
        return {
            "enabled": True,
            "available": False,
            "note": "tradingmcp enrichment is unavailable; the report uses the custom scanner only.",
            "error": err,
        }

    try:
        mods = _load_modules()
    except Exception as exc:
        return {"enabled": True, "available": False, "error": f"{type(exc).__name__}: {exc}"}

    tick = (yahoo_ticker or symbol or "").strip()
    errors: list[str] = []

    # Exchange is irrelevant once the symbol already has a Yahoo suffix.
    exchange = "NSE" if tick.upper().endswith(".NS") else "US"

    def _quote() -> Any:
        return mods["quote"].get_price(tick)

    def _smart_money() -> Any:
        return mods["smart_money"].analyze_smart_money(tick, exchange=exchange, period="6mo", interval="1d")

    def _sentiment() -> Any:
        return mods["news"].analyze_sentiment(tick, category="all", limit=20)

    def _snapshot() -> Any:
        return mods["quote"].get_market_snapshot()

    def _backtest() -> Any:
        return mods["backtest"].run_backtest(
            tick, "rsi", period="6mo", initial_capital=100_000.0,
            commission_pct=0.1, slippage_pct=0.05, interval="1d",
        )

    jobs: dict[str, Callable[[], Any]] = {
        "quote": _quote,
        "smart_money": _smart_money,
        "sentiment": _sentiment,
    }
    if include_snapshot:
        jobs["market_snapshot"] = _snapshot
    if include_backtest:
        jobs["backtest"] = _backtest

    raw: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(jobs)), thread_name_prefix="tcmcp") as pool:
        futures = {name: pool.submit(_call_with_timeout, fn, timeout, name) for name, fn in jobs.items()}
        for name, fut in futures.items():
            try:
                raw[name] = fut.result(timeout=timeout + 2.0)
            except FutureTimeout:
                raw[name] = {"error": f"Timed out after {timeout:.0f}s"}
            except Exception as exc:
                raw[name] = {"error": f"{type(exc).__name__}: {exc}"}

    for name, val in raw.items():
        if isinstance(val, dict) and val.get("error"):
            errors.append(f"{name}: {val['error']}")

    out: dict[str, Any] = {
        "enabled": True,
        "available": True,
        "source": f"atilaahmettaner/tradingmcp@{_COMMIT[:7]} (read-only)",
        "symbol": tick,
        "quote": _condense_quote(raw.get("quote")),
        "smart_money": _condense_smart_money(raw.get("smart_money")),
        "sentiment": _condense_sentiment(raw.get("sentiment")),
    }
    if include_snapshot and "market_snapshot" in raw:
        out["market_snapshot"] = _condense_snapshot(raw.get("market_snapshot"))
    if include_backtest and "backtest" in raw:
        bt = raw.get("backtest")
        if isinstance(bt, dict):
            out["backtest_rsi"] = {
                k: bt.get(k) for k in ("symbol", "strategy", "period", "metrics", "error") if k in bt
            }
        else:
            out["backtest_rsi"] = {"error": "Unexpected backtest response"}
    if errors:
        out["warnings"] = errors[:8]
        out["note"] = "Some tradingmcp sources were slow or unavailable; results are partial."
    return out


def summarize_for_ai(enrichment: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Compact version of the enrichment dict for the LLM payload."""
    if not enrichment or not enrichment.get("enabled"):
        return {"enabled": False, "note": "tradingmcp enrichment was not enabled."}
    if not enrichment.get("available"):
        return {
            "enabled": True,
            "available": False,
            "note": "tradingmcp enrichment was unavailable for this run.",
            "error": enrichment.get("error"),
        }
    out: dict[str, Any] = {
        "enabled": True,
        "available": True,
        "source": enrichment.get("source"),
        "quote": enrichment.get("quote"),
        "smart_money": enrichment.get("smart_money"),
        "sentiment": enrichment.get("sentiment"),
    }
    if enrichment.get("backtest_rsi"):
        out["backtest_rsi"] = enrichment["backtest_rsi"]
    if enrichment.get("warnings"):
        out["warnings"] = enrichment["warnings"]
    return out
