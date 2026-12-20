"""Wickless Liquidity & Fair Value Gap (FVG) engine.

Pure pandas logic, no network access. Works on any OHLC DataFrame whose index
is a DatetimeIndex and whose columns include open/high/low/close (case
insensitive).

Concepts
--------
* Upper liquidity line ("red wickless top"): a red candle (close < open) with
  no top wick, i.e. (high - open) / high <= tol. The candle's high is the level.
* Lower liquidity line ("green wickless bottom"): a green candle
  (close > open) with no bottom wick, i.e. (open - low) / low <= tol. The
  candle's low is the level.
* Sweep vs break: later candles are tested against each level.
* Alignment gate: 15m events are confirmed (or not) by 1m price action inside
  a time window.
* FVG: after a sweep/rejection, the 3-candle reaction sequence is scanned for a
  gap. If it does not form, the level is flagged explicitly as
  "No FVG Reaction — Breakout/Continuation".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any, Optional

import pandas as pd

DEFAULT_TOL = 0.0001  # 0.01 %
NO_FVG_FLAG = "No FVG Reaction — Breakout/Continuation"

# Event / status labels
UPPER_WICKLESS = "UPPER_WICKLESS"
LOWER_WICKLESS = "LOWER_WICKLESS"
UPPER_SWEEP = "UPPER_SWEEP"
UPPER_BREAKOUT = "UPPER_BREAKOUT"
LOWER_SWEEP = "LOWER_SWEEP"
LOWER_BREAKDOWN = "LOWER_BREAKDOWN"
STATUS_ACTIVE = "ACTIVE"
STATUS_SWEPT = "SWEPT"
STATUS_BROKEN = "BROKEN"

ALIGNED_BEARISH = "ALIGNED_BEARISH"
ALIGNED_BULLISH = "ALIGNED_BULLISH"
CONFLICTING = "CONFLICTING"
WATCHING = "WATCHING"


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class LiquidityLevel:
    """One wickless liquidity line plus its latest cross/sweep state."""

    timeframe: str
    kind: str  # "upper" | "lower"
    timestamp: pd.Timestamp  # candle that created the line
    price: float
    status: str = STATUS_ACTIVE  # ACTIVE | SWEPT | BROKEN
    event: Optional[str] = None  # UPPER_SWEEP, UPPER_BREAKOUT, ...
    event_time: Optional[pd.Timestamp] = None
    event_index: Optional[int] = None  # positional index of event candle
    event_price: Optional[float] = None
    source_index: int = -1
    fvg_status: str = "Pending"  # or NO_FVG_FLAG / "FVG DETECTED"
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_row(self) -> dict[str, Any]:
        return {
            "timeframe": self.timeframe,
            "kind": self.kind,
            "timestamp": self.timestamp,
            "price": round(float(self.price), 4),
            "status": self.status,
            "event": self.event or "",
            "event_time": self.event_time,
            "event_price": self.event_price,
            "fvg_status": self.fvg_status,
        }


@dataclass
class FVG:
    """Three-candle Fair Value Gap."""

    timeframe: str
    direction: str  # "bullish" | "bearish"
    timestamp: pd.Timestamp  # time of c3 (the confirming candle)
    top: float
    bottom: float
    source_level: Optional[float] = None
    note: str = ""

    def to_row(self) -> dict[str, Any]:
        return {
            "timeframe": self.timeframe,
            "direction": self.direction,
            "timestamp": self.timestamp,
            "top": round(float(self.top), 4),
            "bottom": round(float(self.bottom), 4),
            "source_level": None if self.source_level is None else round(float(self.source_level), 4),
            "note": self.note,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean OHLCV DataFrame with lowercase columns and a sorted, tz-naive DatetimeIndex."""
    if df is None or len(df) == 0:
        raise ValueError("No candles to normalize.")
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        # yfinance group_by="column" -> level 0 is field, level 1 is ticker
        out.columns = [
            str(col[0]) if isinstance(col, tuple) else str(col) for col in out.columns
        ]
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    rename = {"adj close": "adj_close", "stock splits": "stock_splits"}
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})
    needed = ["open", "high", "low", "close"]
    missing = [c for c in needed if c not in out.columns]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = pd.DatetimeIndex(out.index).astype("datetime64[ns]")
    if "volume" not in out.columns:
        out["volume"] = 0.0
    keep = needed + ["volume"]
    out = out[keep].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=needed)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        raise ValueError("No valid candles after cleaning.")
    return out


def _clean_tol(tol: float) -> float:
    return max(0.0, float(tol))


# --------------------------------------------------------------------------- #
# A. Directional wickless liquidity detection
# --------------------------------------------------------------------------- #
def detect_wickless_masks(df: pd.DataFrame, tol: float = DEFAULT_TOL) -> pd.DataFrame:
    """Vectorized boolean masks: red_no_top_wick and green_no_bottom_wick."""
    tol = _clean_tol(tol)
    d = normalize_ohlc(df)
    red = d["close"] < d["open"]
    green = d["close"] > d["open"]
    high = d["high"].where(d["high"] > 0)
    low = d["low"].where(d["low"] > 0)
    red_no_top = red & (((d["high"] - d["open"]) / high) <= tol)
    green_no_bottom = green & (((d["open"] - d["low"]) / low) <= tol)
    return pd.DataFrame(
        {"red_no_top_wick": red_no_top.fillna(False), "green_no_bottom_wick": green_no_bottom.fillna(False)},
        index=d.index,
    )


def detect_wickless_levels(
    df: pd.DataFrame, timeframe: str = "15m", tol: float = DEFAULT_TOL
) -> list[LiquidityLevel]:
    """Find every red candle with no top wick (upper line) and green candle with no bottom wick (lower line)."""
    d = normalize_ohlc(df)
    masks = detect_wickless_masks(d, tol)
    levels: list[LiquidityLevel] = []
    for pos, (ts, row) in enumerate(d.iterrows()):
        if bool(masks["red_no_top_wick"].iat[pos]):
            levels.append(
                LiquidityLevel(
                    timeframe=timeframe,
                    kind="upper",
                    timestamp=ts,
                    price=float(row["high"]),
                    source_index=pos,
                )
            )
        if bool(masks["green_no_bottom_wick"].iat[pos]):
            levels.append(
                LiquidityLevel(
                    timeframe=timeframe,
                    kind="lower",
                    timestamp=ts,
                    price=float(row["low"]),
                    source_index=pos,
                )
            )
    levels.sort(key=lambda lv: (lv.timestamp, lv.kind))
    return levels


# --------------------------------------------------------------------------- #
# B. Cross / sweep detection
# --------------------------------------------------------------------------- #
def detect_crosses(
    df: pd.DataFrame, levels: list[LiquidityLevel], tol: float = 0.0
) -> list[LiquidityLevel]:
    """Test each liquidity line against all later candles; update status/event in place.

    * Upper line at L:
        sweep    -> high > L and close <= L
        breakout -> close > L
    * Lower line at L:
        sweep    -> low < L and close >= L
        breakdown -> close < L

    ``tol`` adds a tiny optional buffer to the sweep test (default 0 = exact).
    """
    d = normalize_ohlc(df)
    highs = d["high"].to_numpy()
    lows = d["low"].to_numpy()
    closes = d["close"].to_numpy()
    index = d.index
    n = len(d)
    buf = max(0.0, float(tol))

    for lv in levels:
        start = lv.source_index + 1
        if start < 0:
            # Level came from another frame: start from the first candle after its own timestamp.
            start = int(index.searchsorted(lv.timestamp, side="right"))
        if start >= n:
            continue
        for pos in range(max(start, 0), n):
            event: Optional[str] = None
            if lv.kind == "upper":
                if closes[pos] > lv.price:
                    event = UPPER_BREAKOUT
                elif highs[pos] > lv.price * (1.0 + buf) and closes[pos] <= lv.price:
                    event = UPPER_SWEEP
            else:
                if closes[pos] < lv.price:
                    event = LOWER_BREAKDOWN
                elif lows[pos] < lv.price * (1.0 - buf) and closes[pos] >= lv.price:
                    event = LOWER_SWEEP
            if event is None:
                continue
            lv.events.append(
                {"event": event, "time": index[pos], "price": float(closes[pos]), "index": pos}
            )
            lv.status = STATUS_BROKEN if event in (UPPER_BREAKOUT, LOWER_BREAKDOWN) else STATUS_SWEPT
            lv.event = event
            lv.event_time = index[pos]
            lv.event_index = pos
            lv.event_price = float(closes[pos])
    return levels


def detect_liquidity(
    df: pd.DataFrame, timeframe: str = "15m", tol: float = DEFAULT_TOL
) -> list[LiquidityLevel]:
    """Detect wickless lines and then track sweeps/breakouts on later candles."""
    d = normalize_ohlc(df)
    levels = detect_wickless_levels(d, timeframe=timeframe, tol=tol)
    return detect_crosses(d, levels)


# --------------------------------------------------------------------------- #
# D. If / Else reaction -> Fair Value Gap
# --------------------------------------------------------------------------- #
def _fvg_in_sequence(c1: pd.Series, c2: pd.Series, c3: pd.Series, direction: str) -> Optional[tuple[float, float]]:
    """Return (top, bottom) of a 3-candle FVG in ``direction`` or None."""
    if direction == "bearish" and float(c1["low"]) > float(c3["high"]):
        return float(c1["low"]), float(c3["high"])
    if direction == "bullish" and float(c1["high"]) < float(c3["low"]):
        return float(c3["low"]), float(c1["high"])
    return None


def detect_all_fvgs(
    df: pd.DataFrame, timeframe: str = "15m", direction: Optional[str] = None
) -> list[FVG]:
    """Scan every 3-candle sequence for a Fair Value Gap.

    Bearish FVG: c1.low > c3.high -> zone [c3.high, c1.low]
    Bullish FVG: c1.high < c3.low -> zone [c1.high, c3.low]
    """
    d = normalize_ohlc(df)
    fvgs: list[FVG] = []
    if len(d) < 3:
        return fvgs
    highs = d["high"].to_numpy()
    lows = d["low"].to_numpy()
    index = d.index
    for i in range(2, len(d)):
        c1_high, c1_low = highs[i - 2], lows[i - 2]
        c3_high, c3_low = highs[i], lows[i]
        if direction in (None, "bearish") and c1_low > c3_high:
            fvgs.append(
                FVG(
                    timeframe=timeframe,
                    direction="bearish",
                    timestamp=index[i],
                    top=float(c1_low),
                    bottom=float(c3_high),
                    note=f"3-candle imbalance c1={index[i - 2]} c3={index[i]}",
                )
            )
        if direction in (None, "bullish") and c1_high < c3_low:
            fvgs.append(
                FVG(
                    timeframe=timeframe,
                    direction="bullish",
                    timestamp=index[i],
                    top=float(c3_low),
                    bottom=float(c1_high),
                    note=f"3-candle imbalance c1={index[i - 2]} c3={index[i]}",
                )
            )
    return fvgs


def _capture_reaction_candles(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Bar-by-bar reaction markers (used for charting, optional)."""
    return []


def detect_reaction_fvgs(
    df: pd.DataFrame,
    levels: list[LiquidityLevel],
    timeframe: str = "15m",
    max_follow_bars: int = 2,
) -> tuple[list[FVG], list[LiquidityLevel]]:
    """If/Else: for each crossed level, look for an FVG in the reaction sequence.

    * IF the level was swept (rejection/bounce), scan the 3-candle sequence
      ending at the event candle and up to ``max_follow_bars`` candles after it,
      in the reaction direction (upper sweep -> bearish FVG, lower sweep ->
      bullish FVG).
    * ELSE (breakout/breakdown or no imbalance) flag the level with
      ``NO_FVG_FLAG``.

    Returns (fvgs, updated_levels).
    """
    d = normalize_ohlc(df)
    n = len(d)
    fvgs: list[FVG] = []

    for lv in levels:
        lv.fvg_status = "Pending"
        if lv.event is None or lv.event_index is None:
            continue
        if lv.status != STATUS_SWEPT:
            lv.fvg_status = NO_FVG_FLAG
            continue

        direction = "bearish" if lv.kind == "upper" else "bullish"
        ev_idx = lv.event_index
        found: Optional[FVG] = None
        # Candidate sequences end at ev_idx .. ev_idx + max_follow_bars
        # (never earlier than the sweep itself, so the gap belongs to the reaction).
        for i in range(ev_idx, min(n - 1, ev_idx + max_follow_bars) + 1):
            if i < 2:
                continue
            c1, c2, c3 = d.iloc[i - 2], d.iloc[i - 1], d.iloc[i]
            zone = _fvg_in_sequence(c1, c2, c3, direction)
            if zone is None:
                continue
            top, bottom = zone
            found = FVG(
                timeframe=timeframe,
                direction=direction,
                timestamp=d.index[i],
                top=top,
                bottom=bottom,
                source_level=lv.price,
                note=f"Reaction after {lv.event} at {lv.event_time}",
            )
            lv.fvg_status = "FVG DETECTED"
            break
        if found is not None:
            fvgs.append(found)
        else:
            lv.fvg_status = NO_FVG_FLAG
    return fvgs, levels


# --------------------------------------------------------------------------- #
# C. Multi-timeframe cross-check gate (15m <-> 1m)
# --------------------------------------------------------------------------- #
def _in_window(ts: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    return start <= ts <= end


def cross_check_alignment(
    levels_15m: list[LiquidityLevel],
    df_1m: pd.DataFrame,
    levels_1m: Optional[list[LiquidityLevel]] = None,
    window_minutes: int = 30,
) -> dict[str, Any]:
    """Cross-check the latest 15m liquidity event against 1m price action.

    Window: [event_time - window_minutes, event_time + window_minutes], clipped
    to the 1m data range. Confirmation rules for an upper (bearish) 15m event:
      * a 1m red wickless-top next to the level, or
      * a 1m upper sweep (high > level and close <= level), or
      * a 1m upper-level sweep event in the window.
    For a lower (bullish) 15m event: green wickless-bottom / lower sweep /
    lower-level sweep event. Opposite-only evidence -> CONFLICTING. No evidence
    -> WATCHING.
    """
    d1 = normalize_ohlc(df_1m)
    tol = DEFAULT_TOL
    if levels_1m is None:
        levels_1m = detect_liquidity(d1, timeframe="1m", tol=tol)

    # Latest 15m event across both directions.
    candidates = [lv for lv in levels_15m if lv.event is not None and lv.event_time is not None]
    if not candidates:
        return {
            "status": WATCHING,
            "reason": "No 15m liquidity cross/sweep yet — levels are still ACTIVE.",
            "event_15m": None,
            "confirmations_1m": [],
            "window": {"start": None, "end": None, "minutes": window_minutes},
        }
    # Prefer the most recent event; tie-break on sweep over breakout.
    candidates.sort(
        key=lambda lv: (lv.event_time, 0 if lv.status == STATUS_SWEPT else 1), reverse=True
    )
    latest = candidates[0]
    w_start = latest.event_time - timedelta(minutes=window_minutes)
    w_end = latest.event_time + timedelta(minutes=window_minutes)
    data_start, data_end = d1.index[0], d1.index[-1]
    win_start = max(w_start, data_start)
    win_end = min(w_end, data_end)

    m1 = detect_wickless_masks(d1, tol)
    one_min_slice = d1.loc[(d1.index >= win_start) & (d1.index <= win_end)]
    masks_slice = m1.loc[(m1.index >= win_start) & (m1.index <= win_end)]

    bearish_evidence: list[str] = []
    bullish_evidence: list[str] = []

    for ts, row in one_min_slice.iterrows():
        high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
        # 1m wickless candles inside the window
        if bool(masks_slice.at[ts, "red_no_top_wick"]):
            bearish_evidence.append(f"1m red wickless top at {ts} (high {high:.4f})")
        if bool(masks_slice.at[ts, "green_no_bottom_wick"]):
            bullish_evidence.append(f"1m green wickless bottom at {ts} (low {low:.4f})")
        # 1m direct sweep of the 15m level price
        if high > latest.price and close <= latest.price:
            bearish_evidence.append(f"1m sweep/rejection of {latest.price:.4f} at {ts} (close {close:.4f})")
        if low < latest.price and close >= latest.price:
            bullish_evidence.append(f"1m sweep/bounce of {latest.price:.4f} at {ts} (close {close:.4f})")

    # 1m wickless lines that were swept inside the window
    for lv1 in levels_1m:
        if lv1.event_time is None or lv1.status != STATUS_SWEPT:
            continue
        if not _in_window(lv1.event_time, win_start, win_end):
            continue
        if lv1.kind == "upper":
            bearish_evidence.append(f"1m upper line {lv1.price:.4f} swept at {lv1.event_time}")
        else:
            bullish_evidence.append(f"1m lower line {lv1.price:.4f} swept at {lv1.event_time}")

    bearish_15m = latest.kind == "upper"
    expected = bearish_evidence if bearish_15m else bullish_evidence
    opposite = bullish_evidence if bearish_15m else bearish_evidence

    side = "upper (bearish liquidity)" if bearish_15m else "lower (bullish liquidity)"
    continuation_note = ""
    if latest.status == STATUS_BROKEN:
        continuation_note = (
            f" Note: the 15m event is a {'breakout' if bearish_15m else 'breakdown'} "
            "(close through the line = continuation), not a rejection sweep — treat this alignment with caution."
        )

    if expected:
        status = ALIGNED_BEARISH if bearish_15m else ALIGNED_BULLISH
        reason = (
            f"15m {side} {latest.event} at {latest.price:.4f} is confirmed by 1m price action "
            f"inside the window.{continuation_note}"
        )
        confirmations = expected[:12]
    elif opposite:
        status = CONFLICTING
        reason = (
            f"15m {side} {latest.event} at {latest.price:.4f} has only opposite 1m signals "
            f"inside the window.{continuation_note}"
        )
        confirmations = opposite[:12]
    else:
        status = WATCHING
        reason = (
            f"15m {side} {latest.event} at {latest.price:.4f} is not confirmed by 1m price action yet."
            f"{continuation_note}"
        )
        confirmations = []

    return {
        "status": status,
        "bias": "Bearish" if status == ALIGNED_BEARISH else "Bullish" if status == ALIGNED_BULLISH
        else ("Neutral (conflict)" if status == CONFLICTING else "Neutral (watching)"),
        "reason": reason,
        "event_15m": {
            "kind": latest.kind,
            "price": round(latest.price, 4),
            "line_time": latest.timestamp,
            "event": latest.event,
            "event_time": latest.event_time,
            "status": latest.status,
            "timeframe": "15m",
        },
        "confirmations_1m": confirmations,
        "opposite_signals_1m": opposite[:6],
        "window": {"start": win_start, "end": win_end, "minutes": window_minutes},
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _serialize_levels(levels: list[LiquidityLevel]) -> list[dict[str, Any]]:
    out = []
    for lv in levels:
        row = lv.to_row()
        row["timestamp"] = lv.timestamp.strftime("%Y-%m-%d %H:%M")
        row["event_time"] = lv.event_time.strftime("%Y-%m-%d %H:%M") if lv.event_time is not None else ""
        out.append(row)
    return out


def _serialize_fvgs(fvgs: list[FVG]) -> list[dict[str, Any]]:
    out = []
    for f in fvgs:
        row = f.to_row()
        row["timestamp"] = f.timestamp.strftime("%Y-%m-%d %H:%M")
        out.append(row)
    return out


def run_scan(
    df_15m: pd.DataFrame,
    df_1m: pd.DataFrame,
    symbol: str = "",
    tol: float = DEFAULT_TOL,
    window_minutes: int = 30,
) -> dict[str, Any]:
    """Run the full engine on 15m + 1m candles and return a JSON-ready result."""
    d15 = normalize_ohlc(df_15m)
    d1 = normalize_ohlc(df_1m)

    levels_15m = detect_liquidity(d15, timeframe="15m", tol=tol)
    levels_1m = detect_liquidity(d1, timeframe="1m", tol=tol)

    fvgs_15m, levels_15m = detect_reaction_fvgs(d15, levels_15m, timeframe="15m")
    fvgs_1m, levels_1m = detect_reaction_fvgs(d1, levels_1m, timeframe="1m")

    alignment = cross_check_alignment(
        levels_15m, d1, levels_1m=levels_1m, window_minutes=window_minutes
    )

    current_price = float(d1["close"].iloc[-1])
    last_15m_price = float(d15["close"].iloc[-1])

    no_fvg_15m = [lv for lv in levels_15m if lv.fvg_status == NO_FVG_FLAG]
    no_fvg_1m = [lv for lv in levels_1m if lv.fvg_status == NO_FVG_FLAG]

    def _count(levels: list[LiquidityLevel], kind: str, status: str) -> int:
        return sum(1 for lv in levels if lv.kind == kind and lv.status == status)

    summary = {
        "symbol": symbol,
        "current_price": round(current_price, 4),
        "last_15m_close": round(last_15m_price, 4),
        "tol": tol,
        "window_minutes": window_minutes,
        "alignment": alignment,
        "levels_15m": _serialize_levels(levels_15m),
        "levels_1m": _serialize_levels(levels_1m),
        "fvgs_15m": _serialize_fvgs(fvgs_15m),
        "fvgs_1m": _serialize_fvgs(fvgs_1m),
        "no_fvg_reaction": {
            "15m": _serialize_levels(no_fvg_15m),
            "1m": _serialize_levels(no_fvg_1m),
        },
        "active_counts": {
            "15m": {
                "upper_active": _count(levels_15m, "upper", STATUS_ACTIVE),
                "lower_active": _count(levels_15m, "lower", STATUS_ACTIVE),
                "upper_swept": _count(levels_15m, "upper", STATUS_SWEPT),
                "lower_swept": _count(levels_15m, "lower", STATUS_SWEPT),
                "upper_broken": _count(levels_15m, "upper", STATUS_BROKEN),
                "lower_broken": _count(levels_15m, "lower", STATUS_BROKEN),
            },
            "1m": {
                "upper_active": _count(levels_1m, "upper", STATUS_ACTIVE),
                "lower_active": _count(levels_1m, "lower", STATUS_ACTIVE),
                "upper_swept": _count(levels_1m, "upper", STATUS_SWEPT),
                "lower_swept": _count(levels_1m, "lower", STATUS_SWEPT),
                "upper_broken": _count(levels_1m, "upper", STATUS_BROKEN),
                "lower_broken": _count(levels_1m, "lower", STATUS_BROKEN),
            },
        },
    }
    return {
        "summary": summary,
        "levels": {"15m": levels_15m, "1m": levels_1m},
        "fvgs": {"15m": fvgs_15m, "1m": fvgs_1m},
        "data": {"15m": d15, "1m": d1},
    }


def build_ai_payload(scan: dict[str, Any], enrichment: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Trim the scan result to the compact JSON payload sent to the LLM."""
    s = scan["summary"]

    def _trim_levels(rows: list[dict[str, Any]], limit: int = 25) -> list[dict[str, Any]]:
        trimmed = rows[-limit:]
        return [
            {k: r[k] for k in ("timestamp", "kind", "price", "status", "event", "event_time", "fvg_status")}
            for r in trimmed
        ]

    def _trim_fvgs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {k: r[k] for k in ("timestamp", "direction", "top", "bottom", "source_level", "note")}
            for r in rows[-25:]
        ]

    payload: dict[str, Any] = {
        "symbol": s["symbol"],
        "current_price": s["current_price"],
        "last_15m_close": s["last_15m_close"],
        "wick_tolerance_pct": round(s["tol"] * 100, 4),
        "alignment_window_minutes": s["window_minutes"],
        "alignment": {
            "status": s["alignment"]["status"],
            "bias": s["alignment"].get("bias"),
            "reason": s["alignment"]["reason"],
            "event_15m": s["alignment"]["event_15m"],
            "confirmations_1m": s["alignment"]["confirmations_1m"],
            "opposite_signals_1m": s["alignment"].get("opposite_signals_1m", []),
        },
        "counts": s["active_counts"],
        "wickless_levels_15m": _trim_levels(s["levels_15m"]),
        "wickless_levels_1m": _trim_levels(s["levels_1m"], limit=40),
        "fvg_zones_15m": _trim_fvgs(s["fvgs_15m"]),
        "fvg_zones_1m": _trim_fvgs(s["fvgs_1m"]),
        "no_fvg_reaction_15m": [
            {"timestamp": r["timestamp"], "kind": r["kind"], "price": r["price"], "event": r["event"], "note": NO_FVG_FLAG}
            for r in s["no_fvg_reaction"]["15m"][-15:]
        ],
        "no_fvg_reaction_1m": [
            {"timestamp": r["timestamp"], "kind": r["kind"], "price": r["price"], "event": r["event"], "note": NO_FVG_FLAG}
            for r in s["no_fvg_reaction"]["1m"][-15:]
        ],
        "tradingmcp_enrichment": enrichment or {"enabled": False},
    }
    return payload
