"""Unit tests for the wickless liquidity & FVG engine (synthetic OHLC fixtures)."""
from __future__ import annotations

import pandas as pd
import pytest

from engine.scanner import (
    ALIGNED_BEARISH,
    ALIGNED_BULLISH,
    CONFLICTING,
    LOWER_BREAKDOWN,
    LOWER_SWEEP,
    NO_FVG_FLAG,
    STATUS_ACTIVE,
    STATUS_BROKEN,
    STATUS_SWEPT,
    UPPER_BREAKOUT,
    UPPER_SWEEP,
    WATCHING,
    build_ai_payload,
    cross_check_alignment,
    detect_all_fvgs,
    detect_crosses,
    detect_liquidity,
    detect_reaction_fvgs,
    detect_wickless_levels,
    detect_wickless_masks,
    normalize_ohlc,
    run_scan,
)


def make_df(rows: list[tuple[float, float, float, float]], start: str = "2024-01-01 09:15", freq: str = "15min") -> pd.DataFrame:
    """Build an OHLCV DataFrame from (open, high, low, close) tuples."""
    idx = pd.date_range(start, periods=len(rows), freq=freq)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1000.0)


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
def test_normalize_handles_yfinance_multiindex_and_uppercase():
    idx = pd.date_range("2024-01-01 09:15", periods=2, freq="15min", tz="Asia/Kolkata")
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["RELIANCE.NS"]])
    raw = pd.DataFrame([[100, 101, 99, 100.5, 10], [100.5, 102, 100, 101, 20]], index=idx, columns=cols)
    out = normalize_ohlc(raw)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None
    assert out["close"].tolist() == [100.5, 101.0]


# --------------------------------------------------------------------------- #
# A. Wickless candles
# --------------------------------------------------------------------------- #
def test_red_no_top_wick_detected_as_upper_liquidity():
    # Red candle, open == high (no top wick)
    df = make_df([
        (100.0, 100.0, 98.0, 98.5),
        (98.5, 99.5, 98.0, 99.0),
    ])
    levels = detect_wickless_levels(df, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"]
    lower = [lv for lv in levels if lv.kind == "lower"]
    assert len(upper) == 1
    assert upper[0].price == pytest.approx(100.0)
    assert upper[0].timestamp == df.index[0]
    assert upper[0].status == STATUS_ACTIVE
    assert lower == []


def test_red_candle_with_top_wick_is_not_a_level():
    df = make_df([
        (100.0, 101.0, 98.0, 99.0),  # top wick 1%
        (99.0, 99.5, 98.0, 99.2),
    ])
    levels = detect_wickless_levels(df)
    assert levels == []


def test_green_no_bottom_wick_detected_as_lower_liquidity():
    # Green candle, open == low (no bottom wick)
    df = make_df([
        (100.0, 103.0, 100.0, 102.0),
        (102.0, 103.0, 101.0, 102.5),
    ])
    levels = detect_wickless_levels(df, timeframe="1m")
    lower = [lv for lv in levels if lv.kind == "lower"]
    upper = [lv for lv in levels if lv.kind == "upper"]
    assert len(lower) == 1
    assert lower[0].price == pytest.approx(100.0)
    assert lower[0].timeframe == "1m"
    assert upper == []


def test_green_candle_with_bottom_wick_is_not_a_level():
    df = make_df([
        (100.0, 103.0, 99.0, 102.0),  # bottom wick 1%
        (102.0, 103.0, 101.0, 102.5),
    ])
    assert detect_wickless_levels(df) == []


def test_doji_and_wrong_direction_candles_are_ignored():
    df = make_df([
        (100.0, 100.0, 100.0, 100.0),  # doji
        (100.0, 100.0, 98.0, 99.0),    # red, no bottom wick -> not a signal
        (100.0, 102.0, 100.0, 101.0),  # green, no top wick -> not a signal
    ])
    # Red candle: high == open, so it IS a red no-top-wick -> upper at 100.
    # Green candle: low == open, so it IS a green no-bottom-wick -> lower at 100.
    levels = detect_wickless_levels(df)
    upper = [lv for lv in levels if lv.kind == "upper"]
    lower = [lv for lv in levels if lv.kind == "lower"]
    assert len(upper) == 1 and upper[0].timestamp == df.index[1]
    assert len(lower) == 1 and lower[0].timestamp == df.index[2]


def test_tolerance_zero_requires_exact_ticks():
    # Top wick is 0.005% of price: detected at tol=0.0001 (0.01%), not at tol=0.0
    df = make_df([
        (100.0, 100.005, 98.0, 98.5),
        (98.5, 99.0, 98.0, 98.8),
    ])
    assert len([lv for lv in detect_wickless_levels(df, tol=0.0001) if lv.kind == "upper"]) == 1
    assert len([lv for lv in detect_wickless_levels(df, tol=0.0) if lv.kind == "upper"]) == 0


def test_tolerance_default_is_001_percent_boundary():
    # (high - open) / high = 0.0001 exactly -> detected with default tol
    high = 100.0 / (1.0 - 0.0001)
    df = make_df([
        (100.0, high, 98.0, 98.5),
        (98.5, 99.0, 98.0, 98.8),
    ])
    masks = detect_wickless_masks(df, tol=0.0001)
    assert bool(masks["red_no_top_wick"].iloc[0]) is True
    masks_zero = detect_wickless_masks(df, tol=0.0)
    assert bool(masks_zero["red_no_top_wick"].iloc[0]) is False


def test_green_bottom_wick_tolerance():
    # (open - low) / low = 0.00005 -> detected at 0.0001, not at 0.0
    low = 100.0 / (1.0 + 0.00005)
    df = make_df([
        (100.0, 103.0, low, 102.0),
        (102.0, 103.0, 101.0, 102.5),
    ])
    assert len([lv for lv in detect_wickless_levels(df, tol=0.0001) if lv.kind == "lower"]) == 1
    assert len([lv for lv in detect_wickless_levels(df, tol=0.0) if lv.kind == "lower"]) == 0


# --------------------------------------------------------------------------- #
# B. Sweep vs breakout / breakdown
# --------------------------------------------------------------------------- #
def test_upper_liquidity_sweep_rejection():
    df = make_df([
        (100.0, 100.0, 98.0, 98.5),    # red wickless top -> upper level 100
        (98.5, 100.5, 98.0, 99.8),     # high > 100, close <= 100 -> sweep
    ])
    levels = detect_liquidity(df, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_SWEPT
    assert upper.event == UPPER_SWEEP
    assert upper.event_time == df.index[1]
    assert upper.event_price == pytest.approx(99.8)


def test_upper_liquidity_breakout():
    df = make_df([
        (100.0, 100.0, 98.0, 98.5),
        (99.0, 100.6, 98.8, 100.4),    # close > 100 -> breakout
    ])
    levels = detect_liquidity(df, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_BROKEN
    assert upper.event == UPPER_BREAKOUT


def test_upper_level_stays_active_when_untouched():
    df = make_df([
        (100.0, 100.0, 98.0, 98.5),
        (98.5, 99.9, 98.0, 99.2),
        (99.2, 99.8, 98.5, 99.0),
    ])
    levels = detect_liquidity(df, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_ACTIVE
    assert upper.event is None


def test_lower_liquidity_sweep_bounce():
    df = make_df([
        (100.0, 103.0, 100.0, 102.0),  # green wickless bottom -> lower level 100
        (102.0, 102.5, 99.5, 100.4),   # low < 100, close >= 100 -> sweep/bounce
    ])
    levels = detect_liquidity(df, timeframe="1m")
    lower = [lv for lv in levels if lv.kind == "lower"][0]
    assert lower.status == STATUS_SWEPT
    assert lower.event == LOWER_SWEEP
    assert lower.event_index == 1


def test_lower_liquidity_breakdown():
    df = make_df([
        (100.0, 103.0, 100.0, 102.0),
        (101.0, 101.5, 99.2, 99.6),    # close < 100 -> breakdown
    ])
    levels = detect_liquidity(df, timeframe="1m")
    lower = [lv for lv in levels if lv.kind == "lower"][0]
    assert lower.status == STATUS_BROKEN
    assert lower.event == LOWER_BREAKDOWN


def test_level_is_not_tested_against_its_own_candle():
    df = make_df([(100.0, 100.0, 98.0, 98.5)])
    levels = detect_liquidity(df, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_ACTIVE
    assert upper.events == []


def test_detect_crosses_records_latest_event():
    df = make_df([
        (100.0, 100.0, 98.0, 98.5),
        (98.5, 100.5, 98.0, 99.8),     # sweep
        (99.8, 101.0, 99.5, 100.8),    # breakout later
    ])
    levels = detect_wickless_levels(df, timeframe="15m")
    levels = detect_crosses(df, levels)
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert [e["event"] for e in upper.events] == [UPPER_SWEEP, UPPER_BREAKOUT]
    assert upper.status == STATUS_BROKEN
    assert upper.event == UPPER_BREAKOUT
    assert upper.event_time == df.index[2]


# --------------------------------------------------------------------------- #
# D. FVG detection
# --------------------------------------------------------------------------- #
def test_bearish_fvg_after_upper_sweep():
    df = make_df([
        (110.0, 110.0, 108.0, 108.5),   # 0: red wickless top, upper = 110
        (108.5, 110.5, 107.8, 109.5),   # 1: sweep (high > 110, close <= 110)
        (107.0, 107.0, 104.0, 104.5),   # 2: c1.low=108 > c3.high=107 -> bearish FVG [107, 108]
    ])
    levels = detect_liquidity(df, timeframe="15m")
    fvgs, levels = detect_reaction_fvgs(df, levels, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_SWEPT
    bear = [f for f in fvgs if f.direction == "bearish"]
    assert len(bear) == 1
    assert bear[0].bottom == pytest.approx(107.0)
    assert bear[0].top == pytest.approx(108.0)
    assert bear[0].source_level == pytest.approx(110.0)
    assert upper.fvg_status == "FVG DETECTED"


def test_bullish_fvg_after_lower_sweep():
    df = make_df([
        (100.0, 102.0, 100.0, 101.5),   # 0: green wickless bottom, lower = 100
        (101.5, 102.5, 99.5, 100.5),    # 1: sweep/bounce (low < 100, close >= 100)
        (103.0, 106.0, 103.0, 105.5),   # 2: c1.high=102 < c3.low=103 -> bullish FVG [102, 103]
    ])
    levels = detect_liquidity(df, timeframe="15m")
    fvgs, levels = detect_reaction_fvgs(df, levels, timeframe="15m")
    lower = [lv for lv in levels if lv.kind == "lower"][0]
    assert lower.status == STATUS_SWEPT
    bull = [f for f in fvgs if f.direction == "bullish"]
    assert len(bull) == 1
    assert bull[0].bottom == pytest.approx(102.0)
    assert bull[0].top == pytest.approx(103.0)
    assert bull[0].source_level == pytest.approx(100.0)
    assert lower.fvg_status == "FVG DETECTED"


def test_fvg_scan_ignores_wrong_direction_imbalance():
    # After an upper sweep, a rally that breaks out and forms only a bullish
    # imbalance is not counted as a bearish reaction FVG; the level is flagged.
    df = make_df([
        (100.0, 100.0, 98.0, 98.5),     # upper level 100
        (98.5, 100.4, 98.0, 99.8),      # sweep (high > 100, close <= 100)
        (101.0, 104.0, 101.0, 103.5),   # close > 100 -> breakout; c1.high=100 < c3.low=101 -> bullish FVG only
    ])
    levels = detect_liquidity(df, timeframe="15m")
    fvgs, levels = detect_reaction_fvgs(df, levels, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_BROKEN
    assert upper.event == UPPER_BREAKOUT
    assert fvgs == []
    assert upper.fvg_status == NO_FVG_FLAG


def test_breakout_without_reaction_flags_no_fvg():
    df = make_df([
        (110.0, 110.0, 108.0, 108.5),   # upper level 110
        (109.0, 111.5, 108.9, 111.2),   # breakout close > 110
        (111.2, 113.0, 111.0, 112.5),
    ])
    levels = detect_liquidity(df, timeframe="15m")
    fvgs, levels = detect_reaction_fvgs(df, levels, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.status == STATUS_BROKEN
    assert fvgs == []
    assert upper.fvg_status == NO_FVG_FLAG


def test_sweep_without_three_candle_imbalance_flags_no_fvg():
    df = make_df([
        (110.0, 110.0, 109.0, 109.5),   # upper level 110
        (109.5, 110.4, 108.8, 109.8),   # sweep
        (109.7, 110.0, 109.2, 109.4),   # no gap: c1.low=109 < c3.high=110
    ])
    levels = detect_liquidity(df, timeframe="15m")
    fvgs, levels = detect_reaction_fvgs(df, levels, timeframe="15m")
    upper = [lv for lv in levels if lv.kind == "upper"][0]
    assert upper.fvg_status == NO_FVG_FLAG
    assert fvgs == []


def test_detect_all_fvgs_both_directions():
    df = make_df([
        (100.0, 101.0, 99.0, 100.0),    # 0
        (100.0, 106.0, 100.0, 105.0),   # 1
        (105.0, 107.0, 104.0, 106.0),   # 2: c1.high=101 < c3.low=104 -> bullish [101, 104]
        (106.0, 106.0, 102.0, 102.5),   # 3
        (102.5, 103.0, 97.0, 97.5),     # 4: c1=idx2 high? check bearish below
        (97.5, 98.0, 95.0, 95.5),       # 5
    ])
    fvgs = detect_all_fvgs(df, timeframe="1m")
    bull = [f for f in fvgs if f.direction == "bullish" and f.timestamp == df.index[2]]
    assert len(bull) == 1
    assert bull[0].bottom == pytest.approx(104.0 - 3.0)  # == 101
    assert bull[0].top == pytest.approx(104.0)

    # Separate bearish fixture: c1.low > c3.high
    df_bear = make_df([
        (110.0, 111.0, 109.0, 110.5),
        (110.5, 110.8, 103.0, 103.5),
        (103.5, 104.0, 101.0, 101.5),   # c1.low=109 > c3.high=104 -> bearish [104, 109]
    ])
    fvgs_bear = detect_all_fvgs(df_bear, timeframe="15m", direction="bearish")
    assert len(fvgs_bear) == 1
    assert fvgs_bear[0].bottom == pytest.approx(104.0)
    assert fvgs_bear[0].top == pytest.approx(109.0)


# --------------------------------------------------------------------------- #
# C. 15m <-> 1m alignment gate
# --------------------------------------------------------------------------- #
def fifteen_min_bearish_sweep() -> pd.DataFrame:
    return make_df([
        (100.0, 100.0, 98.5, 99.0),    # 09:15 red wickless top -> 100
        (99.0, 99.5, 98.0, 99.2),      # 09:30
        (99.2, 100.5, 98.5, 99.8),     # 09:45 sweep of 100 (high > 100, close <= 100)
    ], start="2024-01-01 09:15", freq="15min")


def minute_frame(overrides: dict[str, tuple[float, float, float, float]], start: str = "2024-01-01 09:00", end: str = "2024-01-01 10:30") -> pd.DataFrame:
    """Flat 1m candles (open=high=low=close=98.8) with specific bars replaced."""
    idx = pd.date_range(start, end, freq="1min")
    rows = [(98.8, 98.8, 98.8, 98.8) for _ in idx]
    df = make_df(rows, start=start, freq="1min")
    for ts, ohlc in overrides.items():
        df.loc[pd.Timestamp(ts)] = [*ohlc, 1000.0]
    return df


def test_alignment_bearish_confirmed_by_1m_wickless_top():
    df15 = fifteen_min_bearish_sweep()
    df1 = minute_frame({
        "2024-01-01 09:50": (100.0, 100.0, 99.6, 99.7),  # 1m red wickless top
    })
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=30)
    assert result["status"] == ALIGNED_BEARISH
    assert result["event_15m"]["event"] == UPPER_SWEEP
    assert result["event_15m"]["price"] == pytest.approx(100.0)
    assert any("wickless top" in c for c in result["confirmations_1m"])


def test_alignment_bearish_confirmed_by_1m_direct_sweep():
    df15 = fifteen_min_bearish_sweep()
    df1 = minute_frame({
        # 1m candle wicks above the 15m level and closes back below it; red with top wick.
        "2024-01-01 09:50": (99.6, 100.3, 99.5, 99.7),
    })
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=30)
    assert result["status"] == ALIGNED_BEARISH
    assert any("sweep/rejection" in c for c in result["confirmations_1m"])


def test_alignment_bullish_confirmed_by_1m_wickless_bottom():
    df15 = make_df([
        (100.0, 102.0, 100.0, 101.5),  # 09:15 green wickless bottom -> 100
        (101.5, 102.0, 100.6, 101.2),  # 09:30
        (101.2, 101.6, 99.6, 100.4),   # 09:45 sweep/bounce of 100
    ])
    df1 = minute_frame({
        "2024-01-01 09:50": (99.9, 100.3, 99.9, 100.2),  # 1m green wickless bottom
    })
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=30)
    assert result["status"] == ALIGNED_BULLISH
    assert result["event_15m"]["event"] == LOWER_SWEEP
    assert any("wickless bottom" in c for c in result["confirmations_1m"])


def test_alignment_watching_when_1m_has_no_confirmation():
    df15 = fifteen_min_bearish_sweep()
    df1 = minute_frame({})  # all flat doji candles: no signals
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=30)
    assert result["status"] == WATCHING
    assert result["confirmations_1m"] == []


def test_alignment_watching_when_15m_level_not_crossed():
    df15 = make_df([
        (100.0, 100.0, 98.5, 99.0),
        (99.0, 99.5, 98.0, 99.2),
        (99.2, 99.8, 98.5, 99.4),       # never crosses 100
    ])
    df1 = minute_frame({})
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=30)
    assert result["status"] == WATCHING
    assert "No 15m liquidity cross/sweep" in result["reason"]
    assert result["event_15m"] is None


def test_alignment_conflicting_when_1m_only_shows_opposite_signal():
    df15 = fifteen_min_bearish_sweep()
    df1 = minute_frame({
        # 1m bullish wickless bottom below the 15m level: opposite of a bearish 15m sweep.
        "2024-01-01 09:50": (98.8, 99.2, 98.8, 99.1),
    })
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=30)
    assert result["status"] == CONFLICTING
    assert any("wickless bottom" in c for c in result["confirmations_1m"])


def test_alignment_respects_time_window():
    df15 = fifteen_min_bearish_sweep()  # sweep at 09:45
    df1 = minute_frame({
        # 1m red wickless top far outside +/- 15 minutes of 09:45
        "2024-01-01 10:25": (100.0, 100.0, 99.6, 99.7),
    })
    levels_15 = detect_liquidity(df15, timeframe="15m")
    result = cross_check_alignment(levels_15, df1, window_minutes=15)
    assert result["status"] == WATCHING
    result_wide = cross_check_alignment(levels_15, df1, window_minutes=45)
    assert result_wide["status"] == ALIGNED_BEARISH


def test_alignment_uses_1m_swept_levels_in_window():
    df15 = fifteen_min_bearish_sweep()
    df1 = minute_frame({
        # 09:20: 1m red wickless top at 99.5; 09:40: 1m sweep of 99.5 (high 99.8, close 99.4)
        "2024-01-01 09:20": (99.5, 99.5, 99.1, 99.2),
        "2024-01-01 09:40": (99.4, 99.8, 99.3, 99.4),
    })
    levels_15 = detect_liquidity(df15, timeframe="15m")
    levels_1m = detect_liquidity(df1, timeframe="1m")
    assert any(lv.kind == "upper" and lv.status == STATUS_SWEPT for lv in levels_1m)
    result = cross_check_alignment(levels_15, df1, levels_1m=levels_1m, window_minutes=30)
    # The 1m red wickless top and swept 1m upper line inside the window confirm the bearish 15m event.
    assert result["status"] == ALIGNED_BEARISH
    assert any("swept" in c for c in result["confirmations_1m"])


# --------------------------------------------------------------------------- #
# Full scan + AI payload
# --------------------------------------------------------------------------- #
def test_run_scan_end_to_end_and_payload():
    df15 = fifteen_min_bearish_sweep()
    df1 = minute_frame({
        "2024-01-01 09:50": (100.0, 100.0, 99.6, 99.7),
    })
    scan = run_scan(df15, df1, symbol="TEST.NS", tol=0.0001, window_minutes=30)
    s = scan["summary"]
    assert s["symbol"] == "TEST.NS"
    assert s["alignment"]["status"] == ALIGNED_BEARISH
    assert s["current_price"] == pytest.approx(98.8)
    assert len(s["levels_15m"]) >= 1
    assert len(s["levels_1m"]) >= 1
    assert "fvgs_15m" in s and "fvgs_1m" in s

    payload = build_ai_payload(scan, {"enabled": False})
    for key in (
        "symbol", "current_price", "wickless_levels_15m", "wickless_levels_1m",
        "alignment", "fvg_zones_15m", "fvg_zones_1m", "tradingmcp_enrichment",
    ):
        assert key in payload
    assert payload["alignment"]["status"] == ALIGNED_BEARISH


def test_run_scan_handles_empty_signals_without_error():
    rows = [(100.0, 101.0, 99.0, 100.5)] * 40
    idx15 = pd.date_range("2024-01-01 09:15", periods=40, freq="15min")
    idx1 = pd.date_range("2024-01-01 09:15", periods=40, freq="1min")
    df15 = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx15).assign(volume=1.0)
    df1 = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx1).assign(volume=1.0)
    scan = run_scan(df15, df1, symbol="FLAT.NS")
    assert scan["summary"]["alignment"]["status"] == WATCHING
    assert scan["summary"]["levels_15m"] == []
    assert scan["summary"]["fvgs_15m"] == []
