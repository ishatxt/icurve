"""Localhost Stock Liquidity, FVG & NVIDIA AI Report Terminal (Streamlit).

Run:  streamlit run app.py   ->  http://localhost:8501
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from ai.nvidia_report import ReportResult, generate_report, report_to_html
from data.provider import (
    SOURCE_DHAN,
    SOURCE_YFINANCE,
    MarketDataError,
    get_market_data,
    yahoo_symbol,
)
from engine.scanner import (
    ALIGNED_BEARISH,
    ALIGNED_BULLISH,
    CONFLICTING,
    NO_FVG_FLAG,
    STATUS_ACTIVE,
    STATUS_BROKEN,
    STATUS_SWEPT,
    WATCHING,
    build_ai_payload,
    run_scan,
)
from services.tradingmcp_bridge import get_enrichment, summarize_for_ai

load_dotenv()

st.set_page_config(
    page_title="Liquidity & FVG AI Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"
RED_LIQ = "#ff4d4d"
GREEN_LIQ = "#2ecc71"
BEAR_FVG = "rgba(239, 83, 80, 0.18)"
BULL_FVG = "rgba(38, 166, 154, 0.18)"

# --------------------------------------------------------------------------- #
# Dark-friendly styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
      .stApp { background-color: #0e1117; color: #e6e6e6; }
      section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
      h1, h2, h3 { color: #ffffff !important; }
      .metric-card {
        background: #161b22; border: 1px solid #2d333b; border-radius: 10px;
        padding: 12px 14px; min-height: 92px;
      }
      .metric-label { color: #8b949e; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; }
      .metric-value { color: #ffffff; font-size: 1.35rem; font-weight: 700; margin-top: 4px; }
      .metric-sub { color: #9ca3af; font-size: 0.78rem; margin-top: 2px; }
      .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.82rem; font-weight: 700; }
      .badge-bear { background: rgba(239,83,80,.18); color: #ff7b72; border: 1px solid rgba(239,83,80,.5); }
      .badge-bull { background: rgba(38,166,154,.18); color: #3fb950; border: 1px solid rgba(38,166,154,.5); }
      .badge-watch { background: rgba(210,153,34,.16); color: #e3b341; border: 1px solid rgba(210,153,34,.45); }
      .badge-conflict { background: rgba(188,140,255,.16); color: #d2a8ff; border: 1px solid rgba(188,140,255,.45); }
      .disclaimer { color: #8b949e; font-size: 0.8rem; border-top: 1px solid #21262d; margin-top: 24px; padding-top: 10px; }
      div[data-testid="stMetric"] { background: #161b22; border: 1px solid #2d333b; border-radius: 10px; padding: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _badge_class(status: str) -> str:
    if status == ALIGNED_BEARISH:
        return "badge-bear"
    if status == ALIGNED_BULLISH:
        return "badge-bull"
    if status == CONFLICTING:
        return "badge-conflict"
    return "badge-watch"


def _fmt_price(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:,.2f}"


def build_chart(
    df: pd.DataFrame,
    levels: list[Any],
    fvgs: list[Any],
    symbol: str,
    timeframe: str,
    max_levels: int = 60,
) -> go.Figure:
    """Candlestick chart with liquidity lines and FVG rectangles."""
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=f"{symbol} {timeframe}",
            increasing_line_color=UP_COLOR,
            increasing_fillcolor=UP_COLOR,
            decreasing_line_color=DOWN_COLOR,
            decreasing_fillcolor=DOWN_COLOR,
        )
    )

    start = df.index[0]
    end = df.index[-1]
    pad = (end - start) * 0.02 if len(df) > 1 else pd.Timedelta(minutes=15)
    x_end = end + pad
    y_min, y_max = float(df["low"].min()), float(df["high"].max())
    span = max(y_max - y_min, 1e-6)

    # Liquidity lines (latest ones, active lines always included).
    active = [lv for lv in levels if lv.status == STATUS_ACTIVE]
    others = [lv for lv in levels if lv.status != STATUS_ACTIVE][-max_levels:]
    shown = (active + others)[-max_levels:]
    shown.sort(key=lambda lv: lv.timestamp)

    for lv in shown:
        color = RED_LIQ if lv.kind == "upper" else GREEN_LIQ
        dash = "solid" if lv.status == STATUS_ACTIVE else ("dot" if lv.status == STATUS_SWEPT else "dash")
        x0 = max(lv.timestamp, start)
        tag = "upper (red wickless top)" if lv.kind == "upper" else "lower (green wickless bottom)"
        label = f"{'UPPER' if lv.kind == 'upper' else 'LOWER'} {lv.price:.2f} · {lv.status}"
        if lv.event:
            label += f" ({lv.event.replace('_', ' ').title()})"
        fig.add_shape(
            type="line",
            x0=x0,
            x1=x_end,
            y0=lv.price,
            y1=lv.price,
            line=dict(color=color, width=1.4, dash=dash),
            opacity=0.95 if lv.status == STATUS_ACTIVE else 0.65,
            layer="above",
        )
        fig.add_annotation(
            x=x_end,
            y=lv.price,
            xref="x",
            yref="y",
            text=label,
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(color=color, size=10),
            bgcolor="rgba(14,17,23,0.65)",
        )

    # FVG zones as shaded rectangles.
    for fvg in fvgs[-40:]:
        fill = BEAR_FVG if fvg.direction == "bearish" else BULL_FVG
        edge = "rgba(239,83,80,0.65)" if fvg.direction == "bearish" else "rgba(38,166,154,0.65)"
        x0 = max(fvg.timestamp - pd.Timedelta(minutes=15 if timeframe == "15m" else 1), start)
        label = f"{'Bearish' if fvg.direction == 'bearish' else 'Bullish'} FVG {fvg.bottom:.2f}–{fvg.top:.2f}"
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x_end,
            y0=fvg.bottom,
            y1=fvg.top,
            fillcolor=fill,
            line=dict(color=edge, width=1),
            layer="below",
        )
        fig.add_annotation(
            x=x0,
            y=fvg.top,
            xref="x",
            yref="y",
            text=label,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(color=edge, size=10),
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#e6e6e6"),
        title=dict(text=f"{symbol} · {timeframe} — Wickless Liquidity & FVG", font=dict(size=16)),
        height=620,
        margin=dict(l=10, r=150, t=50, b=10),
        showlegend=False,
        xaxis=dict(
            rangeslider=dict(visible=False),
            gridcolor="#1f2937",
            range=[start - pad, x_end + pad],
        ),
        yaxis=dict(
            gridcolor="#1f2937",
            range=[y_min - span * 0.05, y_max + span * 0.08],
            tickformat=".2f",
            fixedrange=False,
        ),
        hovermode="x unified",
    )
    return fig


def nearest_fvg_text(summary: dict[str, Any], price: float) -> tuple[str, str]:
    """Pick the nearest detected FVG (both timeframes) to the current price."""
    all_fvgs = list(summary["fvgs_15m"]) + list(summary["fvgs_1m"])
    if not all_fvgs:
        return "None detected", "no 3-candle imbalance after a sweep"
    best = min(
        all_fvgs,
        key=lambda f: 0.0 if f["bottom"] <= price <= f["top"] else min(abs(price - f["top"]), abs(price - f["bottom"])),
    )
    label = f"{best['direction'].title()} {best['bottom']:.2f}–{best['top']:.2f}"
    sub = f"{best['timeframe']} · {best['timestamp']}"
    if best["bottom"] <= price <= best["top"]:
        sub += " · price inside zone"
    return label, sub


def metric_card(label: str, value_html: str, sub: str = "") -> str:
    return (
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value_html}</div>'
        f'<div class="metric-sub">{sub}</div></div>'
    )


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## ⚙️ Scan Controls")
    source = st.radio(
        "Data Source",
        options=[SOURCE_YFINANCE, SOURCE_DHAN],
        index=0,
        help="yfinance is free and needs no key. DhanHQ API needs DHAN_CLIENT_ID + DHAN_ACCESS_TOKEN in .env.",
    )
    ticker = st.text_input(
        "Ticker",
        value="RELIANCE.NS",
        help="Examples: RELIANCE.NS, TCS.NS, HDFCBANK.NS, NIFTY (Yahoo: ^NSEI).",
    ).strip()

    dhan_security_id = ""
    if source == SOURCE_DHAN:
        dhan_security_id = st.text_input(
            "DhanHQ Security ID (optional)",
            value="",
            help="Numeric exchange security ID. Leave blank to use the built-in map (RELIANCE, TCS, HDFCBANK, NIFTY, ...).",
        ).strip()

    tol_pct = st.slider(
        "Wick tolerance",
        min_value=0.0,
        max_value=0.05,
        value=0.01,
        step=0.005,
        format="%.3f%%",
        help="A candle counts as wickless when the wick is <= this % of price. 0.000% = exact ticks only.",
    )
    window_minutes = st.slider(
        "15m ↔ 1m alignment window (minutes)",
        min_value=15,
        max_value=60,
        value=30,
        step=5,
        help="1m price action within ± this many minutes of the 15m event must confirm it.",
    )

    st.markdown("### Enrichment")
    use_tradingmcp = st.toggle("Enable tradingmcp enrichment (read-only)", value=True)
    use_snapshot = st.toggle("Include global market snapshot", value=True, disabled=not use_tradingmcp)
    use_backtest = st.toggle("Include RSI backtest (optional, slower)", value=False, disabled=not use_tradingmcp)

    st.markdown("### AI Report")
    nvidia_key_set = bool((os.getenv("NVIDIA_API_KEY") or "").strip())
    st.caption(
        f"NVIDIA model: `{(os.getenv('NVIDIA_MODEL') or 'meta/llama-3.3-70b-instruct').strip()}`  \n"
        + ("API key: configured ✅" if nvidia_key_set else "API key: not set ⚠️ (add NVIDIA_API_KEY to .env)")
    )
    use_ai = st.toggle("Generate NVIDIA AI report", value=True)

    st.markdown("---")
    run_clicked = st.button("🚀 Run Scan & Generate AI Report", type="primary", use_container_width=True)
    st.caption("Data: yfinance / DhanHQ v2 · Enrichment: atilaahmettaner/tradingmcp · AI: NVIDIA NIM")

st.markdown("# 📈 Stock Liquidity, FVG & AI Report Terminal")
st.caption("15m & 1m wickless liquidity · sweep/breakout · multi-timeframe gate · Fair Value Gaps · NVIDIA NIM report")

if "scan" not in st.session_state:
    st.session_state["scan"] = None
    st.session_state["report"] = None
    st.session_state["enrichment"] = None
    st.session_state["symbol"] = ""
    st.session_state["source"] = ""
    st.session_state["generated_at"] = ""

# --------------------------------------------------------------------------- #
# Run pipeline on button click
# --------------------------------------------------------------------------- #
if run_clicked:
    if not ticker:
        st.error("Enter a ticker first (for example RELIANCE.NS or NIFTY).")
    else:
        st.session_state["scan"] = None
        st.session_state["report"] = None
        st.session_state["enrichment"] = None
        try:
            with st.spinner("Fetching 15m and 1m candles..."):
                frames = get_market_data(source, ticker, security_id=dhan_security_id or None)
            with st.spinner("Running wickless liquidity, alignment gate and FVG engine..."):
                scan = run_scan(
                    frames["15m"],
                    frames["1m"],
                    symbol=ticker.upper(),
                    tol=tol_pct / 100.0,
                    window_minutes=window_minutes,
                )
            enrichment: dict[str, Any] = {"enabled": False}
            if use_tradingmcp:
                with st.spinner("Fetching tradingmcp enrichment (read-only)..."):
                    try:
                        enrich_ticker = yahoo_symbol(ticker) if source == SOURCE_YFINANCE else (
                            ticker if ("." in ticker or ticker.startswith("^")) else yahoo_symbol(ticker)
                        )
                    except MarketDataError:
                        enrich_ticker = ticker
                    enrichment = get_enrichment(
                        ticker,
                        yahoo_ticker=enrich_ticker,
                        enable=True,
                        include_snapshot=use_snapshot,
                        include_backtest=use_backtest,
                        timeout=12.0,
                    )

            report: Optional[ReportResult] = None
            if use_ai:
                with st.spinner("Generating NVIDIA NIM report..."):
                    payload = build_ai_payload(scan, summarize_for_ai(enrichment))
                    report = generate_report(payload)

            st.session_state["scan"] = scan
            st.session_state["enrichment"] = enrichment
            st.session_state["report"] = report
            st.session_state["symbol"] = ticker.upper()
            st.session_state["source"] = source
            st.session_state["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        except MarketDataError as exc:
            st.error(f"Data error: {exc}")
        except Exception as exc:
            st.error(f"Scan failed: {type(exc).__name__}: {exc}")

# --------------------------------------------------------------------------- #
# Render results
# --------------------------------------------------------------------------- #
scan = st.session_state.get("scan")
report: Optional[ReportResult] = st.session_state.get("report")
enrichment = st.session_state.get("enrichment") or {"enabled": False}

if scan is None:
    st.info("Set the ticker and options in the sidebar, then click **Run Scan & Generate AI Report**.")
    st.markdown(
        '<div class="disclaimer">Research and educational software only — not financial or investment advice.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

summary = scan["summary"]
symbol = st.session_state["symbol"] or summary["symbol"]
price = float(summary["current_price"])
alignment = summary["alignment"]
counts15 = summary["active_counts"]["15m"]
counts1 = summary["active_counts"]["1m"]
status = alignment["status"]

st.markdown(
    f"**{symbol}** · source `{st.session_state['source']}` · generated {st.session_state['generated_at']} · "
    f"wick tolerance {summary['tol'] * 100:.3f}% · 1m candles: {len(scan['data']['1m'])} · 15m candles: {len(scan['data']['15m'])}"
)

# Top metrics row
fvg_label, fvg_sub = nearest_fvg_text(summary, price)
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        metric_card(
            "Current Price (1m close)",
            _fmt_price(price),
            f"last 15m close {_fmt_price(summary['last_15m_close'])}",
        ),
        unsafe_allow_html=True,
    )
with c2:
    badge = f'<span class="badge {_badge_class(status)}">{status}</span>'
    bias = alignment.get("bias") or ""
    st.markdown(
        metric_card("15m ↔ 1m Alignment", badge, f"Bias: {bias}") if bias else metric_card("15m ↔ 1m Alignment", badge),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        metric_card(
            "Active Liquidity (15m)",
            f"<span style='color:{RED_LIQ}'>▲ {counts15['upper_active']}</span> &nbsp; "
            f"<span style='color:{GREEN_LIQ}'>▼ {counts15['lower_active']}</span>",
            f"1m active: ▲ {counts1['upper_active']} / ▼ {counts1['lower_active']} · "
            f"15m swept {counts15['upper_swept'] + counts15['lower_swept']} · broken {counts15['upper_broken'] + counts15['lower_broken']}",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(metric_card("Nearest FVG Zone", fvg_label, fvg_sub), unsafe_allow_html=True)

st.markdown("")
with st.expander("Why this alignment?", expanded=False):
    st.write(alignment.get("reason", ""))
    if alignment.get("event_15m"):
        ev = alignment["event_15m"]
        st.write(
            f"Latest 15m event: **{ev['event']}** on the {ev['kind']} line at **{ev['price']:.4f}** "
            f"(line formed {ev['line_time']}, crossed {ev['event_time']})."
        )
    if alignment.get("confirmations_1m"):
        st.markdown("**1m confirmations / opposite signals:**")
        for item in alignment["confirmations_1m"]:
            st.markdown(f"- {item}")
    win = alignment.get("window", {})
    if win.get("start") is not None:
        st.caption(f"Cross-check window: {win['start']} → {win['end']} (±{win['minutes']} min)")

# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
st.markdown("## 📊 Interactive Charts")
tab15, tab1 = st.tabs(["15m Chart", "1m Chart"])
with tab15:
    st.caption("Red lines = red wickless-top (upper liquidity). Green lines = green wickless-bottom (lower liquidity). "
               "Solid = active, dotted = swept, dashed = broken. Shaded boxes = FVG zones.")
    fig15 = build_chart(scan["data"]["15m"], scan["levels"]["15m"], scan["fvgs"]["15m"], symbol, "15m")
    st.plotly_chart(fig15, width="stretch", config={"displaylogo": False})
with tab1:
    st.caption("1m candles inside the 15m alignment window. Same line and FVG legend.")
    fig1 = build_chart(scan["data"]["1m"], scan["levels"]["1m"], scan["fvgs"]["1m"], symbol, "1m")
    st.plotly_chart(fig1, width="stretch", config={"displaylogo": False})

# --------------------------------------------------------------------------- #
# AI Report panel
# --------------------------------------------------------------------------- #
st.markdown("## 🤖 NVIDIA AI Report")
if not use_ai:
    st.info("AI report generation is turned off in the sidebar. Scanner results are shown above.")
elif report is None:
    st.warning("No report was generated for this run.")
elif not report.ok:
    st.error(f"AI report unavailable: {report.error}")
else:
    for warning in report.warnings:
        st.warning(warning)
    st.markdown(report.markdown)
    md_text = report.markdown
    html_text = report_to_html(md_text, title=f"{symbol} — Liquidity & FVG AI Report")
    dl1, dl2, _ = st.columns([1, 1, 2])
    with dl1:
        st.download_button(
            "⬇️ Download Report (.md)",
            data=md_text.encode("utf-8"),
            file_name=f"{symbol.replace('^', '').replace('.', '_')}_report.md",
            mime="text/markdown",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇️ Download Report (.html)",
            data=html_text.encode("utf-8"),
            file_name=f"{symbol.replace('^', '').replace('.', '_')}_report.html",
            mime="text/html",
            width="stretch",
        )
    st.caption(f"Model: `{report.model}` · NVIDIA NIM (OpenAI-compatible endpoint)")

# --------------------------------------------------------------------------- #
# tradingmcp enrichment panel
# --------------------------------------------------------------------------- #
if enrichment and enrichment.get("enabled"):
    with st.expander("🧩 tradingmcp Enrichment (read-only)", expanded=False):
        if not enrichment.get("available"):
            st.warning(enrichment.get("note") or "tradingmcp enrichment is unavailable.")
            if enrichment.get("error"):
                st.caption(enrichment["error"])
        else:
            st.caption(enrichment.get("source", ""))
            q = enrichment.get("quote") or {}
            sent = enrichment.get("sentiment") or {}
            sm = enrichment.get("smart_money") or {}
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                st.markdown("**Quote**")
                st.json(q, expanded=False)
            with ec2:
                st.markdown("**News sentiment**")
                if sent.get("error"):
                    st.caption(sent["error"])
                st.json(sent, expanded=False)
            with ec3:
                st.markdown("**Smart money / accumulation proxy**")
                if sm.get("error"):
                    st.caption(sm["error"])
                st.json(sm, expanded=False)
            if enrichment.get("warnings"):
                st.caption("Warnings: " + "; ".join(enrichment["warnings"]))

# --------------------------------------------------------------------------- #
# Raw data expanders
# --------------------------------------------------------------------------- #
st.markdown("## 🧾 Raw Data")
liq_rows = summary["levels_15m"] + summary["levels_1m"]
fvg_rows = summary["fvgs_15m"] + summary["fvgs_1m"]

with st.expander("Detected Liquidity Table (15m + 1m)", expanded=False):
    if liq_rows:
        liq_df = pd.DataFrame(liq_rows)
        liq_df = liq_df[["timeframe", "kind", "timestamp", "price", "status", "event", "event_time", "event_price", "fvg_status"]]
        st.dataframe(liq_df, width="stretch", hide_index=True)
        st.caption(
            f"Status: {STATUS_ACTIVE} = line not crossed yet · {STATUS_SWEPT} = wick through, close back inside · "
            f"{STATUS_BROKEN} = close through the line. "
            f"Levels flagged \"{NO_FVG_FLAG}\" had no 3-candle imbalance after the sweep/break."
        )
    else:
        st.write("No wickless liquidity lines detected with this tolerance on either timeframe.")

with st.expander("Detected FVG Table (15m + 1m)", expanded=False):
    if fvg_rows:
        fvg_df = pd.DataFrame(fvg_rows)
        fvg_df = fvg_df[["timeframe", "direction", "timestamp", "bottom", "top", "source_level", "note"]]
        st.dataframe(fvg_df, width="stretch", hide_index=True)
    else:
        st.write("None detected — no 3-candle Fair Value Gap formed after a liquidity reaction.")

    no_fvg_15 = summary["no_fvg_reaction"]["15m"]
    no_fvg_1 = summary["no_fvg_reaction"]["1m"]
    if no_fvg_15 or no_fvg_1:
        st.markdown(f"**Flagged: {NO_FVG_FLAG}**")
        st.dataframe(
            pd.DataFrame(no_fvg_15 + no_fvg_1)[["timeframe", "kind", "timestamp", "price", "status", "event"]],
            width="stretch",
            hide_index=True,
        )

with st.expander("Scanner JSON payload (sent to AI)", expanded=False):
    payload_preview = build_ai_payload(scan, summarize_for_ai(enrichment))
    st.code(json.dumps(payload_preview, default=str, indent=2), language="json")

st.markdown(
    '<div class="disclaimer">⚠️ <b>Disclaimer:</b> This tool is technical research and educational software only. '
    'It is not financial, investment, or trading advice. Markets carry risk — do your own research and manage your risk.'
    '</div>',
    unsafe_allow_html=True,
)
