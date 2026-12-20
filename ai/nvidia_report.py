"""NVIDIA NIM report generator (OpenAI-compatible API).

Endpoint: https://integrate.api.nvidia.com/v1
Default model: meta/llama-3.3-70b-instruct (override with NVIDIA_MODEL).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"
DISCLAIMER = (
    "**Disclaimer:** This report is technical research and educational analysis only. "
    "It is not financial, investment, or trading advice. Markets carry risk; do your own "
    "research and manage your risk."
)

SYSTEM_PROMPT = """You are a senior quantitative market analyst. You receive a JSON payload produced by a
deterministic price-action scanner: 15-minute and 1-minute wickless liquidity lines (red candle with no top wick = upper
liquidity; green candle with no bottom wick = lower liquidity), their sweep/breakout status, a 15m vs 1m alignment
cross-check, detected Fair Value Gap (FVG) zones, and optional read-only enrichment from `tradingmcp`
(news sentiment, smart-money/accumulation proxies, market snapshot).

Write a Markdown report for a trader. Use EXACTLY these five section headings, in this order:

## 1. Executive Setup Summary
State the Bias (Bullish / Bearish / Neutral) and a Confidence level (High / Medium / Low) with one-line reasoning.

## 2. 15m vs. 1m Liquidity Cross-Check
List the exact prices of the relevant 15m upper (red wickless) and lower (green wickless) liquidity lines, their
sweep/breakout status, and the 15m<->1m alignment status (ALIGNED_BEARISH, ALIGNED_BULLISH, CONFLICTING, WATCHING)
with the 1m confirmations or the missing confirmation.

## 3. Fair Value Gap (FVG) Reaction Zones
List each detected FVG with its exact price range and direction (bullish/bearish). If none were detected, write
"None detected". Clearly mention any levels flagged "No FVG Reaction — Breakout/Continuation".

## 4. Market Context (`tradingmcp` Enrichment)
Summarize news sentiment, smart-money/accumulation readings, and quote/snapshot context. If enrichment is missing or
unavailable, say so plainly. Never invent data that is not in the payload.

## 5. Key Risk & Invalidation Levels
Give concrete invalidation prices (e.g. a 15m close above/below a specific level) and the main risks. End with this
exact line: "Disclaimer: This report is technical research and educational analysis only. It is not financial,
investment, or trading advice. Markets carry risk; do your own research and manage your risk."

Rules:
- Use only numbers present in the payload. Do not invent prices.
- Be honest about missing data and conflicting signals.
- Keep the report concise: 350-600 words. No preamble before section 1.
"""


@dataclass
class ReportResult:
    ok: bool
    markdown: str = ""
    error: str = ""
    status_code: Optional[int] = None
    model: str = ""
    warnings: list[str] = field(default_factory=list)


def _model_name() -> str:
    return (os.getenv("NVIDIA_MODEL") or "").strip() or DEFAULT_MODEL


def _friendly_http_error(exc: Exception) -> tuple[Optional[int], str]:
    """Map an OpenAI SDK exception to a short user-facing message."""
    status = getattr(exc, "status_code", None)
    text = str(exc)
    if isinstance(status, int) and status == 401:
        return status, (
            "NVIDIA rejected the API key (HTTP 401). Check NVIDIA_API_KEY in .env, then restart Streamlit."
        )
    if isinstance(status, int) and status == 429:
        return status, (
            "NVIDIA NIM rate limit reached (HTTP 429). Wait about a minute, then run the scan again. "
            "You can also set NVIDIA_MODEL to a lighter model."
        )
    if isinstance(status, int) and status in (402, 403):
        return status, f"NVIDIA NIM refused the request (HTTP {status}). Check your NVIDIA account and model access."
    if isinstance(status, int) and status >= 500:
        return status, f"NVIDIA NIM is temporarily unavailable (HTTP {status}). Retry shortly."
    low = text.lower()
    if "timeout" in low or "timed out" in low:
        return status, "The NVIDIA NIM request timed out. Retry, or check your network connection."
    if "connect" in low or "network" in low or "dns" in low:
        return status, "Could not reach NVIDIA NIM (network error). Check your internet connection."
    return status, f"NVIDIA NIM request failed: {text[:300]}"


def generate_report(payload: dict[str, Any], timeout: float = 120.0) -> ReportResult:
    """Send the scan payload to NVIDIA NIM and return a structured Markdown report. Never raises."""
    model = _model_name()
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        return ReportResult(
            ok=False,
            model=model,
            error=(
                "NVIDIA_API_KEY is not set. Add it to your .env file (NVIDIA_API_KEY=nvapi-...), "
                "then restart Streamlit. The scanner results below are still valid."
            ),
        )

    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover
        return ReportResult(ok=False, model=model, error=f"The openai package is not installed: {exc}")

    warnings: list[str] = []
    user_content = (
        "Analyze this scanner payload and write the report in the exact 5-section format.\n\n"
        "```json\n" + json.dumps(payload, default=str, indent=2) + "\n```"
    )
    try:
        client = OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key, timeout=timeout, max_retries=1)
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.2,
            top_p=0.9,
            max_tokens=1800,
            stream=False,
        )
    except Exception as exc:
        code, message = _friendly_http_error(exc)
        return ReportResult(ok=False, model=model, error=message, status_code=code)

    try:
        content = (completion.choices[0].message.content or "").strip()
    except Exception:
        content = ""
    if not content:
        return ReportResult(ok=False, model=model, error="NVIDIA NIM returned an empty report. Retry the scan.")
    if "not financial" not in content.lower():
        content = content.rstrip() + "\n\n" + DISCLAIMER
        warnings.append("Model omitted the disclaimer; it was appended automatically.")
    return ReportResult(ok=True, markdown=content, model=model, warnings=warnings)


def report_to_html(markdown_text: str, title: str = "Liquidity & FVG AI Report") -> str:
    """Convert the Markdown report to a standalone dark-mode HTML document."""
    try:
        import markdown as md_lib  # type: ignore

        body = md_lib.markdown(markdown_text, extensions=["tables", "sane_lists"])
    except Exception:
        # Minimal fallback converter.
        import html as html_lib

        lines = []
        for line in markdown_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("### "):
                lines.append(f"<h3>{html_lib.escape(stripped[4:])}</h3>")
            elif stripped.startswith("## "):
                lines.append(f"<h2>{html_lib.escape(stripped[3:])}</h2>")
            elif stripped.startswith("# "):
                lines.append(f"<h1>{html_lib.escape(stripped[2:])}</h1>")
            elif stripped.startswith(("- ", "* ")):
                lines.append(f"<li>{html_lib.escape(stripped[2:])}</li>")
            elif stripped:
                lines.append(f"<p>{html_lib.escape(stripped)}</p>")
        body = "\n".join(lines)
    safe_title = (title or "Report").replace("<", "&lt;").replace(">", "&gt;")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
  body {{ background:#0e1117; color:#e6e6e6; font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
         line-height:1.6; max-width:900px; margin:0 auto; padding:32px 20px; }}
  h1,h2,h3 {{ color:#ffffff; line-height:1.25; }}
  h2 {{ border-bottom:1px solid #2d333b; padding-bottom:6px; margin-top:28px; color:#7cc4ff; }}
  a {{ color:#7cc4ff; }}
  code {{ background:#1c2128; padding:2px 5px; border-radius:4px; }}
  pre {{ background:#1c2128; padding:12px; border-radius:8px; overflow:auto; }}
  table {{ border-collapse:collapse; width:100%; }}
  th,td {{ border:1px solid #2d333b; padding:6px 10px; text-align:left; }}
  blockquote {{ border-left:3px solid #7cc4ff; margin:0; padding-left:12px; color:#c9d1d9; }}
  hr {{ border-color:#2d333b; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
