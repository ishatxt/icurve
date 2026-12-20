# Stock Liquidity, FVG & NVIDIA AI Report Terminal

A localhost web app for technical stock research. It reads 15-minute and 1-minute candles.
It finds **wickless liquidity lines**, follows their **sweeps and breakouts**, checks if the
15m and 1m timeframes agree, finds **Fair Value Gaps (FVG)**, adds read-only context from
[`atilaahmettaner/tradingmcp`](https://github.com/atilaahmettaner/tradingmcp), and asks an
**NVIDIA NIM** model for a structured Markdown report.

> **Disclaimer:** This is technical research and educational software only. It is not
> financial, investment, or trading advice. Markets carry risk. Do your own research.

---

## Table of contents

1. [Quick start](#1-quick-start)
2. [How it works: the full pipeline](#2-how-it-works-the-full-pipeline)
3. [The scanner engine in detail](#3-the-scanner-engine-in-detail)
4. [Data providers](#4-data-providers)
5. [tradingmcp enrichment](#5-tradingmcp-enrichment)
6. [NVIDIA NIM report](#6-nvidia-nim-report)
7. [How to use the dashboard](#7-how-to-use-the-dashboard)
8. [Reading the charts and tables](#8-reading-the-charts-and-tables)
9. [The Dhan TradingCharts indicator](#9-the-dhan-tradingcharts-indicator)
10. [Configuration reference](#10-configuration-reference)
11. [Project structure](#11-project-structure)
12. [Tests and checks](#12-tests-and-checks)
13. [Troubleshooting](#13-troubleshooting)
14. [Limits and known behaviour](#14-limits-and-known-behaviour)
15. [Glossary](#15-glossary)
16. [Security](#16-security)

---

## 1. Quick start

**Needs:** Python 3.11 or newer (tested on Python 3.14). Internet access for Yahoo Finance and
NVIDIA NIM. DhanHQ credentials are optional.

```bash
# 1. Go to the project folder
cd /home/i/Desktop/github/icurve

# 2. Create a virtual environment (skip if .venv already exists)
python3 -m venv .venv

# 3. Activate it
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Create your local secret file
cp .env.example .env
```

Open `.env` and fill in what you need:

```ini
NVIDIA_API_KEY=nvapi-...                        # required for the AI report
NVIDIA_MODEL=meta/llama-3.3-70b-instruct        # optional, this is the default
DHAN_CLIENT_ID=...                              # optional, only for DhanHQ mode
DHAN_ACCESS_TOKEN=...                           # optional, only for DhanHQ mode
DHAN_SECURITY_ID=...                            # optional, fallback security ID
```

Then start the app:

```bash
streamlit run app.py
```

Open **http://localhost:8501**. To use another port: `streamlit run app.py --server.port 8502`.

**One-line update of the key without an editor:**

```bash
sed -i 's|^NVIDIA_API_KEY=.*|NVIDIA_API_KEY=nvapi-YOUR_KEY_HERE|' .env
```

> This workspace's `.venv` was created with `python3 -m venv --without-pip .venv` and then
> bootstrapped with `get-pip.py`, because the system Python has no `ensurepip`. On a normal
> machine, plain `python3 -m venv .venv` works.

---

## 2. How it works: the full pipeline

Each time you click **Run Scan & Generate AI Report**, the app does six steps in order:

```
Sidebar settings
      |
      v
[1] Data provider  (data/provider.py)
      |  yfinance: 15m (5 days) + 1m (1 day)
      |  or DhanHQ v2: 15m (5 days back) + 1m (2 days back)
      v
[2] Clean candles  (engine/scanner.py -> normalize_ohlc)
      |  lowercase columns, tz-naive sorted DatetimeIndex, drop bad rows
      v
[3] Scanner engine  (engine/scanner.py -> run_scan)
      |  a. wickless liquidity lines on 15m and 1m
      |  b. sweep / breakout status for each line
      |  c. 3-candle reaction FVG (If/Else) for each swept line
      |  d. 15m <-> 1m alignment gate
      v
[4] tradingmcp enrichment  (services/tradingmcp_bridge.py)   [optional, read-only]
      |  quote, news sentiment, smart-money proxies, market snapshot, optional RSI backtest
      v
[5] AI payload  (engine/scanner.py -> build_ai_payload)
      |  small JSON with symbol, price, levels, statuses, alignment, FVGs, enrichment
      v
[6] NVIDIA NIM report  (ai/nvidia_report.py)
      |  sends the JSON, gets a 5-section Markdown report
      v
Dashboard shows: metrics, charts, report, downloads, raw tables
```

If step 1 fails, you see a clear red error and nothing else runs.
If step 4 fails or is slow, the scan still finishes. The report then notes that enrichment
is missing.
If step 6 fails (no key, HTTP 429, timeout), you see the reason. The scan results stay on screen.

The `15m` and `1m` charts, tables, and alignment all come from the same `run_scan` result.
The app stores the result in Streamlit session state, so changing a sidebar control does not
erase it. Click **Run** again to refresh.

---

## 3. The scanner engine in detail

File: `engine/scanner.py`. It uses only pandas and Python's standard library. It makes no
network calls. The tests use synthetic data.

### 3.1 Candle cleaning (`normalize_ohlc`)

- Accepts yfinance MultiIndex columns (for example `("Close", "RELIANCE.NS")`) and normal
  columns.
- Lowercases column names and keeps `open`, `high`, `low`, `close`, `volume`.
- Makes the index a sorted, timezone-naive `DatetimeIndex`.
- Removes duplicate timestamps (keeps the last one) and rows with empty or non-numeric OHLC.
- Adds `volume = 0` if the column is missing.
- Raises `ValueError` if no valid candles are left.

### 3.2 Wickless liquidity lines (step A)

A **wickless** candle has almost no wick on one side. The code uses two simple rules:

| Line type | Candle rule | Level price | Side |
|---|---|---|---|
| **Upper liquidity** ("red wickless top") | `close < open` and `(high - open) / high <= tol` | the candle's `high` | Bearish |
| **Lower liquidity** ("green wickless bottom") | `close > open` and `(open - low) / low <= tol` | the candle's `low` | Bullish |

- `tol` is the **wick tolerance**. Default is `0.0001`, which is 0.01 % of price.
- `tol = 0.0` means exact ticks only: `high == open` or `low == open`.
- A doji candle (`close == open`) is never a signal. It is neither red nor green.
- A red candle with a long bottom wick is not a signal. Only the top wick matters for red.
- A green candle with a long top wick is not a signal. Only the bottom wick matters for green.
- These rules use the exact formulas from the project spec.

The function `detect_wickless_masks` returns two boolean columns for every candle.
`detect_wickless_levels` returns one `LiquidityLevel` object for each match.
Each object stores: timeframe, kind (`upper` or `lower`), time, price, and source candle index.

### 3.3 Sweeps and breakouts (step B)

Each line is tested against **every later candle only**. The candle that made the line is
never tested against itself. The code uses these rules:

**Upper line at price L (bearish side):**

| Test on a later candle | Event | Status |
|---|---|---|
| `high > L` and `close <= L` | `UPPER_SWEEP` (price wicks above L, then closes back at or below L = rejection) | `SWEPT` |
| `close > L` | `UPPER_BREAKOUT` (price closes above L = continuation) | `BROKEN` |
| anything else | no event | `ACTIVE` (unchanged) |

**Lower line at price L (bullish side):**

| Test on a later candle | Event | Status |
|---|---|---|
| `low < L` and `close >= L` | `LOWER_SWEEP` (price wicks below L, then closes back at or above L = bounce) | `SWEPT` |
| `close < L` | `LOWER_BREAKDOWN` (price closes below L = continuation) | `BROKEN` |
| anything else | no event | `ACTIVE` (unchanged) |

Details:

- If a candle closes beyond the line, it is a breakout or breakdown. This check runs first.
- A line can have more than one event over time. The engine stores **all** events in
  `level.events`. The displayed `status`, `event`, `event_time` and `event_price` always show
  the **latest** event.
- A line that is never crossed stays `ACTIVE`. In the UI it is drawn as a solid line.
- `event_price` is the close of the candle that made the event.
- `detect_liquidity(df, timeframe, tol)` is the short way to run A then B.

### 3.4 The 15m ↔ 1m alignment gate (step C)

File function: `cross_check_alignment(levels_15m, df_1m, levels_1m=None, window_minutes=30)`.

**Goal:** check if the latest 15m liquidity event is confirmed or denied by 1m price action.

**Which 15m event is used:** the one with the latest `event_time` across both kinds.
If two have the same time, a `SWEPT` event is preferred over a `BROKEN` event.
If no 15m line has been crossed at all, the result is `WATCHING`
("No 15m liquidity cross/sweep yet").

**Time window:** `event_time - window_minutes` to `event_time + window_minutes`.
The window is clipped to the range of the available 1m data.
Default is ±30 minutes. You can set 15–60 minutes in the sidebar.

**1m evidence inside the window:**

| 1m signal | Counts as |
|---|---|
| 1m red wickless top (detected with the engine default tolerance 0.01 %) | Bearish |
| 1m green wickless bottom (detected with the engine default tolerance 0.01 %) | Bullish |
| 1m candle with `high > level price` and `close <= level price` | Bearish (sweep / rejection of the 15m level) |
| 1m candle with `low < level price` and `close >= level price` | Bullish (sweep / bounce of the 15m level) |
| 1m upper liquidity line that was `SWEPT` inside the window | Bearish |
| 1m lower liquidity line that was `SWEPT` inside the window | Bullish |

**Classification:**

| Latest 15m event is on... | 1m shows expected side | 1m shows only opposite side | 1m shows nothing |
|---|---|---|---|
| Upper line (bearish side) | `ALIGNED_BEARISH` | `CONFLICTING` | `WATCHING` |
| Lower line (bullish side) | `ALIGNED_BULLISH` | `CONFLICTING` | `WATCHING` |

**Extra caution note:** if the 15m event status is `BROKEN` (a breakout above an upper line, or
a breakdown below a lower line), the reason text adds a note. A breakout or breakdown is
continuation, not a rejection. Treat the alignment with more care.

The result also has: `event_15m` (kind, price, line time, event, event time, status),
`confirmations_1m` (up to 12 short text lines), `opposite_signals_1m`, `window`, `bias`
("Bearish", "Bullish", "Neutral (watching)", "Neutral (conflict)") and `reason`.

### 3.5 If / Else reaction → Fair Value Gap (step D)

File function: `detect_reaction_fvgs(df, levels, timeframe, max_follow_bars=2)`.

An FVG is a price gap between the first and third candle of a fast 3-candle move.
Let `c1 = candle i-2`, `c2 = candle i-1`, `c3 = candle i`.

- **Bearish FVG:** `c1.low > c3.high` → zone is `[c3.high, c1.low]`.
- **Bullish FVG:** `c1.high < c3.low` → zone is `[c1.high, c3.low]`.

**IF:** the line's latest event is a **sweep** (a rejection or bounce, status `SWEPT`), the
engine scans the 3-candle sequence that ends at the sweep candle, and the next 2 candles after it
(`max_follow_bars = 2`). For an upper sweep it looks for a **bearish** FVG. For a lower sweep it
looks for a **bullish** FVG. The first match is saved. The line is marked `FVG DETECTED`.

**ELSE:** if the line was broken (breakout or breakdown), or no matching 3-candle imbalance
formed, the line is flagged **`No FVG Reaction — Breakout/Continuation`**. The engine does not
invent a zone. The AI report must report this flag honestly.

Other details:

- A bullish imbalance after an upper sweep is not used as the bearish reaction FVG.
- Lines with no event yet have `fvg_status = "Pending"`.
- `detect_all_fvgs(df, timeframe, direction=None)` is a separate helper. It scans every
  3-candle sequence and is used in the tests. The dashboard uses reaction FVGs only, because
  they are tied to a liquidity sweep.

### 3.6 `run_scan` result

`run_scan(df_15m, df_1m, symbol, tol, window_minutes)` returns a dict with:

- `summary`: JSON-ready summary
  - `symbol`, `current_price` (last 1m close), `last_15m_close`, `tol`, `window_minutes`
  - `alignment` (the full gate result)
  - `levels_15m`, `levels_1m` (each row: timeframe, kind, timestamp, price, status, event,
    event_time, event_price, fvg_status)
  - `fvgs_15m`, `fvgs_1m` (each row: timeframe, direction, timestamp (c3 time), top, bottom,
    source_level, note)
  - `no_fvg_reaction`: lines flagged `No FVG Reaction — Breakout/Continuation`, per timeframe
  - `active_counts`: counts of active / swept / broken upper and lower lines, per timeframe
- `levels`: the `LiquidityLevel` objects (used for charting)
- `fvgs`: the `FVG` objects (used for charting)
- `data`: the cleaned 15m and 1m DataFrames (used for charting)

`build_ai_payload(scan, enrichment)` cuts this down for the LLM. It keeps the last 25 15m
levels, the last 40 1m levels, the last 25 FVGs per timeframe, the last 15 no-FVG flags per
timeframe, the alignment result, the counts, and the enrichment summary.

---

## 4. Data providers

File: `data/provider.py`. Both modes return a clean OHLCV DataFrame with columns
`open, high, low, close, volume` and a timezone-naive `DatetimeIndex`.

### 4.1 yfinance mode (default, free)

| Timeframe | Call | Typical data |
|---|---|---|
| 15m | `yf.download(symbol, period="5d", interval="15m")` | about 5 trading days |
| 1m | `yf.download(symbol, period="1d", interval="1m")` | the last trading day only |

Ticker mapping (`yahoo_symbol`):

| You type | Yahoo symbol |
|---|---|
| `NIFTY`, `NIFTY50`, `NIFTY 50` | `^NSEI` |
| `BANKNIFTY`, `BANKNIFTY50` | `^NSEBANK` |
| `SENSEX` | `^BSESN` |
| `FINNIFTY` | `NIFTY_FIN_SERVICE.NS` |
| `MIDCPNIFTY` | `NIFTY_MID_SELECT.NS` |
| Anything with `^`, `.`, `=`, or `-` (for example `RELIANCE.NS`, `BTC-USD`, `^GSPC`) | used as typed |
| A bare stock name like `RELIANCE`, `TCS`, `HDFCBANK` | adds `.NS` (NSE, India) |

For BSE stocks, type the full Yahoo ticker, for example `500325.BO`.
yfinance returns adjusted columns too. The cleaner keeps the raw `close`.

### 4.2 DhanHQ v2 mode (live Indian market)

- Endpoint: `POST https://api.dhan.co/v2/charts/intraday`.
- Headers: `access-token` and `client-id` from `.env`, plus JSON content type.
- Body: `securityId`, `exchangeSegment`, `instrument`, `interval` (`"15"` or `"1"`), `oi: false`,
  `fromDate`, `toDate` (format `YYYY-MM-DD HH:MM:SS`).
- Date range: 15m asks for the last 5 days. 1m asks for the last 2 days.
- Response: parallel arrays (`open`, `high`, `low`, `close`, `volume`, `timestamp`).
  The provider turns them into rows.
- Timestamps are epoch seconds. They are converted to `Asia/Kolkata` and made timezone-naive.
- The provider normalizes the data the same way as yfinance mode.

**Security IDs:** DhanHQ needs a numeric security ID. The built-in map has these:

| Ticker | securityId | Segment | Instrument |
|---|---|---|---|
| RELIANCE | 2885 | NSE_EQ | EQUITY |
| TCS | 11536 | NSE_EQ | EQUITY |
| HDFCBANK | 1333 | NSE_EQ | EQUITY |
| ICICIBANK | 4963 | NSE_EQ | EQUITY |
| INFY | 1594 | NSE_EQ | EQUITY |
| SBIN | 3045 | NSE_EQ | EQUITY |
| ITC | 1660 | NSE_EQ | EQUITY |
| LT | 11483 | NSE_EQ | EQUITY |
| AXISBANK | 5900 | NSE_EQ | EQUITY |
| BHARTIARTL | 10604 | NSE_EQ | EQUITY |
| KOTAKBANK | 1922 | NSE_EQ | EQUITY |
| HINDUNILVR | 1394 | NSE_EQ | EQUITY |
| NIFTY (NIFTY 50) | 13 | IDX_I | INDEX |
| BANKNIFTY (BANK NIFTY) | 25 | IDX_I | INDEX |

For any other stock, type the numeric ID in the **DhanHQ Security ID** sidebar field, or set
`DHAN_SECURITY_ID` in `.env`. `RELIANCE.NS` is matched to `RELIANCE` in the map.
Find IDs at https://dhanhq.co/docs/v2/instruments/ .

**Clear errors you may see:**

- Missing `DHAN_CLIENT_ID` or `DHAN_ACCESS_TOKEN`: the app says which variables to add and
  suggests switching to yfinance.
- No security ID known: the app asks for the ID in the sidebar or in `DHAN_SECURITY_ID`.
- HTTP 401: the key is wrong or the token expired. DhanHQ tokens expire every day.
- HTTP 429: rate limit. Wait a few seconds.
- Empty timestamps: the market is closed, or there is no data in the range. Try again in
  market hours.

---

## 5. tradingmcp enrichment

File: `services/tradingmcp_bridge.py`. Repository: `vendor/tradingmcp`, cloned from
https://github.com/atilaahmettaner/tradingmcp at commit
`898ccd33fcefedd9df80b4bc111e35a81adc8938` (the `tradingmcp` version is 1.0.0).

### 5.1 Why the bridge does not use the MCP server

The `tradingmcp` package says `requires-python = ">=3.10,<3.14"`. Its MCP server also needs the
`mcp` package. This workspace runs Python 3.14. But the core service modules in
`vendor/tradingmcp/src` use only the standard library and `httpx`. The bridge adds
`vendor/tradingmcp/src` to `sys.path` and imports those modules directly. So the enrichment
works on Python 3.14, and no extra install is needed.

### 5.2 What the bridge calls

All calls are **read-only research**. They never change the custom scanner result.

| Enrichment key | tradingmcp function | Args used | Always called? |
|---|---|---|---|
| `quote` | `yahoo_finance_service.get_price` | ticker | yes |
| `smart_money` | `smart_money_service.analyze_smart_money` | period `6mo`, interval `1d` | yes |
| `sentiment` | `marketaux_service.analyze_sentiment` | category `all`, limit `20` | yes |
| `market_snapshot` | `yahoo_finance_service.get_market_snapshot` | — | only if "Include global market snapshot" is on |
| `backtest_rsi` | `backtest_service.run_backtest` | strategy `rsi`, period `6mo`, capital 100000, commission 0.1 %, slippage 0.05 %, interval `1d` | only if "Include RSI backtest" is on |

- The ticker is converted to a Yahoo symbol first. For example `RELIANCE` → `RELIANCE.NS`.
- The exchange argument is `NSE` for `.NS` symbols, else `US`. A symbol that already has a
  Yahoo suffix (`.NS`, `.BO`, `^`, `=` or `-`) is passed through unchanged by tradingmcp.
- Each call runs in its own worker thread. The app uses a **12 second** timeout per call
  (`get_enrichment(..., timeout=12.0)`). If a call is still running after the timeout, the
  bridge returns `{"error": "Timed out after 12s"}` for that key and keeps the other keys.
- Any exception is caught. `get_enrichment` never raises. So the dashboard cannot crash because
  of an upstream service.
- The raw responses are trimmed before display and before the AI payload. For example, the
  snapshot keeps only 3 entries per group, and sentiment keeps 5 headlines.

### 5.3 What smart money means here

The `tradingmcp` smart-money block is a set of **proxies** built from daily price and volume
history. It includes an RSI-horizon "banker / hot money / retail" split, a banker fund-flow
oscillator, and a volume-flow composite. These are not real institutional flow data.
The repo says this in its own output. The AI prompt tells the model to report it as a proxy.

### 5.4 Optional news sentiment

`tradingmcp` news and sentiment use the Marketaux API. You need `MARKETAUX_API_TOKEN` for
that. You can put it in the project `.env` or in `vendor/tradingmcp/.env` (the bridge loads the
vendor `.env` if it exists). Without the token, the sentiment block shows
`sentiment_label: "Unavailable"` and an error note. The rest of the bridge still works.

### 5.5 Return shape

- `enabled`: whether the sidebar toggle was on.
- `available`: `true` if the vendored modules loaded, else `false` with an `error`.
- `source`: repo and commit label.
- `quote`, `smart_money`, `sentiment` (and `market_snapshot`, `backtest_rsi` if enabled).
- `warnings`: short list of keys that failed or timed out.
- `note`: "results are partial" when there are warnings.

`summarize_for_ai(enrichment)` makes a smaller copy for the LLM.
If the toggle is off, the payload has `{"enabled": false}`.

---

## 6. NVIDIA NIM report

File: `ai/nvidia_report.py`.

| Setting | Value |
|---|---|
| Base URL | `https://integrate.api.nvidia.com/v1` (OpenAI-compatible) |
| API key | `NVIDIA_API_KEY` from `.env` / environment |
| Default model | `meta/llama-3.3-70b-instruct` (override with `NVIDIA_MODEL`) |
| Library | `openai` Python SDK |
| Request | `temperature=0.2`, `top_p=0.9`, `max_tokens=1800`, `timeout=120 s`, `max_retries=1` |

**Input:** the compact JSON payload from `build_ai_payload`. It contains the symbol, current
price and last 15m close, the wick tolerance, the alignment status, the 15m event and 1m
confirmations, active counts, the 15m and 1m liquidity level tables (with statuses), the FVG
zones, the no-FVG flags, and the `tradingmcp` summary.

**System prompt:** the model must write Markdown with exactly these five sections, in this
order:

1. **Executive Setup Summary** — Bias: Bullish / Bearish / Neutral, plus Confidence
   (High / Medium / Low) and a one-line reason.
2. **15m vs. 1m Liquidity Cross-Check** — exact prices and sweep/breakout status, the alignment
   status, and the 1m confirmations (or what is missing).
3. **Fair Value Gap (FVG) Reaction Zones** — exact price ranges and direction, or
   "None detected", plus any `No FVG Reaction — Breakout/Continuation` flags.
4. **Market Context (`tradingmcp` Enrichment)** — sentiment, smart-money proxies, quote and
   snapshot. It must say plainly when enrichment is missing.
5. **Key Risk & Invalidation Levels** — concrete invalidation prices and risks, then the
   disclaimer line.

The prompt also says: use only numbers from the payload, do not invent prices, be honest about
conflicts and missing data, and keep the report to 350–600 words.

**Error handling:**

| Problem | What you see in the app |
|---|---|
| `NVIDIA_API_KEY` missing | "NVIDIA_API_KEY is not set. Add it to your .env file ... The scanner results below are still valid." |
| HTTP 401 | "NVIDIA rejected the API key (HTTP 401)..." |
| HTTP 429 | "NVIDIA NIM rate limit reached (HTTP 429). Wait about a minute..." |
| HTTP 402 / 403 | "NVIDIA NIM refused the request ... Check your NVIDIA account and model access." |
| HTTP 5xx | "NVIDIA NIM is temporarily unavailable ... Retry shortly." |
| Timeout | "The NVIDIA NIM request timed out..." |
| Network / DNS | "Could not reach NVIDIA NIM (network error)..." |
| Empty answer | "NVIDIA NIM returned an empty report. Retry the scan." |

If the model forgets the disclaimer, the app appends it and shows a small warning.
Also, `report_to_html(markdown_text, title)` turns the report into a standalone dark-mode HTML
file. It uses the `markdown` package, with a small fallback converter if that is missing.

Get a key at https://build.nvidia.com . The free tier can be busy and return 429 at peak times.

---

## 7. How to use the dashboard

Start: `streamlit run app.py` → open http://localhost:8501.

### 7.1 Sidebar controls

| Control | Default | What it does |
|---|---|---|
| **Data Source** | `yfinance` | `yfinance` (free, no key) or `DhanHQ API` (needs `.env` credentials). |
| **Ticker** | `RELIANCE.NS` | Any Yahoo ticker. Examples: `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `NIFTY`, `BANKNIFTY`. In DhanHQ mode: `RELIANCE`, `TCS`, `HDFCBANK`, `NIFTY`, ... |
| **DhanHQ Security ID** | empty (only in DhanHQ mode) | Numeric ID for stocks not in the built-in map. Leave empty to use the map or `DHAN_SECURITY_ID`. |
| **Wick tolerance** | `0.010 %` | Range `0.000 %` to `0.050 %`, step `0.005 %`. `0.000 %` = exact ticks only. A higher value accepts candles with slightly bigger wicks, so you get more levels. |
| **15m ↔ 1m alignment window** | `30` min | Range 15 to 60 minutes, step 5. 1m signals within ± this many minutes of the 15m event can confirm it. |
| **Enable tradingmcp enrichment** | on | Turns all tradingmcp calls on or off. |
| **Include global market snapshot** | on | Adds the market snapshot call. Off makes the run faster. |
| **Include RSI backtest** | off | Adds a daily RSI backtest call. Slower. |
| **Generate NVIDIA AI report** | on | Turns the AI call on or off. Off gives scanner results only. |
| **🚀 Run Scan & Generate AI Report** | — | Starts the pipeline. Nothing runs until you click it. |

The sidebar also shows the current NVIDIA model name, and if the API key is set.

### 7.2 What happens after you click Run

1. A spinner shows "Fetching 15m and 1m candles...".
2. A spinner shows "Running wickless liquidity, alignment gate and FVG engine...".
3. If tradingmcp is on: "Fetching tradingmcp enrichment (read-only)...".
4. If the AI report is on: "Generating NVIDIA NIM report...".
5. The results appear below, in this order: header line, 4 metric cards, a "Why this
   alignment?" expander, the chart tabs, the AI report panel, the tradingmcp expander, the raw
   data expanders, and the disclaimer.

A typical yfinance run takes a few seconds plus the AI time (often 5–30 seconds).

### 7.3 Metric cards (top row)

| Card | Shows | How to read it |
|---|---|---|
| **Current Price (1m close)** | Last 1m close, with the last 15m close below it | This is the reference price. |
| **15m ↔ 1m Alignment** | Colored badge + Bias text | Red badge = `ALIGNED_BEARISH`, green = `ALIGNED_BULLISH`, yellow = `WATCHING`, purple = `CONFLICTING`. |
| **Active Liquidity (15m)** | ▲ (red) count of active upper lines, ▼ (green) count of active lower lines. Small text: active counts on 1m, plus 15m swept and broken counts. | "Active" means the line has not been crossed yet. |
| **Nearest FVG Zone** | Direction and price range of the FVG closest to the current price. Small text: timeframe, time, and "price inside zone" if true. | "None detected" means no reaction FVG formed on either timeframe. |

### 7.4 "Why this alignment?" expander

Shows the plain-text reason, the latest 15m event (event name, line side, price, line time,
cross time), the 1m confirmations (or opposite signals), and the exact cross-check window.

### 7.5 AI report panel

- When the report works: the Markdown report, then **⬇️ Download Report (.md)** and
  **⬇️ Download Report (.html)** buttons, then the model name.
  File names look like `RELIANCE_NS_report.md` and `RELIANCE_NS_report.html`.
- The HTML file is a dark page you can open in any browser or print to PDF.
- When the key is missing or NVIDIA fails: a red alert with the reason. Scanner results stay.
- When the AI toggle is off: a blue note that the AI report is turned off.

### 7.6 tradingmcp expander

Shows the quote, news sentiment, and smart-money proxy blocks as small JSON views. It also
shows any warnings, such as a timeout or the missing Marketaux token. If the bridge is not
available, you see a short warning and the error.

### 7.7 Raw data expanders

- **Detected Liquidity Table (15m + 1m):** one row per wickless line. The 15m rows come
  first, then the 1m rows; each block is in time order. Columns: timeframe, kind, timestamp,
  price, status, event, event_time, event_price, fvg_status. The caption explains the status
  values.
- **Detected FVG Table (15m + 1m):** one row per FVG. Columns: timeframe, direction, timestamp,
  bottom, top, source_level, note. Below it, a second table lists the lines flagged
  `No FVG Reaction — Breakout/Continuation`.
- **Scanner JSON payload (sent to AI):** the exact trimmed JSON sent to NVIDIA. Useful for
  checking that the AI report matches the data.

---

## 8. Reading the charts and tables

Two tabs: **15m Chart** and **1m Chart**. Each is an interactive Plotly candlestick chart.

**Candles:** green = close above open, red = close below open.

**Horizontal lines (liquidity):**

| Color | Meaning |
|---|---|
| Red | Upper liquidity line: a red candle had no top wick. Its high is the level. |
| Green | Lower liquidity line: a green candle had no bottom wick. Its low is the level. |

| Line style | Status |
|---|---|
| Solid | `ACTIVE` (not crossed yet) |
| Dotted | `SWEPT` (wick went through, close came back) |
| Dashed | `BROKEN` (close went through: breakout or breakdown) |

The label at the right end shows side, price, status, and the event name if crossed.
For example: `UPPER 100.00 · SWEPT (Upper Sweep)`.

**Shaded rectangles (FVG):**

- Red tint = bearish FVG. Green tint = bullish FVG.
- The box top and bottom are the FVG zone (`bottom` and `top` columns).
- The box starts at the confirming candle (c3) minus one bar and runs to the right edge.

**Limits:** each chart draws up to 60 lines (active lines plus recent crossed lines) and the
last 40 FVGs. This keeps the chart readable. The tables always have every line and FVG.

**Hover:** the tooltip shows OHLC values. Drag to zoom. Double-click to reset. Use the Plotly
toolbar to pan and download an image.

---

## 9. The Dhan TradingCharts indicator

File: `dhan/chartscript_indicator.txt`. It is a Pine Script v5 style script for
[tradingcharts.co](https://tradingcharts.co) by Dhan.

**How to use:**

1. Open tradingcharts.co and load your stock.
2. Open **Indicators → ChartScript / Pine Editor → New**.
3. Paste the whole file content. Save it with a name like "Wickless Liquidity & FVG".
4. Click **Add to chart**.
5. Add it on a **15-minute** chart. Add it again on a **1-minute** chart. Use the same
   tolerance on both.
6. Compare the two charts by hand with the alignment table in section 3.4.

**Inputs:**

| Input | Default | Meaning |
|---|---|---|
| Wick tolerance (%) | `0.01` | Same as the app `tol`. Use `0.0` for exact ticks. |
| Show active (untouched) levels | on | Draw `ACTIVE` lines. |
| Show swept / broken levels | on | Draw `SWEPT` and `BROKEN` lines. |
| Show 3-candle FVG zones | on | Draw FVG boxes. |
| Show price labels | on | Text labels with prices. |
| Level line length (bars) | `40` | How far right each line extends. |

**What it does:**

- Marks a red no-top-wick candle (upper line) and a green no-bottom-wick candle (lower line).
- Tracks the latest line of each kind. Changes its style: solid (active), dotted (swept),
  dashed (broken). Uses the same sweep/break rules as the Python engine.
- Draws a box for every 3-candle FVG. Same rules: `c1.low > c3.high` (bearish) and
  `c1.high < c3.low` (bullish). The script scans all sequences, not only reaction FVGs.
- Has alert conditions: new line, sweep, breakout, breakdown, and FVG formed.

**Note:** Dhan's ChartScript dialect can differ from standard Pine v5. If a `line.*`, `box.*`
or `label.*` call is rejected by the editor, rename only the plot call. The conditions and
prices are the reference logic.

---

## 10. Configuration reference

| Variable | Required | Used by | Default / notes |
|---|---|---|---|
| `NVIDIA_API_KEY` | for AI report | `ai/nvidia_report.py` | No default. Format `nvapi-...`. |
| `NVIDIA_MODEL` | no | `ai/nvidia_report.py` | `meta/llama-3.3-70b-instruct` |
| `DHAN_CLIENT_ID` | for DhanHQ mode | `data/provider.py` | From your DhanHQ account. |
| `DHAN_ACCESS_TOKEN` | for DhanHQ mode | `data/provider.py` | Expires daily. |
| `DHAN_SECURITY_ID` | no | `data/provider.py` | Fallback ID for stocks not in the built-in map. |
| `MARKETAUX_API_TOKEN` | no | tradingmcp sentiment | Without it, sentiment is "Unavailable". |
| `PROXY_HOST`, `PROXY_PORT`, `PROXY_USERNAME_PREFIX`, `PROXY_PASSWORD`, `PROXY_ENABLED` | no | tradingmcp Yahoo access | Optional proxy. See `vendor/tradingmcp/.env.example`. |
| `MARKETAUX_DAILY_BUDGET` | no | tradingmcp | Default 90 requests per day. |

- `.env` is read with `python-dotenv`. Restart Streamlit after you change `.env`.
- Engine constants in `engine/scanner.py`: `DEFAULT_TOL = 0.0001`, `NO_FVG_FLAG`,
  alignment labels, event labels.
- `max_follow_bars = 2` in `detect_reaction_fvgs` is the number of candles after the sweep
  event that are checked for an FVG.
- `cross_check_alignment` treats ±`window_minutes` as the window. The app default is 30.

### Python dependencies (`requirements.txt`)

`streamlit`, `pandas`, `numpy`, `yfinance`, `plotly`, `openai`, `python-dotenv`, `httpx`,
`markdown`, `requests`, `pytest`.

---

## 11. Project structure

```
app.py                          Streamlit localhost UI (http://localhost:8501)
engine/
  __init__.py
  scanner.py                    wickless candles, crosses, 15m/1m gate, FVG detection
data/
  __init__.py
  provider.py                   yfinance + DhanHQ v2 client
services/
  __init__.py
  tradingmcp_bridge.py          atilaahmettaner/tradingmcp integration (read-only)
ai/
  __init__.py
  nvidia_report.py              NVIDIA NIM API client + Markdown to HTML
dhan/
  chartscript_indicator.txt     Dhan TradingCharts indicator reference
tests/
  test_scanner.py               pytest suite with synthetic OHLC fixtures (32 tests)
vendor/
  tradingmcp/                   cloned repo, pinned commit 898ccd3
.env.example                    environment variable template
.gitignore                      ignores .env, .venv, __pycache__, ...
requirements.txt
README.md
```

The `vendor/tradingmcp` folder is a full git clone, so it has its own `.git` folder.

---

## 12. Tests and checks

```bash
# Run the scanner unit tests
.venv/bin/python -m pytest tests/test_scanner.py -q
```

Expected: `32 passed`.

The tests use only synthetic OHLC candles. They cover:

- yfinance MultiIndex and uppercase column cleaning
- red candle with no top wick → upper line; red candle with a top wick → ignored
- green candle with no bottom wick → lower line; green candle with a bottom wick → ignored
- doji and wrong-direction candles
- tolerance: exact boundary at 0.01 %, `tol = 0.0` needs exact ticks, both sides
- upper sweep (rejection) vs upper breakout, active line left untouched
- lower sweep (bounce) vs lower breakdown
- a line is not tested against its own candle
- a line records all events, and the latest event sets the status
- bearish FVG after an upper sweep, bullish FVG after a lower sweep
- wrong-direction imbalance is not used; breakout and no-imbalance both get the no-FVG flag
- `detect_all_fvgs` for both directions
- alignment: `ALIGNED_BEARISH` (1m wickless top, and 1m direct sweep), `ALIGNED_BULLISH`
  (1m wickless bottom), `WATCHING` (no 1m signal, no 15m event), `CONFLICTING` (opposite 1m
  signal only), time window limits, and 1m swept lines inside the window
- full `run_scan` end to end, payload keys, and an empty-signal run

Other quick checks:

```bash
# Compile check (dry-run imports without starting Streamlit)
.venv/bin/python -m py_compile app.py services/tradingmcp_bridge.py data/provider.py ai/nvidia_report.py engine/scanner.py

# Check the tradingmcp bridge can load the vendored services
.venv/bin/python -c "from services.tradingmcp_bridge import is_available; print(is_available())"
# -> (True, None)

# Headless UI smoke test (no browser) — expect: exceptions: []
.venv/bin/python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=60).run(); print('exceptions:', [e.value for e in at.exception])"
```

> Do not use `python -c "import app"`. Streamlit scripts call `st.stop()` and must run inside
> Streamlit or under `AppTest`. Use the compile check or the headless smoke test above.

---

## 13. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "yfinance returned no 15m candles ..." | Wrong ticker, or no data for the range. | NSE stocks need `.NS` (for example `RELIANCE.NS`). Indices: `NIFTY` or `^NSEI`. BSE: `.BO`. Wait for market hours. |
| 1m chart is empty or shows only one day | yfinance gives 1m data for the last trading day only. | This is normal. The 15m chart has 5 days. For live intraday data, use DhanHQ mode. |
| "DhanHQ credentials are not configured ..." | `.env` has no DhanHQ keys. | Add `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN` to `.env`, then restart Streamlit. Or use yfinance. |
| "DhanHQ rejected the credentials (401)" | Wrong ID or token, or the token expired. | Make a new access token in the DhanHQ portal. Update `.env`. Restart. |
| "DhanHQ rate limit hit (429)" | Too many requests. | Wait a few seconds and click Run again. |
| "No DhanHQ security ID is known for ..." | Ticker is not in the built-in map. | Type the numeric ID in the sidebar field, or set `DHAN_SECURITY_ID`. |
| "DhanHQ returned no ... candles" | Market closed, or no data in the last days. | Run in market hours. Check the security ID. |
| "AI report unavailable: NVIDIA_API_KEY is not set ..." | No key in `.env`. | Add `NVIDIA_API_KEY=nvapi-...` to `.env`. Restart Streamlit. |
| "NVIDIA NIM rate limit reached (HTTP 429)" | Free tier is busy. | Wait about a minute and run again. Or set a lighter `NVIDIA_MODEL`. |
| "NVIDIA rejected the API key (HTTP 401)" | Key is wrong or has spaces. | Check the key in `.env`. Restart Streamlit. |
| The report says enrichment is missing | tradingmcp call timed out or failed. | Run again. Untick the snapshot or backtest toggles to make the run faster. |
| Sentiment shows "Unavailable" | `MARKETAUX_API_TOKEN` is not set. | This is optional. Add the token to `.env` for news sentiment. |
| A legacy `.env` change has no effect | Streamlit caches environment variables at start. | Stop Streamlit (Ctrl+C) and start it again. |
| Too many lines on the chart | Tolerance is loose for this stock. | Lower the wick tolerance. `0.000 %` gives exact-tick lines only. |
| Too few lines on the chart | Tolerance is tight for this stock. | Raise the wick tolerance up to `0.050 %`. |
| "Nearest FVG Zone: None detected" | No swept line made a 3-candle imbalance. | Read the "No FVG Reaction" table. A breakout or fast move often gives no FVG. |
| Alignment is `WATCHING` | The 15m event has no 1m confirmation in the window yet, or no 15m line was crossed. | Open "Why this alignment?" and check the window. Increase the window to 45–60 minutes. |
| A line shows `BROKEN` but the badge still says aligned | The spec maps upper → bearish and lower → bullish. | Read the caution note in "Why this alignment?". A breakout is continuation, not a rejection. |
| Server page does not open | Wrong port, or Streamlit stopped. | Start again: `streamlit run app.py`. Check the terminal for errors. |
| Port 8501 is busy | Another app uses it. | `streamlit run app.py --server.port 8502`. |

---

## 14. Limits and known behaviour

- **yfinance:** 1m data covers one trading day. 15m data covers 5 days. Outside market hours
  you scan the most recent session. Free data can be delayed.
- **DhanHQ:** access tokens expire daily. Intraday requests are limited to the last few days
  here. Fees and data rules are set by DhanHQ.
- **Alignment time:** the 1m confirmation step uses the engine default tolerance (0.01 %) for
  1m wickless candles, even if you change the sidebar slider. The 15m lines and the level
  sweep tests use your slider value. The 1m lines drawn on the chart and the 1m liquidity
  levels in the table use your slider value.
- **Alignment side mapping:** the gate follows the project spec. An upper-line event (sweep or
  breakout) is on the bearish side. A lower-line event (sweep or breakdown) is on the bullish
  side. A `BROKEN` event gets an extra caution note.
- **Reaction FVG search:** the engine checks the 3-candle sequence ending at the sweep candle
  and up to 2 candles after it. If no matching imbalance appears there, the level is flagged.
  FVGs that form later, or far from a sweep, are not used.
- **Latest event only:** each line shows its latest event. If a line was swept and later
  broken, it shows `BROKEN` and has no reaction FVG.
- **tradingmcp:** smart-money values are price/volume proxies, not real institutional flow.
  News sentiment needs the optional Marketaux token. Each call has a 12 second timeout, so a
  slow upstream returns partial results.
- **AI report:** the model is instructed to use only payload numbers. Always check the report
  against the raw tables and the JSON payload expander. The report is not financial advice.
- **Charts:** the chart shows the last 60 lines and the last 40 FVGs per timeframe. The
  tables show all of them.
- **Not included:** order placement, paper trading, alerts, a database, or user login. This is
  a read-only research dashboard.

---

## 15. Glossary

| Term | Simple meaning |
|---|---|
| **Candle (OHLC)** | One time bar: open, high, low, close. |
| **Wick** | The thin line above or below a candle body. It shows the highest or lowest price reached. |
| **Wickless candle** | A candle with no wick (or a wick within tolerance) on one side. The body reaches the extreme price. |
| **Upper liquidity line** | The high of a red candle with no top wick. Traders expect sell orders just above it. |
| **Lower liquidity line** | The low of a green candle with no bottom wick. Traders expect buy orders just below it. |
| **Sweep** | Price wicks past a line, then closes back on the same side. A rejection (upper) or a bounce (lower). |
| **Breakout / breakdown** | Price closes past a line. The move continues. |
| **Fair Value Gap (FVG)** | A price range between candle 1 and candle 3 of a fast move that candle 2 skipped. The chart marks it as a zone. |
| **Alignment** | Both timeframes point the same way: 15m event plus 1m confirmation. |
| **WATCHING** | A 15m line was crossed, but 1m has not confirmed it yet. |
| **CONFLICTING** | The 1m signals only point the opposite way from the 15m event. |
| **Tolerance (`tol`)** | The largest wick, as a fraction of price, that still counts as "no wick". |
| **tradingmcp** | A separate open-source repo with read-only market research tools. The app uses it for extra context. |
| **Marketaux** | A news API. `tradingmcp` uses it for news sentiment. It needs a token. |
| **Smart money (proxy)** | A score from price and volume history. It hints at big-player activity. It is not real fund-flow data. |
| **NVIDIA NIM** | NVIDIA's hosted AI model service. The app sends the scan JSON and gets the Markdown report. |
| **Invalidation level** | A price where the current setup idea is wrong. The report lists these. |

---

## 16. Security

- `.env`, `.env.*` (except `.env.example`), `.venv/`, `__pycache__/` and `.streamlit/secrets.toml`
  are in `.gitignore`.
- Never commit API keys or tokens.
- All secrets are read from environment variables at runtime. No key is hardcoded in the code.
- The DhanHQ token is sent only to `https://api.dhan.co`. The NVIDIA key is sent only to
  `https://integrate.api.nvidia.com`. tradingmcp calls Yahoo Finance and (if set) Marketaux.
- The app is for localhost use. It has no login. Do not expose the port to the open internet.

---

## Disclaimer

This project is technical research and educational software only. It is not financial,
investment, or trading advice. Markets carry risk. Do your own research and manage your risk.
