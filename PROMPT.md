# MASTER PROMPT: Build Localhost Stock Liquidity, FVG & NVIDIA AI Report Terminal

You are a senior quantitative Python engineer and full-stack developer. Build a complete, production-ready **localhost web application** for technical stock market analysis (focused on Indian NSE/BSE stocks and general Yahoo Finance tickers) that combines a custom **15m/1m Wickless Liquidity & Fair Value Gap (FVG) Engine**, the **`atilaahmettaner/tradingmcp`** GitHub repository, and an **NVIDIA NIM AI Report Generator**.

Execute this end-to-end in the current workspace: inspect the repo, create the project structure, write all code, install dependencies in a virtual environment, run unit tests, and verify the localhost server starts cleanly.

---

## 1. GitHub Repository Integration (Mandatory First Step)
1. Clone or inspect `https://github.com/atilaahmettaner/tradingmcp` into a local subfolder (e.g., `./vendor/tradingmcp` or install via `pip` pinned to the current commit hash for safety).
2. Inspect its source code and Python version requirements (3.10–3.13) before wiring it in.
3. Integrate its read-only research capabilities (market snapshot, news/sentiment, smart-money/accumulation analysis, and optional backtesting) as an **enrichment module** (`services/tradingmcp_bridge.py`).
4. Wrap all `tradingmcp` calls in graceful `try/except` fallbacks with timeouts so the localhost dashboard never crashes if an upstream endpoint is slow or unavailable.
5. Note: `tradingmcp` is strictly read-only enrichment. Do **not** let it replace the custom 15m/1m liquidity & FVG engine below.

---

## 2. Core Price-Action Engine (`engine/scanner.py`)
Implement clean, vectorized `pandas` logic with full type hints and configurable wick tolerance (`tol`, default `0.0001` = 0.01%, adjustable down to `0.0` for exact ticks):

### A. Directional Wickless Liquidity Detection (Run on BOTH 15m and 1m timeframes)
1. **Red Candle Without Top Wick (Open = High / Bearish Liquidity):**
   - Condition: `Close < Open` AND `((High - Open) / High) <= tol`
   - Action: Mark the candle's `High` as an active **Upper Liquidity Line** (store timestamp, price, timeframe, and status).
2. **Green Candle Without Bottom Wick (Open = Low / Bullish Liquidity):**
   - Condition: `Close > Open` AND `((Open - Low) / Low) <= tol`
   - Action: Mark the candle's `Low` as an active **Lower Liquidity Line** (store timestamp, price, timeframe, and status).

### B. Liquidity Cross / Sweep Detector (Run on BOTH 15m and 1m timeframes)
Track subsequent candles against each active liquidity line:
- **Upper Liquidity Sweep (Rejection):** `Candle.High > Liquidity_High` AND `Candle.Close <= Liquidity_High`
- **Upper Liquidity Breakout:** `Candle.Close > Liquidity_High`
- **Lower Liquidity Sweep (Bounce):** `Candle.Low < Liquidity_Low` AND `Candle.Close >= Liquidity_Low`
- **Lower Liquidity Breakdown:** `Candle.Close < Liquidity_Low`

### C. Multi-Timeframe Cross-Check Gate (15m ↔ 1m Alignment)
- Cross-check active **15m** liquidity events against **1m** price action inside the matching time window (e.g., within the last 15–30 minutes).
- Classify alignment status clearly:
  - `ALIGNED_BEARISH`: 15m upper liquidity crossed/swept + 1m confirms bearish wickless top / sweep / rejection.
  - `ALIGNED_BULLISH`: 15m lower liquidity crossed/swept + 1m confirms bullish wickless bottom / sweep / bounce.
  - `CONFLICTING` or `WATCHING`: 15m level active/crossed without 1m confirmation yet.

### D. If / Else Reaction → Fair Value Gap (FVG) Detector
- **IF** price reacts (sweeps and rejects/bounces) at a liquidity level, scan the 3-candle reaction sequence (`c1 = i-2`, `c2 = i-1`, `c3 = i`):
  - **Bearish FVG:** `c1.Low > c3.High` → mark FVG zone `[c3.High, c1.Low]`.
  - **Bullish FVG:** `c1.High < c3.Low` → mark FVG zone `[c1.High, c3.Low]`.
- **ELSE** (price breaks straight through without reaction or no 3-candle imbalance forms), explicitly flag `"No FVG Reaction — Breakout/Continuation"` so the AI report reflects reality honestly.

---

## 3. Market Data Providers (`data/provider.py`)
Support two selectable data modes in the UI:
1. **`yfinance` Mode (Default / Free Testing):** Fetches 15m (`period="5d", interval="15m"`) and 1m (`period="1d", interval="1m"`) candles. Handle newer `yfinance` MultiIndex columns cleanly. Default ticker example: `RELIANCE.NS`.
2. **DhanHQ v2 Intraday API Mode (Live Indian Market):** Uses `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN` from `.env` to pull live NSE/BSE 15m and 1m intraday candles via DhanHQ v2 endpoints, with clear error messages if credentials are not configured yet.

---

## 4. NVIDIA NIM AI Organized Report (`ai/nvidia_report.py`)
- Connect to NVIDIA's OpenAI-compatible endpoint:
  - `base_url="https://integrate.api.nvidia.com/v1"`
  - `api_key=os.environ["NVIDIA_API_KEY"]`
  - Default model: `meta/llama-3.3-70b-instruct` (overrideable via `NVIDIA_MODEL` env var).
- Send a clean JSON payload containing: symbol, current price, 15m & 1m red/green wickless levels, cross/sweep statuses, 15m↔1m alignment result, detected FVG zones, and `tradingmcp` sentiment/smart-money summary.
- Instruct the LLM to return a strictly organized Markdown report with these exact sections:
  1. **Executive Setup Summary** (Bias: Bullish / Bearish / Neutral + Confidence)
  2. **15m vs. 1m Liquidity Cross-Check** (Exact prices and sweep/breakout status)
  3. **Fair Value Gap (FVG) Reaction Zones** (Exact price ranges or "None detected")
  4. **Market Context (`tradingmcp` Enrichment)** (News sentiment & smart-money notes)
  5. **Key Risk & Invalidation Levels** (Clear disclaimer that this is technical research, not financial advice)
- Handle HTTP `429` rate limits and missing API keys gracefully with helpful UI alerts.

---

## 5. Localhost Web Dashboard (`app.py` — Streamlit on `http://localhost:8501`)
Build a sleek, dark-mode-friendly Streamlit web dashboard featuring:
- **Sidebar Controls:**
  - Data Source toggle (`yfinance` / `DhanHQ API`)
  - Ticker input (e.g., `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `NIFTY`)
  - Wick tolerance slider (`0.00%` to `0.05%`)
  - Toggle to enable/disable `tradingmcp` enrichment
  - Primary **"Run Scan & Generate AI Report"** button
- **Top Metrics Row:** Current Price, 15m↔1m Alignment Status badge, Active Upper/Lower Liquidity Levels, Active FVG Zone.
- **Interactive Charts (Plotly or `streamlit-lightweight-charts`):**
  - Dual tabs or side-by-side view for **15m** and **1m** candlestick charts.
  - Plot **Red horizontal lines** for Red Wickless-Top liquidity levels.
  - Plot **Green horizontal lines** for Green Wickless-Bottom liquidity levels.
  - Plot **shaded rectangles** for detected Bearish (red tint) and Bullish (green tint) Fair Value Gaps.
- **AI Report Panel:** Displays the structured NVIDIA AI report cleanly, plus **Download Report (.md)** and **Download Report (.html)** buttons.
- **Raw Data Expander:** Shows the detected liquidity table and FVG table for full transparency.

---

## 6. Bonus Deliverable: Dhan TradingCharts Indicator (`dhan/chartscript_indicator.txt`)
Include a standalone ChartScript / Pine-style reference script in `dhan/chartscript_indicator.txt` that plots the exact same Red (no top wick) and Green (no bottom wick) liquidity lines and 3-candle FVGs so the user can mirror these levels visually inside Dhan's TradingCharts (`tradingcharts.co`).

---

## 7. Project Structure, Security & Verification
Create this clean layout:
- `app.py` (Streamlit localhost UI)
- `engine/scanner.py` (wickless candles, crosses, 15m/1m gate, FVG detection)
- `data/provider.py` (`yfinance` + DhanHQ v2 client)
- `services/tradingmcp_bridge.py` (`atilaahmettaner/tradingmcp` integration)
- `ai/nvidia_report.py` (NVIDIA NIM API client)
- `dhan/chartscript_indicator.txt`
- `tests/test_scanner.py` (pytest suite with synthetic OHLC fixtures testing exact Red no-top-wick, Green no-bottom-wick, sweep vs. breakout, 15m↔1m alignment, and Bullish/Bearish FVG detection)
- `.env.example` (`NVIDIA_API_KEY=`, `NVIDIA_MODEL=`, `DHAN_CLIENT_ID=`, `DHAN_ACCESS_TOKEN=`)
- `.gitignore` (ensure `.env` and `__pycache__` are ignored — NEVER hardcode any API key)
- `requirements.txt` & `README.md` (with exact setup and `streamlit run app.py` instructions)

### Final Verification Steps (Do Not Skip)
1. Run `pytest` and ensure all unit tests in `tests/test_scanner.py` pass.
2. Run a quick dry-run import check of `app.py` and `services/tradingmcp_bridge.py`.
3. Output the exact terminal commands for me to add my `NVIDIA_API_KEY` to `.env` and launch `http://localhost:8501`.
