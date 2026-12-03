# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**estatement-analysis** is a FastAPI application that analyzes UOB eStatement PDFs to provide personalized financial insights. Users upload bank statements and receive analytics including monthly cashflow, spending patterns, category breakdowns, and balance trajectories.

The session store accumulates multiple months: each `/upload` derives its statement month directly from the PDF (no user-supplied month/year) and replaces only that month's rows in the store, leaving other previously uploaded months intact.

Key constraint: The app currently drops `Interest Credit` and `Misc CR-Debit (Cashback)` rows during processing — this must be removed before production deployment.

## Architecture

The system is organized into three layers:

### 1. **API Layer** (`main.py`)
- FastAPI endpoint wrapper exposing 5 endpoints: `/upload`, `/summary`, `/heatmap`, `/candlestick`, `/categories`
- In-memory session store (`dict[str, pd.DataFrame]`) keyed by `session_id` for multi-user support
- Handles file uploads (saves to temp, processes, cleans up)
- Converts pandas Period indices to strings for JSON serialization
- `/upload` takes only `file` + `session_id` (no month/year form fields) — the month
  is derived from the PDF via `extract_statement_period()`. The session store is only
  updated after `process_statement()` succeeds, so a failed parse leaves prior data
  untouched. `ValueError`s from period extraction / ambiguous-month validation map to
  HTTP 422 with a human-friendly `detail`; anything else is a 500.

### 2. **Data Pipeline** (`process_statement.py`)
Two-phase processing of PDF statements. `process_statement(file_path)` takes only a
file path — it calls `extract_statement_period(file_path)` first to derive
`(month, year)` from the PDF's own `Period: DD Mon YYYY to DD Mon YYYY` line (via
PyPDF2, already a dependency — no new library added), using the period's END date.
Raises `ValueError("Could not extract statement period from PDF")` if that line
isn't found — there is no filename or today's-date fallback.

**Phase 1: PDF → Raw DataFrame**
- Uses Camelot to extract transaction tables from PDFs (OCR via Ghostscript, 'stream' flavor)
- Cleans raw table structure (finds header row, flattens multi-line transactions)
- Creates transaction IDs for grouping related rows (some transactions span multiple lines)
- Outputs: date, payment_mode, amount, balance, extra_info

**Phase 2: Feature Engineering & Cleaning**
- Parses transaction dates (handles off-by-a-few-days entries for debit card transactions).
  The generic date resolution rolls a transaction back to the PRIOR year when its month
  number exceeds the statement's ending month number (e.g. a `28 Dec` row on a statement
  ending in January resolves to December of the prior year) — mirrors the rollback
  pattern already used by the DR-Debit-specific cleanup.
- After `statement_month` is assigned, asserts exactly one unique value across all rows;
  raises `ValueError("Transactions did not resolve to a single statement month")` otherwise.
- Extracts merchant names from payment-mode-specific extra_info formats:
  - **PAYNOW-FAST**: PIB (peer-to-peer out), MBK (merchant), PAYNOW OTHR (peer-in), or unparseable names
  - **Misc DR-Debit**: Extracts from `DD MON | MERCHANT SG` format; resolves year using month logic
  - **NETS Debit-Consumer**: Strips trailing merchant IDs
- Creates derived features: `is_outgoing`, `is_allowance` (amounts from "wei keen"), `month`, `week`, `weekday`, `category`
- **Issue**: Hardcoded allowance detection (`wei keen` merchant, ≥ $100) is not flexible for production

### 3. **Analytics Layer** (`analytics.py`)
Produces both data (for API) and charts (for notebooks):
- `get_monthly_summary()` / `plot_monthly_summary()` — nett cashflow per month (allowance in, reimbursements, outgoing)
- `get_weekly_heatmap()` / `plot_weekly_heatmap()` — net spend by week × weekday
- `get_candlestick()` / `plot_candlestick()` — daily OHLC balance data per month
- `get_categories_spending()` — transaction count and total per category for a given month, then collapsed via `BUCKET_MAP` into 4 UI buckets: `entertainment`→`leisure` (rename), `drinks`→`drinks`, `food`→`food`, `groceries`+`transport`→`necessities` (merged: amount and count summed). Categories not in `BUCKET_MAP` (retail, fintech, cash, miscellaneous, transfer_in/out, balance, uncategorised) are dropped, so the 4 buckets don't reconcile to total outgoing spend (by design)

### 4. **Categorization** (`categories.py`)
Pattern-matching system that maps merchant names to spending categories:
- Built at import time: keyword → category (fast lookup)
- Special case: "SP" prefix patterns → food (SP6, SP12A, etc.)
- **PayNow fallback logic** (when no keyword match):
  - PAYNOW OTHR → transfer_in (always incoming)
  - PIB / MBK → transfer_out (outgoing, no merchant found)
  - Unknown direction → fallback to amount sign
- 9 categories: food, drinks, groceries, transport, entertainment, retail, fintech, cash, miscellaneous (plus transfer_in/out, balance, uncategorised)

## Development

### Run the FastAPI server
```bash
python -m uvicorn main:app --reload
```
Server starts at `http://localhost:8000`. Swagger UI at `/docs`.

### Process a single statement (CLI)
```python
from process_statement import process_statement

df = process_statement("data/jan2026.pdf")  # month/year derived from the PDF itself
print(df.head())
```

### Test categorization
```python
from categories import categorise_merchant
row = {"merchant": "MCDONALD", "payment_mode": "PAYNOW-FAST", "is_outgoing": True, "paynow_mode": None}
print(categorise_merchant(row))  # → "food"
```

### Check analytics functions
All analytics functions operate on the full DataFrame (not session-specific). Example:
```python
from analytics import get_monthly_summary, get_weekly_heatmap
summary = get_monthly_summary(df)
heatmap = get_weekly_heatmap(df, "2026-01")
```

## Key Data Structures

### Main DataFrame (indexed by `transaction_date`)
- `date_raw`: original date string from statement
- `payment_mode`: e.g., "PAYNOW-FAST", "BALANCE B/F", "NETS Debit-Consumer"
- `amount_$`: signed amount (negative = outgoing)
- `balance_$`: account balance after transaction
- `merchant`: extracted name (after mode-specific parsing)
- `remark`: extra details (PayNow transfers, system IDs stripped)
- `paynow_mode`: PIB, MBK, PAYNOW OTHR, or null
- `is_outgoing`: boolean
- `is_allowance`: boolean (hardcoded: wei keen + ≥ $100)
- `statement_month`: pandas Period (used for nett cashflow calculations)
- `month`, `week`, `weekday`: categorical features
- `category`: spending category (from `categories.py`)

## Important Context

### Data Cleaning Caveats
1. **Phase 2 drops two row types** (line 247-253 in `process_statement.py`):
   - `Misc CR-Debit Card` (cashback)
   - `Interest Credit`
   - **Must be removed before production** — these are legitimate financial events

2. **Allowance hardcoding** (line 283-286):
   - Only detects transfers from "wei keen" merchant with amount ≥ $100
   - Needs parameterization or ML for production

3. **PayNow merchant parsing edge cases**:
   - System IDs (15+ alphanumeric chars) are stripped as remarks
   - "OTHR" prefix and boilerplate patterns are removed
   - Unparseable PayNow entries fall back to direction-based categorization

### Pandas/NumPy Version Pinning
Versions are pinned in `requirements.txt` due to prior Railway deployment issues:
- `pandas==2.3.3`
- `numpy==2.3.4`

The comment in `process_statement.py` (line 267) notes pandas behaves differently on Linux (Railway) vs. Windows/Mac — verify before upgrading.

### Deployment Notes
- Ghostscript required for Camelot's OCR (configured in `nixpacks.toml` for Railway)
- CORS is open ("*") during development — lock down to frontend domain in production
- Session store is in-memory — resets on app restart; use database (Redis/PostgreSQL) for persistence
- PDF table extraction (Camelot) can be slow for large statements; consider async processing or chunking

### Future Work
From `docs/todo.txt`: app aims to add AI-assisted personalization (agents or NLP) to distinguish merchants vs. user names and enable custom spending categories (e.g., "Pool" vs. generic "Entertainment").

## File Structure

```
├── main.py                      # FastAPI app, endpoints, session store
├── process_statement.py         # Two-phase PDF → DataFrame pipeline
├── analytics.py                 # Data aggregation & charting (get_*/plot_*)
├── categories.py                # Merchant → category mapping
├── requirements.txt             # Dependencies (pinned versions)
├── data/                        # Input PDFs (month_year.pdf naming)
├── tables/                      # Extracted CSV tables per statement (auto-generated)
├── docs/                        # Notes and documentation
├── deprecated_notebooks/        # Historical Jupyter notebooks (consolidated into .py modules)
└── test.ipynb                   # Manual testing / exploration notebook
```
