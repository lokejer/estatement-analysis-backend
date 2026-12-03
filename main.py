"""
main.py
=======
FastAPI skeleton for the UOB eStatement Analysis app.

Run locally:
    python -m uvicorn main:app --reload

Endpoints
---------
POST /upload                         → upload + process a PDF eStatement
GET  /summary                        → nett cashflow per month
GET  /heatmap?month=2026-01          → weekly spend heatmap data
GET  /candlestick?months=2025-11     → OHLC candlestick data (comma-separated months)
"""

import os
import shutil
import tempfile
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from analytics import get_candlestick, get_monthly_summary, get_weekly_heatmap, get_categories_spending
from process_statement import process_statement

PERIOD_EXTRACTION_ERROR = (
    "Couldn't read the statement period from this PDF. "
    "Please check it's a valid UOB eStatement."
)
AMBIGUOUS_MONTH_ERROR = (
    "This statement's transactions don't resolve to a single month — "
    "it may be corrupted or span multiple periods."
)

app = FastAPI(title="eStatement Analysis API")

# ── CORS ──────────────────────────────────────────────────────────────────────
# Allows your Flutter app (or any client) to call this API.
# During development "*" is fine. Lock this down to your app's domain in prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory store ───────────────────────────────────────────────────────────
# After a PDF is uploaded and processed, the resulting DataFrame is stored here.
# Simple dict keyed by a session_id so multiple users don't overwrite each other.
# For a single-user personal app you can simplify this to just `_store = {}` with
# a fixed key, but the session_id pattern costs nothing and scales better.
_store: dict[str, pd.DataFrame] = {}


# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/upload")
async def upload(
    file: UploadFile = File(...),   # client's uploaded eStatement PDF
    session_id: str = Form(...),    # client-generated ID to retrieve results later
):
    """
    Accepts a UOB eStatement PDF, saves it to a temp file, runs the full
    process_statement() pipeline (which derives the statement month/year from
    the PDF itself), and accumulates the result into the session store.

    Uploading a statement for a month already present in the session replaces
    that month's rows (including its BALANCE B/F row) rather than duplicating
    them. A failed parse leaves any previously stored data untouched.

    The client must send the same session_id in subsequent GET requests
    to retrieve the processed data.
    """
    # camelot needs a real file on disk, not an in-memory stream
    suffix = ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        new_df = process_statement(file_path=tmp_path)
    except ValueError as e:
        msg = str(e)
        if "statement period" in msg:
            raise HTTPException(status_code=422, detail=PERIOD_EXTRACTION_ERROR)
        if "single statement month" in msg:
            raise HTTPException(status_code=422, detail=AMBIGUOUS_MONTH_ERROR)
        raise HTTPException(status_code=500, detail=msg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(tmp_path)  # clean up temp file regardless of success/failure

    derived_month = str(new_df["statement_month"].iloc[0])

    existing = _store.get(session_id)
    if existing is not None:
        existing = existing[existing["statement_month"].astype(str) != derived_month]
        _store[session_id] = pd.concat([existing, new_df])
    else:
        _store[session_id] = new_df

    return {
        "status": "ok",
        "session_id": session_id,
        "rows": len(new_df),
        "month": derived_month,
    }


# ══════════════════════════════════════════════════════════════════════════════
# HELPER — retrieve df or raise 404
# ══════════════════════════════════════════════════════════════════════════════

def _get_df(session_id: str) -> pd.DataFrame:
    df = _store.get(session_id)
    if df is None:
        raise HTTPException(
            status_code=404,
            detail=f"No data found for session_id '{session_id}'. Upload a statement first."
        )
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY — nett cashflow per month
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/summary")
def summary(session_id: str):
    """
    Returns nett cashflow breakdown per statement month.

    Response shape:
    {
        "2025-08": { "allowance": 800, "reimbursements": 42.5, "outgoing": -650, "nett_cashflow": 192.5 },
        "2025-09": { ... },
        ...
    }
    """
    df = _get_df(session_id)
    result = get_monthly_summary(df)

    result.index = result.index.astype(str) # pandas Period index isn't JSON-serialisable — convert to string
    return result.to_dict(orient="index")


# ══════════════════════════════════════════════════════════════════════════════
# HEATMAP — weekly spend heatmap for a given month
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/heatmap")
def heatmap(session_id: str, month: str):
    """
    Returns a week × weekday spend matrix for a given month.

    Query params:
        session_id : your session id
        month      : period string e.g. "2026-01"

    Response shape:
    {
        "2026-01-27/2026-02-02": { "Monday": -45.0, "Tuesday": 0, ... },
        ...
    }
    """
    df = _get_df(session_id)
    pivot = get_weekly_heatmap(df, month)

    # Period index → string for JSON
    pivot.index = pivot.index.astype(str)
    return pivot.to_dict(orient="index")


# ══════════════════════════════════════════════════════════════════════════════
# CANDLESTICK — OHLC data for one or more months
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/candlestick")
def candlestick(session_id: str, months: Optional[str] = None):
    """
    Returns daily OHLC data for the requested months.

    Query params:
        session_id : your session id
        months     : comma-separated period strings e.g. "2025-11,2025-12"
                     If omitted, returns all available months.

    Response shape:
    {
        "2025-11": {
            "2025-11-01": { "open": 7387.3, "high": 7587.3, "low": 7387.3, "close": 7508.15, "has_transactions": true },
            ...
        },
        ...
    }
    """
    df = _get_df(session_id)

    all_months = sorted(df["statement_month"].unique())

    if months:
        requested = [pd.Period(m, "M") for m in months.split(",")]
        # validate requested months exist in the data
        missing = [str(m) for m in requested if m not in all_months]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Months not found in uploaded data: {missing}"
            )
        months_to_fetch = requested
    else:
        months_to_fetch = all_months

    result = {}
    for month in months_to_fetch:
        daily = get_candlestick(df, month)
        daily.index = daily.index.strftime("%Y-%m-%d")  # date → string
        result[str(month)] = daily.to_dict(orient="index")

    return result

# ══════════════════════════════════════════════════════════════════════════════
# CATEGORIES — spending breakdown by category for a given month
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/categories")
def categories(session_id: str, month: str):
    """
    Returns spending amount and transaction count per category for a given month.

    Query params:
        session_id : your session id
        month      : period string e.g. "2026-01"

    Response shape:
    {
        "food":         { "amount": -842.50, "count": 165 },
        "drinks":       { "amount": -490.20, "count": 96  },
        "transfer_in":  { "amount":  199.09, "count": 12  },
        ...
    }
    """
    df = _get_df(session_id)

    try:
        result = get_categories_spending(df, month)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result