"""
process_statement.py
====================
Consolidates create_csv_auto.ipynb (Phase 1) and apr2025_to_jan2026.ipynb (Phase 2).

Usage
-----
    from process_statement import process_statement

    df = process_statement("data/jan2026.pdf")
"""

import warnings
warnings.filterwarnings('ignore')

import glob
import os
import re
from datetime import datetime

import camelot
import numpy as np
import pandas as pd
from PyPDF2 import PdfReader
from categories import categorise_series # categories.py

# ══════════════════════════════════════════════════════════════════════════════
# PDF PERIOD EXTRACTION — derives the statement month/year from the PDF itself
# ══════════════════════════════════════════════════════════════════════════════

_PERIOD_RE = re.compile(
    r"Period:\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\s+to\s+(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})"
)


def extract_statement_period(file_path: str) -> tuple[str, int]:
    """
    Reads the "Period: DD Mon YYYY to DD Mon YYYY" line off the first page of a
    UOB eStatement PDF and returns the (month, year) the statement ENDS in,
    e.g. ("jan", 2026). Raises ValueError if the line can't be found/parsed —
    there is no filename or today's-date fallback.
    """
    try:
        text = PdfReader(file_path).pages[0].extract_text()
        match = _PERIOD_RE.search(text or "")
        if not match:
            raise ValueError("period line not found")
        end_date = datetime.strptime(match.group(2), "%d %b %Y")
        return end_date.strftime("%b").lower(), end_date.year
    except Exception:
        # normalize every failure mode (corrupt PDF, no pages, missing/invalid
        # period line) to the one message main.py matches for a friendly 422
        raise ValueError("Could not extract statement period from PDF")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — PDF → raw collapsed DataFrame
# ══════════════════════════════════════════════════════════════════════════════

def pdf_to_csv(month, year, file_path=None):
    print("Converting PDF to CSV...")

    try:
        month = month.lower()
        resolved_path = file_path if file_path else f"data/{month}{year}.pdf"

        total_pages = len(PdfReader(resolved_path).pages)
        pages = ",".join(str(i) for i in range(1, total_pages + 1))

        tables = camelot.read_pdf(resolved_path, pages=pages, flavor='stream')

        valid_tables = [
            t for t in tables
            if "Date" in t.df.values and "Balance" in t.df.values
        ]

        if not valid_tables:
            raise ValueError("No valid transaction tables found")

        folder = f"tables/{month}_{year}"
        os.makedirs(folder, exist_ok=True)
        # clear any stale CSVs from a prior upload of this same month — a
        # replacement statement with fewer tables must not retain old rows
        for stale in glob.glob(f"{folder}/*.csv"):
            os.remove(stale)

        for i, table in enumerate(valid_tables):
            table.df.to_csv(f"{folder}/{month}_{year}-table-{i+1}.csv", index=False)

        return f"Successfully created {len(valid_tables)} tables."

    except Exception as e:
        print(f"Failed: {e}\n")


def clean_table(df):
    df = df.copy()

    required = {"Date", "Description", "Withdrawals", "Deposits", "Balance"}
    header_idx = next(
        (i for i, row in df.iterrows() if required.issubset(set(row.values))),
        None
    )
    if header_idx is None:
        raise ValueError(f"Header row not found. Columns seen: {df.head()}")

    df.columns = df.iloc[header_idx]
    df = df.iloc[header_idx + 2:].reset_index(drop=True)

    return df


def assign_transaction_ids(df):
    if "Date" not in df.columns:
        raise ValueError(f"'Date' column missing. Columns are: {df.columns}")

    df = df.copy()
    df["transaction_id"] = (~df["Date"].isna()) & (df["Date"] != "")
    df["transaction_id"] = df["transaction_id"].cumsum() - 1
    return df


def create_transaction_id(df):
    records = []
    for txn, g in df.groupby("transaction_id"):
        header = g[g["Date"].notna() & (g["Date"] != "")].iloc[0]

        date = header["Date"]
        payment_mode = header["Description"]

        withdrawal = pd.to_numeric(str(header["Withdrawals"]).replace(",", ""), errors="coerce")
        deposit = pd.to_numeric(str(header["Deposits"]).replace(",", ""), errors="coerce")
        amount = (deposit if not np.isnan(deposit) else 0) - \
                 (withdrawal if not np.isnan(withdrawal) else 0)

        balance = float(str(header["Balance"]).replace(",", ""))

        extra = " | ".join(
            g.loc[g.index != header.name, "Description"]
            .dropna()
            .astype(str)
        )

        records.append([date, payment_mode, amount, balance, extra])

    return pd.DataFrame(
        records,
        columns=["date", "payment_mode", "amount_$", "balance_$", "extra_info"]
    )


def _phase1(month, year, file_path=None):
    print("Phase 1: Preparing data...")
    
    month = month.lower()

    result = pdf_to_csv(month, year, file_path=file_path)
    if result is None:
      raise FileNotFoundError(f"No existing PDF eStatement for {month} {year}")

    print(result)

    folder = f"tables/{month}_{year}"
    csv_files = sorted(glob.glob(f"{folder}/*.csv"))

    all_dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        df = clean_table(df)
        df = assign_transaction_ids(df)
        collapsed = create_transaction_id(df)
        all_dfs.append(collapsed)

    month_df = pd.concat(all_dfs, ignore_index=True)
    month_df["month"] = f"{month}{year}"
    return month_df


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — cleaning + feature engineering
# ══════════════════════════════════════════════════════════════════════════════

def clean_paynow_extra_info(series: pd.Series) -> pd.DataFrame:
    parts = series.str.split(r'\s*\|\s*', n=2, expand=True).reindex(columns=[0, 1, 2])

    is_pib         = parts[0].str.match(r'^PIB\S*$', na=False)
    is_paynow_othr = parts[0].str.match(r'^PAYNOW OTHR$', na=False)
    is_prefixed    = is_pib | is_paynow_othr
    is_mbk         = parts[1].str.match(r'^MBK\d+$', na=False) & ~is_prefixed

    paynow_mode = np.where(is_pib, "PIB",
                  np.where(is_paynow_othr, "PAYNOW OTHR",
                  np.where(is_mbk, "MBK",
                           None)))

    name = np.where(is_prefixed, parts[1],
           np.where(is_mbk, parts[0],
                    np.nan))

    remark = np.where(is_prefixed, parts[2], np.nan)

    result = pd.DataFrame({"merchant": name, "remark": remark, "paynow_mode": paynow_mode}, index=series.index)
    result["merchant"] = result["merchant"].str.strip().str.upper()
    result["remark"] = result["remark"].str.strip()

    result["remark"] = result["remark"].str.replace(r'^OTHR\s+', '', regex=True).str.strip()

    boilerplate = r'OTHR|PayNow\s+[Tt]ransfer|Transfer\s+-\s+Mobile'
    result["remark"] = result["remark"].where(
        ~result["remark"].str.fullmatch(boilerplate, na=False)
    )

    is_system_id = result["remark"].str.fullmatch(r'[A-Za-z0-9]{15,}', na=False)
    result.loc[is_system_id, "remark"] = np.nan

    result["remark"] = result["remark"].replace("", np.nan)

    return result


def clean_dr_debit_extra_info(series: pd.Series, month_series: pd.Series) -> pd.DataFrame:
    parts = (
        series
        .str.split("|", n=1, expand=True, regex=False)
        .set_axis(["dateString", "merchant"], axis=1)
        .apply(lambda col: col.str.strip())
    )

    date_stub = parts["dateString"].str[:6]

    stmt_month = pd.to_datetime(month_series, format="%b%Y")
    txn_month = pd.to_datetime(date_stub, format="%d %b", errors="coerce").dt.month
    year = stmt_month.dt.year.where(txn_month <= stmt_month.dt.month, stmt_month.dt.year - 1)
    actual_date = pd.to_datetime(date_stub + " " + year.astype(str), format="%d %b %Y", errors="coerce")

    cleaned_merchant = parts["merchant"].str.replace(
        r"\s*(SINGAPORE\s*)?SG\s*$", "", case=False, regex=True
    ).str.strip()

    return pd.DataFrame({"actual_date": actual_date, "merchant": cleaned_merchant})


def clean_nets_debit_extra_info(series: pd.Series) -> pd.DataFrame:
    parts = (
        series
        .str.split("|", n=1, expand=True, regex=False)
    )

    merchant = parts.loc[:, 0].str.strip()

    cleaned_merchant = merchant.str.replace(
        r"\d+$",
        "",
        regex=True
    )

    return pd.DataFrame({"merchant": cleaned_merchant})


def _phase2(df: pd.DataFrame) -> pd.DataFrame:
    print("Phase 2: Feature Engineering...")

    df = df.rename(columns={
        "date": "date_raw",
        "extra_info": "extra_info_raw"
    })

    # Resolve each transaction's year against the statement's ending month —
    # a date like "28 Dec" on a statement ending in January belongs to the
    # PRIOR year, not the statement year (mirrors clean_dr_debit_extra_info's rollback).
    stmt_month = pd.to_datetime(df["month"], format="%b%Y")
    txn_month = pd.to_datetime(df["date_raw"], format="%d %b", errors="coerce").dt.month
    txn_year = stmt_month.dt.year.where(txn_month <= stmt_month.dt.month, stmt_month.dt.year - 1)
    df["date"] = pd.to_datetime(
        df["date_raw"] + " " + txn_year.astype(str),
        format="%d %b %Y"
    )

    # Label BALANCE B/F extra_info
    mask = df["payment_mode"] == "BALANCE B/F"
    df.loc[mask, "extra_info_raw"] = (
        df.loc[mask, "extra_info_raw"].fillna("Month-Start Balance")
    )

    # Drop Cashback and Interest rows (REMOVE THIS SECTION IN PRODUCTION)
    rows_to_separate = (
        (df["payment_mode"] == "Misc CR-Debit Card") |
        (df["payment_mode"] == "Interest Credit")
    )
    print(f"Dropped {len(df[rows_to_separate])} rows (Misc CR-Debit or Interest Credit).")
    df = df[~rows_to_separate]
    df = df.sort_index()

    # Payment-mode masks
    paynow_mask     = df["payment_mode"] == "PAYNOW-FAST"
    dr_debit_mask   = df["payment_mode"] == "Misc DR-Debit Card"
    nets_debit_mask = df["payment_mode"] == "NETS Debit-Consumer"

    # Initialise new columns
    df["merchant"]    = np.nan
    df["remark"]      = np.nan
    df["paynow_mode"] = np.nan
    df["actual_date"] = pd.NaT

    # Clean extra_info per payment mode (BEFORE ClaudeAI change to suit Railway - claimed that pandas on Linux runs differently from pandas on Windows/Mac, Railway uses Linux.)
    df.loc[paynow_mask, ["merchant", "remark", "paynow_mode"]] = clean_paynow_extra_info(df.loc[paynow_mask, "extra_info_raw"])
    df.loc[dr_debit_mask, ["actual_date", "merchant"]] = clean_dr_debit_extra_info(df.loc[dr_debit_mask, "extra_info_raw"], df.loc[dr_debit_mask, "month"])
    df.loc[nets_debit_mask, "merchant"] = clean_nets_debit_extra_info(df.loc[nets_debit_mask, "extra_info_raw"])
    df.loc[df["payment_mode"] == "BALANCE B/F", "merchant"] = "UOB"

    # Resolve transaction_date
    df["transaction_date"] = df["actual_date"].combine_first(df["date"])
    df = df.set_index("transaction_date")
    df = df.sort_index()
    df["statement_month"] = pd.to_datetime(df["month"], format="%b%Y").dt.to_period("M") # for calculating nett spend (Balance start - Balance end), resolves the month-rollback issue for DR-Debit transactions who are processed 3-4d later

    if df["statement_month"].nunique() != 1:
        raise ValueError("Transactions did not resolve to a single statement month")

    df = df.drop(columns=["date_raw", "date", "actual_date", "month", "extra_info_raw"])

    # Derived features
    df["is_outgoing"] = (df["amount_$"] < 0)

    df["is_allowance"] = (
        (df["merchant"].str.contains("wei keen", regex=False, case=False)) &
        (df["amount_$"] >= 100)
    )

    df["month"]   = df.index.to_period("M")
    df["week"]    = df.index.to_period("W")
    df["weekday"] = df.index.day_name()

    df["category"] = categorise_series(df)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Public entry point
# ══════════════════════════════════════════════════════════════════════════════

def process_statement(file_path: str) -> pd.DataFrame:
    """
    Full pipeline: PDF eStatement → cleaned, feature-engineered DataFrame.

    The statement month/year is derived from the PDF itself (see
    extract_statement_period) — uploads are always exactly one PDF.

    Parameters
    ----------
    file_path : str — path to the PDF file

    Returns
    -------
    pd.DataFrame indexed by transaction_date
    """
    month, year = extract_statement_period(file_path)

    raw_df = _phase1(month, year, file_path=file_path)
    final_df = _phase2(raw_df)

    print(f"Successfully created DataFrame for {month} {year} eStatement.")
    return final_df