"""
analytics.py
============
Data preparation and charting functions for UOB eStatement insights.

Each function comes in two parts:
  - get_*()   → returns a clean DataFrame/dict (for API layer)
  - plot_*()  → returns a matplotlib Figure (for notebook / base64 encoding)

Usage
-----
    from analytics import get_weekly_heatmap, plot_weekly_heatmap
    from analytics import get_monthly_summary, plot_monthly_summary
    from analytics import get_candlestick, plot_candlestick
"""

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ══════════════════════════════════════════════════════════════════════════════
# 1. WEEKLY SPEND HEATMAP
#    Pure daily spending (excludes allowance), broken down by week × weekday.
# ══════════════════════════════════════════════════════════════════════════════

def get_weekly_heatmap(df: pd.DataFrame, month: str) -> pd.DataFrame:
    """
    Returns a (weeks × weekdays) DataFrame of net spend for a given month.

    Parameters
    ----------
    df    : full processed DataFrame from process_statement()
    month : period string, e.g. "2026-01"

    Returns
    -------
    pd.DataFrame  — rows = week periods, columns = weekday names, values = net spend ($)
    """
    month_df = df[
        (df["month"] == month) &
        ~(df["is_allowance"]) &
        (df["payment_mode"] != "BALANCE B/F")
    ].copy()

    pivot = (
        month_df.groupby(["week", "weekday"])["amount_$"]
        .sum()
        .unstack("weekday")
        .reindex(columns=WEEKDAY_ORDER)
        .fillna(0)
    )

    return pivot


def plot_weekly_heatmap(df: pd.DataFrame, month: str) -> plt.Figure:
    """
    Plots a Purples_r heatmap of net daily spend for a given month.

    Parameters
    ----------
    df    : full processed DataFrame from process_statement()
    month : period string, e.g. "2026-01"

    Returns
    -------
    matplotlib Figure
    """
    pivot = get_weekly_heatmap(df, month)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(
        pivot,
        cmap="Purples_r",
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        cbar_kws={"label": "Net Spend ($)"},
        ax=ax
    )

    ax.set_title(f"Weekly Spend Heatmap — {month}", fontsize=14, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Week")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 2. NETT CASHFLOW PER MONTH TABLE
#    Allowance in, reimbursements in, outgoing out → nett cashflow per month.
# ══════════════════════════════════════════════════════════════════════════════

def get_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a per-statement-month summary of cashflow components.

    Columns
    -------
    allowance       : total allowance received (from dad)
    reimbursements  : transfer_in transactions that are not allowance
    outgoing        : total money out (negative values summed, returned as negative)
    nett_cashflow   : allowance + reimbursements + outgoing (positive = saved)

    Returns
    -------
    pd.DataFrame indexed by statement_month
    """
    txns = df[df["payment_mode"] != "BALANCE B/F"] # exclude Balance rows

    summary = txns.groupby("statement_month").apply(
        lambda g: pd.Series({
            "allowance": g[g["is_allowance"]]["amount_$"].sum(),
            "reimbursements": g[
                (g["category"] == "transfer_in") & ~g["is_allowance"]
            ]["amount_$"].sum(),
            "outgoing": g[g["is_outgoing"]]["amount_$"].sum(),
            "nett_cashflow": g["amount_$"].sum(),
        })
    )

    return summary


def plot_monthly_summary(df: pd.DataFrame) -> plt.Figure:
    """
    Plots a grouped bar chart of allowance, reimbursements, outgoing and
    nett cashflow per statement month.

    Returns
    -------
    matplotlib Figure
    """
    summary = get_monthly_summary(df)

    # convert index to strings for clean x-axis labels
    summary.index = summary.index.astype(str)

    x = np.arange(len(summary))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(x - width * 1.5, summary["allowance"],       width, label="Allowance",      color="steelblue",  alpha=0.85)
    ax.bar(x - width * 0.5, summary["reimbursements"],  width, label="Reimbursements", color="seagreen",   alpha=0.85)
    ax.bar(x + width * 0.5, summary["outgoing"].abs(),  width, label="Outgoing",       color="tomato",     alpha=0.85)
    ax.bar(x + width * 1.5, summary["nett_cashflow"],   width, label="Nett Cashflow",  color="goldenrod",  alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=45, ha="right")
    ax.set_ylabel("Amount ($)")
    ax.set_title("Monthly Cashflow Summary", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.axhline(0, color="black", linewidth=0.8)

    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 3. PER-MONTH CANDLESTICK PLOT
#    One subplot per statement month. Green = balance up vs prev day,
#    red = balance down. Grey dash = no-transaction day.
# ══════════════════════════════════════════════════════════════════════════════

def get_candlestick(df: pd.DataFrame, month: str) -> pd.DataFrame:
    """
    Returns a daily OHLC DataFrame for a given statement month,
    with open = previous day's close so colour reflects day-over-day change.

    Columns: open, high, low, close, has_transactions

    Parameters
    ----------
    df    : full processed DataFrame from process_statement()
    month : period string, e.g. "2025-11"

    Returns
    -------
    pd.DataFrame indexed by date
    """
    month_df = df[df["statement_month"] == month].sort_index()

    opening_balance = month_df[
        month_df["payment_mode"] == "BALANCE B/F"
    ]["balance_$"].iloc[0]

    # re-calculate the Balance column according to the actual transaction dates instead of UOB's processing order (DR Debit transactions are lagged)
    txns = month_df[month_df["payment_mode"] != "BALANCE B/F"]["amount_$"]
    running_balance = opening_balance + txns.cumsum()

    daily = (
        running_balance
        .groupby(running_balance.index.date)
        .agg(high="max", low="min", close="last")
    )
    daily.index = pd.to_datetime(daily.index)

    # fill all calendar days so no-transaction days appear as grey dashes
    all_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(all_days).ffill()

    # flag which days actually had transactions
    active_days = pd.to_datetime(list(running_balance.index.date))
    daily["has_transactions"] = daily.index.isin(active_days)

    # open = previous day's close (reflects day-over-day change correctly)
    daily["open"] = daily["close"].shift(1)
    daily.loc[daily.index[0], "open"] = opening_balance

    # include open in high/low so days that start at peak are correctly represented
    daily["high"] = daily[["high", "open"]].max(axis=1)
    daily["low"]  = daily[["low",  "open"]].min(axis=1)

    # for no-transaction days, flatten high/low to close (they're just grey dashes anyway)
    daily.loc[~daily["has_transactions"], "high"] = daily.loc[~daily["has_transactions"], "close"]
    daily.loc[~daily["has_transactions"], "low"]  = daily.loc[~daily["has_transactions"], "close"]

    return daily


def plot_candlestick(df: pd.DataFrame, months=None) -> plt.Figure:
    """
    Plots one candlestick subplot per statement month.

    Parameters
    ----------
    df : full processed DataFrame from process_statement()
    months : list of period strings to plot, e.g. ["2025-08", "2025-09"]
             If None, plots all statement_months in df.

    Returns
    -------
    matplotlib Figure
    """
    if months is None:
        months_to_plot = sorted(df["statement_month"].unique())
    else:
        months_to_plot = sorted([pd.Period(m, "M") for m in months])

    n = len(months_to_plot)

    fig, axes = plt.subplots(n, 1, figsize=(12, 5 * n), sharex=False)
    if n == 1: 
        axes = [axes]

    for ax, month in zip(axes, months_to_plot):
        daily = get_candlestick(df, month)

        for date, row in daily.iterrows():
            x = mdates.date2num(date)

            if not row["has_transactions"]:
                ax.plot(
                    [x - 0.3, x + 0.3], [row["close"], row["close"]],
                    color="lightgrey", linewidth=1
                )
                continue

            is_up = row["close"] >= row["open"]
            color = "seagreen" if is_up else "tomato"

            # candle body
            body_bottom = min(row["open"], row["close"])
            body_height = abs(row["close"] - row["open"])
            rect = mpatches.Rectangle(
                (x - 0.3, body_bottom),
                width=0.6,
                height=max(body_height, 1),
                color=color,
                alpha=0.8
            )
            ax.add_patch(rect)

            # wick
            ax.plot(
                [x, x], [row["low"], row["high"]],
                color=color, linewidth=1, alpha=0.6
            )

        ax.set_xlim(
            mdates.date2num(daily.index.min()) - 1,
            mdates.date2num(daily.index.max()) + 1
        )
        ax.set_ylim(daily["low"].min() * 0.995, daily["high"].max() * 1.005)
        ax.set_title(str(month), fontsize=12)
        ax.set_ylabel("Balance ($)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator())
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.2)

    up_patch   = mpatches.Patch(color="seagreen", label="Balance went up")
    down_patch = mpatches.Patch(color="tomato",   label="Balance went down")
    fig.legend(handles=[up_patch, down_patch], loc="upper right")

    fig.suptitle("Daily Balance Candlestick", fontsize=14, y=1.01)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 4. SPENDING BY CATEGORY
# ══════════════════════════════════════════════════════════════════════════════
#: maps the 9 raw categories down to the 4 spending buckets the UI shows.
#: categories absent from this map (transfer_in/out, balance, uncategorised,
#: retail, fintech, cash, miscellaneous) are dropped from the response.
BUCKET_MAP = {
    "entertainment": "leisure",
    "drinks": "drinks",
    "food": "food",
    "groceries": "necessities",
    "transport": "necessities",
}


def get_categories_spending(df: pd.DataFrame, month: str) -> dict:
    """
    Returns spending amount and transaction count per bucket for a given month.

    Excludes BALANCE B/F rows. Amounts are summed as-is (negative = outgoing).
    Raw categories are collapsed via BUCKET_MAP into 4 buckets
    (leisure/drinks/food/necessities); anything not in BUCKET_MAP is dropped.

    Parameters
    ----------
    df    : full processed DataFrame from process_statement()
    month : period string, e.g. "2026-01"

    Returns
    -------
    dict — { "food": {"amount": -842.50, "count": 165}, ... }
    """
    month_df = df[
        (df["statement_month"] == pd.Period(month, "M")) &
        (df["payment_mode"] != "BALANCE B/F")
    ]

    result = (
        month_df.groupby("category")["amount_$"]
        .agg(amount="sum", count="count")
    )

    # these 4 buckets intentionally don't reconcile to total outgoing spend
    # (by design, per approved scope) — several raw categories are dropped.
    result["bucket"] = result.index.map(BUCKET_MAP)
    bucketed = result.dropna(subset=["bucket"]).groupby("bucket").sum()

    # contract requires all 4 buckets present every call, zeroed if unused that month
    bucketed = bucketed.reindex(sorted(set(BUCKET_MAP.values())), fill_value=0)

    return bucketed.to_dict(orient="index")