"""Data loader module for preprocessing historical stock price data.

This project uses local Kaggle data stored in ``archive/*.csv`` instead of
calling external market-data APIs.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd


def _project_dir() -> str:
    # bs_monte_carlo/src -> bs_monte_carlo
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _archive_dir() -> str:
    return os.path.join(_project_dir(), "archive")


def _normalize_ticker(ticker: str) -> str:
    t = (ticker or "").strip().upper()
    # Allow common Yahoo style tickers like "^NSEI" to degrade gracefully.
    t = t.lstrip("^")
    # Provide friendly alias for this dataset's NIFTY file.
    if t in {"NIFTY 50", "NIFTY50"}:
        return "NIFTY50_all"
    # Strip accidental surrounding quotes.
    t = re.sub(r"^['\"]|['\"]$", "", t)
    return t


@lru_cache(maxsize=1)
def get_available_symbols() -> list[str]:
    """Return ticker symbols supported by the local archive (from filenames)."""
    symbols: list[str] = []
    try:
        for f in os.listdir(_archive_dir()):
            if not f.lower().endswith(".csv"):
                continue
            if f == "stock_metadata.csv":
                continue
            symbols.append(os.path.splitext(f)[0])
    except FileNotFoundError:
        return []

    return sorted(set([s.upper() for s in symbols]))


def _get_archive_csv_path(ticker: str) -> str:
    t = _normalize_ticker(ticker)
    candidates = [t]
    # Handle minor symbol normalization differences between metadata and filenames.
    candidates.append(t.replace("&", ""))
    candidates.append(re.sub(r"[^A-Z0-9-]", "", t))

    for cand in candidates:
        filename = f"{cand}.csv"
        path = os.path.join(_archive_dir(), filename)
        if os.path.exists(path):
            return path

    available = get_available_symbols()
    suggestion = ", ".join(available[:10])
    raise FileNotFoundError(
        f"No archive CSV found for ticker '{ticker}' (looked for: {', '.join(f'{c}.csv' for c in candidates)}). "
        f"Available tickers include: {suggestion}{'...' if len(available) > 10 else ''}"
    )


def fetch_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Load historical prices for a given ticker between two dates.

    The CSV must contain at least a ``Date`` column and a ``Close`` column.
    """
    prices = load_from_csv(_get_archive_csv_path(ticker))
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    sliced = prices.loc[start_dt:end_dt]
    return sliced.to_frame("Close")


def compute_log_returns(prices: pd.DataFrame) -> pd.Series:
    """Compute daily log-returns from a price DataFrame.

    Args:
        prices: DataFrame containing a ``Close`` column.

    Returns:
        Series of daily log-returns (NaN-free).
    """
    log_returns = np.log(prices["Close"] / prices["Close"].shift(1)).dropna()
    return log_returns


def download_stock_data(ticker: str, period: str = "5y") -> pd.Series:
    """Load daily closing prices for a given ticker from the local archive.

    This keeps the original function name used by the rest of the project,
    but it no longer calls any external APIs.
    """
    close = load_from_csv(_get_archive_csv_path(ticker))

    # Optional lookback slicing to roughly mimic common ``period=...`` semantics.
    period = (period or "").strip().lower()
    if period in {"", "max"}:
        return close

    # Supported patterns: ``<int>y`` and ``<int>mo``.
    m = re.match(r"^(\\d+)(y|mo|m)$", period)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit == "y":
            start_dt = close.index.max() - pd.DateOffset(years=n)
        else:  # months
            start_dt = close.index.max() - pd.DateOffset(months=n)
        close = close.loc[start_dt:]

    if close.empty:
        raise RuntimeError(f"Archive data is empty after applying period='{period}' for ticker='{ticker}'.")

    print(f"Loaded {ticker} data from archive")
    print(f"  Date range  : {close.index[0].date()} → {close.index[-1].date()}")
    print(f"  Data points : {len(close)}")
    return close


def load_from_csv(filepath: str) -> pd.Series:
    """Load closing prices from a local CSV file.

    The CSV must contain at least a ``Date`` column and a ``Close`` column.

    Args:
        filepath: Path to the CSV file.

    Returns:
        Cleaned Series of closing prices with a DatetimeIndex.

    Raises:
        FileNotFoundError: If *filepath* does not exist.
        KeyError: If required columns are missing from the CSV.
    """
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df.set_index("Date", inplace=True)
    close = df["Close"].dropna().squeeze()
    close.index = pd.to_datetime(close.index)
    close.name = "Close"

    print(f"Loaded data from {filepath}")
    print(f"  Date range  : {close.index[0].date()} → {close.index[-1].date()}")
    print(f"  Data points : {len(close)}")

    return close
