"""Volatility estimation from price and log-return data."""

import numpy as np
import pandas as pd


def historical_volatility(log_returns: pd.Series, trading_days: int = 252) -> float:
    """Calculate annualised historical volatility from log-returns.

    Args:
        log_returns: Series of daily log-returns.
        trading_days: Number of trading days per year. Defaults to 252.

    Returns:
        Annualised volatility (sigma).
    """
    daily_vol = log_returns.std()
    annualized_vol = daily_vol * np.sqrt(trading_days)
    return float(annualized_vol)


def rolling_volatility(
    log_returns: pd.Series, window: int = 30, trading_days: int = 252
) -> pd.Series:
    """Compute rolling annualised volatility from log-returns.

    Args:
        log_returns: Series of daily log-returns.
        window: Rolling window size in trading days. Defaults to 30.
        trading_days: Number of trading days per year. Defaults to 252.

    Returns:
        Rolling annualised volatility Series (NaN-free).
    """
    rolling_vol = log_returns.rolling(window=window).std() * np.sqrt(trading_days)
    return rolling_vol.dropna()


def estimate_volatility(prices: pd.Series) -> float:
    """Estimate annualised volatility from a price series.

    Computes daily log-returns as ``log(P_t / P_{t-1})``, takes the
    standard deviation, and annualises by multiplying by ``sqrt(252)``.

    Args:
        prices: Series of daily closing prices with a DatetimeIndex.

    Returns:
        Annualised volatility (sigma) as a float.
    """
    log_returns = np.log(prices / prices.shift(1)).dropna()
    daily_std = log_returns.std()
    annualised_vol = daily_std * np.sqrt(252)

    print("Volatility Estimation")
    print(f"  Number of returns : {len(log_returns)}")
    print(f"  Daily std dev     : {daily_std:.6f}")
    print(f"  Annualised vol    : {annualised_vol:.6f} ({annualised_vol * 100:.2f}%)")

    return float(annualised_vol)


def rolling_volatility_from_prices(prices: pd.Series, window: int = 30) -> pd.Series:
    """Compute rolling annualised volatility from a price series.

    Args:
        prices: Series of daily closing prices with a DatetimeIndex.
        window: Rolling window size in trading days. Defaults to 30.

    Returns:
        Rolling annualised volatility Series (NaN-free).
    """
    log_returns = np.log(prices / prices.shift(1)).dropna()
    rolling_vol = log_returns.rolling(window=window).std() * np.sqrt(252)
    return rolling_vol.dropna()
