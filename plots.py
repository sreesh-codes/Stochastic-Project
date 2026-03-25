"""Visualisation functions for the Black-Scholes Monte Carlo project."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.option_pricer import mc_call_price
from src.volatility import rolling_volatility_from_prices


def plot_gbm_paths(
    paths: np.ndarray,
    K: float,
    T: float,
    ticker: str,
    save_path: str,
) -> None:
    """Plot 50 sample GBM paths with the strike price overlaid.

    Args:
        paths: Array of shape ``(n_paths, n_steps + 1)`` from
            :func:`simulate_gbm`.
        K: Strike price.
        T: Time to maturity in years.
        ticker: Stock ticker symbol (used in the title).
        save_path: File path to save the figure.
    """
    n_paths, n_cols = paths.shape
    time_grid = np.linspace(0, T, n_cols)

    fig, ax = plt.subplots(figsize=(12, 5))
    for i in range(min(50, n_paths)):
        ax.plot(time_grid, paths[i], linewidth=0.6, alpha=0.5)

    ax.axhline(K, color="red", linestyle="--", linewidth=1.5,
               label=f"Strike K = ${K:.2f}")
    ax.set_title(f"GBM Simulated Price Paths — {ticker}")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Stock Price ($)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {save_path}")


def plot_payoff_distribution(
    terminal_prices: np.ndarray,
    K: float,
    save_path: str,
) -> None:
    """Plot a histogram of terminal stock prices coloured by moneyness.

    Bars are coloured blue for in-the-money (``S_T > K``) and red for
    out-of-the-money (``S_T <= K``).

    Args:
        terminal_prices: 1-D array of terminal prices from GBM paths.
        K: Strike price.
        save_path: File path to save the figure.
    """
    itm = terminal_prices[terminal_prices > K]
    otm = terminal_prices[terminal_prices <= K]

    bins = np.linspace(terminal_prices.min(), terminal_prices.max(), 80)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.hist(itm, bins=bins, color="steelblue", alpha=0.75, label="ITM  (S_T > K)")
    ax.hist(otm, bins=bins, color="indianred", alpha=0.75, label="OTM  (S_T ≤ K)")
    ax.axvline(K, color="black", linestyle="--", linewidth=1.5,
               label=f"Strike K = ${K:.2f}")
    ax.set_title("Terminal Price Distribution")
    ax.set_xlabel("Stock Price at Maturity ($)")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {save_path}")


def plot_convergence(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    bs_price: float,
    save_path: str,
) -> None:
    """Show how the MC call price converges to the BS price as N grows.

    Runs :func:`mc_call_price` at
    ``N = [100, 500, 1000, 2000, 5000, 10000, 20000, 50000]`` and
    plots the result against the analytical Black-Scholes price.

    Args:
        S0: Current stock price.
        K: Strike price.
        r: Risk-free interest rate (annualised).
        sigma: Annualised volatility.
        T: Time to maturity in years.
        bs_price: Closed-form Black-Scholes call price.
        save_path: File path to save the figure.
    """
    N_values = [100, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
    mc_prices = []
    mc_errors = []

    for n in N_values:
        result = mc_call_price(S0, K, r, sigma, T, n_paths=n)
        mc_prices.append(result["mc_price"])
        mc_errors.append(result["std_error"])

    mc_prices = np.array(mc_prices)
    mc_errors = np.array(mc_errors)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.errorbar(N_values, mc_prices, yerr=1.96 * mc_errors,
                fmt="o-", color="steelblue", capsize=4,
                label="MC Price ± 95% CI")
    ax.axhline(bs_price, color="red", linestyle="--", linewidth=1.5,
               label=f"BS Price = ${bs_price:.4f}")
    ax.set_xscale("log")
    ax.set_title("Monte Carlo Convergence to Black-Scholes Price")
    ax.set_xlabel("Number of Paths (N)")
    ax.set_ylabel("Call Price ($)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {save_path}")


def plot_rolling_volatility(
    prices: pd.Series,
    ticker: str,
    save_path: str,
    window: int = 30,
) -> None:
    """Plot rolling annualised volatility over time.

    Args:
        prices: Daily closing prices with a DatetimeIndex.
        ticker: Stock ticker symbol (used in the title).
        save_path: File path to save the figure.
        window: Rolling window in trading days. Defaults to 30.
    """
    roll_vol = rolling_volatility_from_prices(prices, window=window)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(roll_vol.index, roll_vol.values, color="steelblue", linewidth=1)
    ax.fill_between(roll_vol.index, roll_vol.values, alpha=0.15, color="steelblue")
    ax.set_title(f"{window}-Day Rolling Annualised Volatility — {ticker}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualised Volatility")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {save_path}")
