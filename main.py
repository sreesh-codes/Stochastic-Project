"""Full pipeline for the Black-Scholes Monte Carlo simulation project.

Downloads market data, estimates volatility, prices a European call via
Monte Carlo and the closed-form Black-Scholes formula, generates plots,
and saves a summary.
"""

import os

from src.data_loader import download_stock_data
from src.volatility import estimate_volatility
from src.option_pricer import mc_call_price
from src.black_scholes import bs_call_price, bs_greeks
from src.gbm_simulator import simulate_gbm
from src.plots import (
    plot_gbm_paths,
    plot_payoff_distribution,
    plot_convergence,
    plot_rolling_volatility,
)


def build_summary(params: dict, mc: dict, bs_price: float, greeks: dict) -> str:
    """Build a formatted summary string comparing MC and BS results.

    Args:
        params: Dictionary of input parameters (ticker, S0, K, r, sigma, …).
        mc: Dictionary returned by :func:`mc_call_price`.
        bs_price: Closed-form Black-Scholes call price.
        greeks: Dictionary returned by :func:`bs_greeks`.

    Returns:
        Multi-line formatted summary string.
    """
    abs_err = abs(mc["mc_price"] - bs_price)
    rel_err = abs_err / bs_price * 100 if bs_price != 0 else float("inf")

    lines = []
    lines.append("=" * 60)
    lines.append("   BLACK-SCHOLES  vs  MONTE CARLO  —  EUROPEAN CALL")
    lines.append("=" * 60)
    lines.append("")
    lines.append("  INPUT PARAMETERS")
    lines.append("  " + "-" * 40)
    lines.append(f"  Ticker          : {params['ticker']}")
    lines.append(f"  S0 (spot)       : ${params['S0']:.2f}")
    lines.append(f"  K  (strike)     : ${params['K']:.2f}")
    lines.append(f"  r  (risk-free)  : {params['r']:.2%}")
    lines.append(f"  sigma (vol)     : {params['sigma']:.4f}  ({params['sigma'] * 100:.2f}%)")
    lines.append(f"  T  (maturity)   : {params['T']:.2f} yr")
    lines.append(f"  n_paths         : {params['n_paths']:,}")
    lines.append(f"  n_steps         : {params['n_steps']:,}")
    lines.append("")
    lines.append("  PRICING RESULTS")
    lines.append("  " + "-" * 40)
    lines.append(f"  Monte Carlo price    : ${mc['mc_price']:.4f}")
    lines.append(f"  Black-Scholes price  : ${bs_price:.4f}")
    lines.append(f"  Absolute error       : ${abs_err:.4f}")
    lines.append(f"  Relative error       :  {rel_err:.2f}%")
    lines.append("")
    lines.append(f"  MC Std Error          : ${mc['std_error']:.6f}")
    lines.append(f"  95% CI               : [${mc['ci_lower']:.4f},  ${mc['ci_upper']:.4f}]")
    lines.append("")
    lines.append("  BLACK-SCHOLES GREEKS (CALL)")
    lines.append("  " + "-" * 40)
    lines.append(f"  Delta  : {greeks['delta']:.6f}")
    lines.append(f"  Gamma  : {greeks['gamma']:.6f}")
    lines.append(f"  Vega   : {greeks['vega']:.6f}")
    lines.append(f"  Theta  : {greeks['theta']:.6f}  (per day)")
    lines.append("")
    lines.append("=" * 60)

    return "\n".join(lines)


def main():
    """Run the full Black-Scholes Monte Carlo pipeline."""

    # ── 1. Download data ─────────────────────────────────────────────
    prices = None
    ticker = os.environ.get("TICKER", "RELIANCE")
    print(f"\n>>> Loading 5 years of {ticker} data from archive …")
    try:
        prices = download_stock_data(ticker, period="5y")
    except Exception as e:
        print(f"  [!] Failed to load archive data for {ticker}: {e}")

    # ── 2. Estimate volatility (or fall back to hardcoded values) ────
    if prices is not None:
        print("\n>>> Estimating annualised volatility …")
        sigma = estimate_volatility(prices)
        S0 = float(prices.iloc[-1])
    else:
        print("\n  [WARNING] Archive data unavailable. Using hardcoded parameters.")
        ticker = "HARDCODED"
        S0 = 150.0
        sigma = 0.25

    # ── 3. Set parameters ────────────────────────────────────────────
    K = S0                  # at-the-money
    r = 0.05                # 5 % risk-free rate
    T = 1.0                 # 1-year maturity
    n_paths = 10_000
    n_steps = 252

    params = {
        "ticker": ticker,
        "S0": S0, "K": K, "r": r, "sigma": sigma,
        "T": T, "n_paths": n_paths, "n_steps": n_steps,
    }

    # ── 4. Monte Carlo pricing ───────────────────────────────────────
    print(f"\n>>> Running Monte Carlo with {n_paths:,} paths …")
    mc = mc_call_price(S0, K, r, sigma, T, n_paths=n_paths, n_steps=n_steps)

    # ── 5. Black-Scholes analytical price ────────────────────────────
    print(">>> Computing Black-Scholes closed-form price …")
    bs_price = bs_call_price(S0, K, r, sigma, T)
    greeks = bs_greeks(S0, K, r, sigma, T)

    # ── 6. Print summary ─────────────────────────────────────────────
    summary = build_summary(params, mc, bs_price, greeks)
    print("\n" + summary)

    # ── 7. Save to file ──────────────────────────────────────────────
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "summary.txt")
    with open(out_path, "w") as f:
        f.write(summary + "\n")
    print(f"\nSummary saved to {out_path}")

    # ── 8. Generate plots ────────────────────────────────────────────
    print("\n>>> Generating plots …")

    # Need full paths array for the path and distribution plots
    paths = simulate_gbm(S0, r, sigma, T, n_steps, n_paths)

    plot_gbm_paths(
        paths, K, T, ticker,
        save_path=os.path.join(out_dir, "gbm_paths.png"),
    )

    plot_payoff_distribution(
        paths[:, -1], K,
        save_path=os.path.join(out_dir, "payoff_distribution.png"),
    )

    plot_convergence(
        S0, K, r, sigma, T, bs_price,
        save_path=os.path.join(out_dir, "convergence.png"),
    )

    if prices is not None:
        plot_rolling_volatility(
            prices, ticker,
            save_path=os.path.join(out_dir, "rolling_volatility.png"),
        )
    else:
        print("  Skipping rolling volatility plot (no live price data).")

    print("\n>>> All plots saved to outputs/")


if __name__ == "__main__":
    main()
