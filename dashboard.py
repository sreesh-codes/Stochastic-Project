"""Streamlit interactive dashboard for Black-Scholes Monte Carlo simulation.

Launch with::

    streamlit run dashboard.py
"""

import io

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

plt.style.use("seaborn-v0_8-whitegrid")

from src.data_loader import download_stock_data, get_available_symbols
from src.volatility import estimate_volatility, rolling_volatility_from_prices
from src.gbm_simulator import simulate_gbm
from src.option_pricer import mc_call_price
from src.black_scholes import bs_call_price, bs_greeks

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BS Monte Carlo Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Black-Scholes Monte Carlo Dashboard")

# ─── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.header("Parameters")

archive_symbols = get_available_symbols()
default_symbol = "RELIANCE" if "RELIANCE" in archive_symbols else (archive_symbols[0] if archive_symbols else "RELIANCE")
ticker = st.sidebar.selectbox(
    "Stock Ticker",
    options=archive_symbols if archive_symbols else ["RELIANCE"],
    index=(archive_symbols.index(default_symbol) if archive_symbols and default_symbol in archive_symbols else 0),
)
r = st.sidebar.slider("Risk-free rate (r)", 0.01, 0.15, 0.05, step=0.01)
T = st.sidebar.slider("Time to expiry (T, years)", 0.1, 3.0, 1.0, step=0.1)
n_paths = st.sidebar.slider("Number of simulations (N)", 1000, 50000, 10000, step=1000)

use_manual_inputs = st.sidebar.checkbox("Use manual S0/volatility (skip archive)", value=False)
if use_manual_inputs:
    manual_S0 = st.sidebar.number_input("Spot price (S0)", value=150.0, min_value=1.0, step=1.0)
    manual_sigma = st.sidebar.number_input("Volatility (σ)", value=0.25, min_value=0.01, step=0.01)

run_button = st.sidebar.button("🚀 Run Simulation", use_container_width=True)


# ─── Helper: matplotlib figure → Streamlit ──────────────────────────────────
def _fig_to_st(fig):
    """Display a matplotlib figure in Streamlit and close it."""
    st.pyplot(fig)
    plt.close(fig)


# ─── Main panel (runs only after button click) ──────────────────────────────
if run_button:
    prices = None

    # --- Resolve S0 and sigma -------------------------------------------
    if not use_manual_inputs:
        with st.spinner(f"Loading {ticker} archive data …"):
            try:
                prices = download_stock_data(ticker, period="5y")
                S0 = float(prices.iloc[-1])
                sigma = estimate_volatility(prices)
            except Exception as exc:
                st.warning(f"Failed to load archive data for '{ticker}': {exc}. Falling back to manual inputs.")
                # If the user didn't enable manual inputs explicitly, still provide sane defaults.
                if "manual_S0" in locals():
                    S0 = float(manual_S0)
                    sigma = float(manual_sigma)
                else:
                    S0 = 150.0
                    sigma = 0.25
    else:
        S0 = manual_S0
        sigma = manual_sigma

    K = S0  # at-the-money

    # --- Run simulations ------------------------------------------------
    with st.spinner("Running Monte Carlo simulation …"):
        mc = mc_call_price(S0, K, r, sigma, T, n_paths=n_paths, n_steps=252)
        bs_price = bs_call_price(S0, K, r, sigma, T)
        greeks = bs_greeks(S0, K, r, sigma, T)
        paths = simulate_gbm(S0, r, sigma, T, n_steps=252, n_paths=n_paths)

    abs_err = abs(mc["mc_price"] - bs_price)
    rel_err = (abs_err / bs_price * 100) if bs_price != 0 else 0.0

    # ── Row 1: Metric cards ─────────────────────────────────────────────
    st.subheader("Pricing Results")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("MC Price", f"${mc['mc_price']:.4f}")
    m2.metric("BS Price", f"${bs_price:.4f}")
    m3.metric("Abs Error", f"${abs_err:.4f}")
    m4.metric("Rel Error", f"{rel_err:.2f}%")
    m5.metric("Delta", f"{greeks['delta']:.4f}")
    m6.metric("Std Error", f"${mc['std_error']:.6f}")

    st.divider()

    # ── Row 2: GBM paths & payoff distribution ──────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("GBM Simulated Paths")
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        time_grid = np.linspace(0, T, paths.shape[1])
        for i in range(min(50, n_paths)):
            ax1.plot(time_grid, paths[i], linewidth=0.5, alpha=0.5)
        ax1.axhline(K, color="red", linestyle="--", linewidth=1.5,
                    label=f"Strike K = ${K:.2f}")
        ax1.set_xlabel("Time (years)")
        ax1.set_ylabel("Stock Price ($)")
        ax1.legend(loc="upper left", fontsize=8)
        plt.tight_layout()
        _fig_to_st(fig1)
        st.caption("50 sample GBM price paths with the at-the-money strike shown as a dashed red line.")

    with col_right:
        st.subheader("Terminal Price Distribution")
        terminal = paths[:, -1]
        itm = terminal[terminal > K]
        otm = terminal[terminal <= K]
        bins = np.linspace(terminal.min(), terminal.max(), 80)

        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.hist(itm, bins=bins, color="steelblue", alpha=0.75, label="ITM")
        ax2.hist(otm, bins=bins, color="indianred", alpha=0.75, label="OTM")
        ax2.axvline(K, color="black", linestyle="--", linewidth=1.5,
                    label=f"K = ${K:.2f}")
        ax2.set_xlabel("Stock Price at Maturity ($)")
        ax2.set_ylabel("Frequency")
        ax2.legend(fontsize=8)
        plt.tight_layout()
        _fig_to_st(fig2)
        st.caption("Distribution of terminal stock prices — blue bars are ITM (profitable), red bars are OTM.")

    st.divider()

    # ── Row 3: Convergence & Rolling volatility ─────────────────────────
    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("MC Convergence")
        N_values = [100, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
        mc_prices, mc_errors = [], []
        with st.spinner("Running convergence sweep …"):
            for n in N_values:
                res = mc_call_price(S0, K, r, sigma, T, n_paths=n)
                mc_prices.append(res["mc_price"])
                mc_errors.append(res["std_error"])

        mc_prices = np.array(mc_prices)
        mc_errors = np.array(mc_errors)

        fig3, ax3 = plt.subplots(figsize=(8, 4))
        ax3.errorbar(N_values, mc_prices, yerr=1.96 * mc_errors,
                     fmt="o-", color="steelblue", capsize=4,
                     label="MC Price ± 95% CI")
        ax3.axhline(bs_price, color="red", linestyle="--", linewidth=1.5,
                    label=f"BS = ${bs_price:.4f}")
        ax3.set_xscale("log")
        ax3.set_xlabel("Number of Paths (N)")
        ax3.set_ylabel("Call Price ($)")
        ax3.legend(fontsize=8)
        plt.tight_layout()
        _fig_to_st(fig3)
        st.caption("Monte Carlo call price converging to the Black-Scholes analytical price as the number of paths increases.")

    with col_right2:
        st.subheader("30-Day Rolling Volatility")
        if prices is not None:
            roll_vol = rolling_volatility_from_prices(prices, window=30)
            fig4, ax4 = plt.subplots(figsize=(8, 4))
            ax4.plot(roll_vol.index, roll_vol.values, color="steelblue", linewidth=1)
            ax4.fill_between(roll_vol.index, roll_vol.values,
                             alpha=0.15, color="steelblue")
            ax4.set_xlabel("Date")
            ax4.set_ylabel("Annualised Volatility")
            ax4.grid(True, alpha=0.3)
            plt.tight_layout()
            _fig_to_st(fig4)
            st.caption("30-day rolling annualised volatility computed from historical daily log-returns.")
        else:
            st.info("Rolling volatility requires historical price data. Enable archive data (or load a ticker).")

    st.divider()

    # ── Row 4: Summary table ────────────────────────────────────────────
    st.subheader("Full Summary")

    summary_data = {
        "Parameter": [
            "Ticker", "S0 (spot)", "K (strike)", "r (risk-free)",
            "σ (volatility)", "T (maturity)", "N (paths)",
            "MC Price", "BS Price", "Abs Error", "Rel Error (%)",
            "Std Error", "95% CI Lower", "95% CI Upper",
            "Delta", "Gamma", "Vega", "Theta (per day)",
        ],
        "Value": [
            ticker, f"${S0:.2f}", f"${K:.2f}", f"{r:.2%}",
            f"{sigma:.4f}", f"{T:.1f} yr", f"{n_paths:,}",
            f"${mc['mc_price']:.4f}", f"${bs_price:.4f}",
            f"${abs_err:.4f}", f"{rel_err:.2f}%",
            f"${mc['std_error']:.6f}",
            f"${mc['ci_lower']:.4f}", f"${mc['ci_upper']:.4f}",
            f"{greeks['delta']:.6f}", f"{greeks['gamma']:.6f}",
            f"{greeks['vega']:.6f}", f"{greeks['theta']:.6f}",
        ],
    }
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # ── Download button ─────────────────────────────────────────────────
    csv_buffer = io.StringIO()
    summary_df.to_csv(csv_buffer, index=False)

    st.download_button(
        label="⬇️ Download Summary as CSV",
        data=csv_buffer.getvalue(),
        file_name="bs_mc_summary.csv",
        mime="text/csv",
        use_container_width=True,
    )

else:
    st.info("👈 Configure parameters in the sidebar and click **Run Simulation**.")
