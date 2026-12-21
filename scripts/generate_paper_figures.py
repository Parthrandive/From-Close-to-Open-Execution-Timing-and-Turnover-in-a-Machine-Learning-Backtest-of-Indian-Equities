#!/usr/bin/env python3
"""
Generate publication-quality summary figures for PAPER_FINAL (LaTeX and Markdown)
from data/reports/universe/referee_audit_recalculation_20261209.json (v1.5.3).

Figure 1: Net Sharpe Ratio by Execution Regime for the Corrected Run (Trial 90)
          under the Audit-Corrected PIT F&O + Finance Act 2026 STT + SEBI + SLB
          cost model (with +/-1 SE bars), Five Peer
          Retrained Variants (Trials 88-89, 91-93), and Original Run (Trial 83).
Figure 2: Out-of-Sample Cumulative Net Wealth Trajectories (461 Days, Oct 2024 - Aug 2026):
          Close-to-Close vs. Next-Day Open-to-Open (Audit-Corrected PIT+SLB)
          vs. Equal-Weighted Benchmark.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "docs/research/figures"
REPORT_PATH = PROJECT_ROOT / "data/reports/universe/referee_audit_recalculation_20261209.json"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ANN_DAILY = np.sqrt(252.0)


def bldp_annual_se(reg: dict) -> float:
    sr_d = reg["net_sharpe"] / ANN_DAILY
    skew = reg["skewness"]
    kurt = reg["kurtosis"]
    n_obs = reg["n_days"]
    num = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)
    return float(np.sqrt(max(1e-14, num / max(1, n_obs - 1))) * ANN_DAILY)


def generate_figure_1():
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        rep = json.load(f)

    # Inter-day continuous/rebalanced regimes vs standalone daily-liquidated O2C at index 5
    x_labels = [
        "Close-to-Close\n(Idealized)",
        "Open-to-Open\n(+0 bps)",
        "Open-to-Open\n(+2 bps RT)",
        "Open-to-Open\n(+3 bps RT)",
        "Open-to-Open\n(+5 bps RT)",
        "Standalone O2C\n(100% Daily RT)",
        "1-Day Lag Close\n(Delayed)",
    ]
    inter_keys = ["c2c", "o2o", "o2o_plus2", "o2o_plus3", "o2o_plus5", "lag1"]
    inter_x = np.array([0, 1, 2, 3, 4, 6], dtype=float)

    t90_full = rep["trial_90"]["full_erc"]
    t90_pit = t90_full["pit_fno_stt_sebi_with_slb"]
    t90_intra_pit = t90_full["standalone_intraday_o2c_100pct_daily_rt"]["pit_intraday_costs"]
    t90_intra_stt = t90_full["standalone_intraday_o2c_100pct_daily_rt"]["statutory_stt_floor_2_50bps"]

    y90_inter = np.array([t90_pit[k]["net_sharpe"] for k in inter_keys])
    se90_inter = np.array([bldp_annual_se(t90_pit[k]) for k in inter_keys])

    y90_intra_pit = t90_intra_pit["net_sharpe"]
    se90_intra_pit = bldp_annual_se(t90_intra_pit)
    y90_intra_stt = t90_intra_stt["net_sharpe"]

    t83_full = rep["trial_83_defective_reference"]["full_erc"]
    t83_pit = t83_full["pit_fno_stt_sebi_with_slb"]
    t83_intra_pit = t83_full["standalone_intraday_o2c_100pct_daily_rt"]["pit_intraday_costs"]
    y83_all = np.array([t83_pit[k]["net_sharpe"] for k in inter_keys[:5]] + [t83_intra_pit["net_sharpe"], t83_pit["lag1"]["net_sharpe"]])

    peers = [
        ("Trial 88 (724d No IREDA)", rep["trial_88_724_no_ireda"]["full_erc"], -0.22),
        ("Trial 89 (724d IREDA Fix)", rep["trial_89_724_ireda_fixed"]["full_erc"], -0.15),
        ("Trial 91 (Orig No IREDA)", rep["trial_91_orig_no_ireda"]["full_erc"], -0.08),
        ("Trial 92 (Clean 201d Train)", rep["trial_92_201_train"]["full_erc"], +0.09),
        ("Trial 93 (Clean +10d Shift)", rep["trial_93_shifted_10d"]["full_erc"], +0.16),
    ]

    x_all = np.arange(len(x_labels), dtype=float)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn_v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)

    # Shaded idealized full-book close zone vs implementable / delayed regimes
    ax.axvspan(-0.5, 0.5, color="#ebf5fb", alpha=0.65, zorder=0)
    ax.axvline(0.5, color="#7f8c8d", linestyle=":", linewidth=1.1, zorder=1)
    ax.text(0.0, 4.32, "Idealized Full-Book\nClose Fill", ha="center", va="top", fontsize=8.4, color="#1a5276", fontweight="bold")
    ax.text(3.5, 4.32, "Next-Open & Delayed Simulations (PIT NSE F&O + 2026 STT + SEBI + Cash SLB)",
            ha="center", va="top", fontsize=8.7, color="#34495e", fontweight="bold")

    # Zero & DSR reference horizontal lines
    ax.axhline(0.0, color="#2c3e50", linewidth=1.1, zorder=1)
    ax.axhline(2.4600, color="#c0392b", linestyle="--", linewidth=1.3, zorder=2,
               label="Expected Max Null Sharpe E[max SR] = 2.46 (N=82 PCA, σ=1.0)")
    ax.axhline(3.68, color="#7b241c", linestyle=":", linewidth=1.3, zorder=2,
               label="Approx. DSR ≥ 0.95 Pass Threshold (~3.68 = 2.46 + 1.645 × SE)")

    # Peer retrained variants under PIT+STT+SLB
    for idx, (_, fe, dx) in enumerate(peers):
        pit_b = fe["pit_fno_stt_sebi_with_slb"]
        intra_b = fe["standalone_intraday_o2c_100pct_daily_rt"]["pit_intraday_costs"]
        ys = np.array([pit_b[k]["net_sharpe"] for k in inter_keys[:5]] + [intra_b["net_sharpe"], pit_b["lag1"]["net_sharpe"]])
        ax.scatter(
            x_all + dx,
            ys,
            s=36,
            color="#16a085",
            edgecolor="#0e6251",
            linewidth=0.7,
            alpha=0.82,
            zorder=4,
            label="Other Retrained Variants (T88–89, 91–93; all 6 T88–93 negative on O2O)" if idx == 0 else None,
        )

    # Primary Trial 90 PIT+STT+SLB inter-day curve (connect 0..4 with solid line, 4->6 dashed over standalone O2C)
    ax.errorbar(
        inter_x[:5],
        y90_inter[:5],
        yerr=se90_inter[:5],
        fmt="-o",
        color="#1a5276",
        ecolor="#1a5276",
        elinewidth=1.6,
        capsize=4.5,
        capthick=1.3,
        markersize=7.5,
        markerfacecolor="#1a5276",
        markeredgecolor="white",
        markeredgewidth=0.9,
        linewidth=2.0,
        zorder=6,
        label="Corrected Run (Trial 90, Audit-Corrected PIT+STT+SLB, ±1 SE ≈ 0.74)",
    )
    ax.errorbar(
        inter_x[5:],
        y90_inter[5:],
        yerr=se90_inter[5:],
        fmt="o",
        color="#1a5276",
        ecolor="#1a5276",
        elinewidth=1.6,
        capsize=4.5,
        capthick=1.3,
        markersize=7.5,
        markerfacecolor="#1a5276",
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=6,
    )
    # Standalone Intraday O2C at x=5 (full PIT & 2.50 bps STT floor)
    ax.errorbar(
        [5.0],
        [y90_intra_pit],
        yerr=[se90_intra_pit],
        fmt="s",
        color="#b03a2e",
        ecolor="#b03a2e",
        elinewidth=1.5,
        capsize=4.5,
        capthick=1.3,
        markersize=7.2,
        markerfacecolor="#b03a2e",
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=6,
        label=f"Standalone O2C 100% Daily RT (PIT Full {y90_intra_pit:+.2f} | Flat 2.5 bps {y90_intra_stt:+.2f})",
    )
    ax.scatter(
        [5.0],
        [y90_intra_stt],
        marker="^",
        s=62,
        color="#e67e22",
        edgecolor="#784212",
        linewidth=0.8,
        zorder=6,
    )

    # Original Run (Trial 83) under PIT+STT+SLB
    ax.scatter(
        x_all + 0.25,
        y83_all,
        marker="D",
        s=54,
        color="#8e44ad",
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label="Original Run (Trial 83 under PIT+STT+SLB: +0.37 O2O)",
    )

    # Clear annotations
    ax.annotate(f"{y90_inter[0]:+.2f}\n(PIT)", xy=(0, y90_inter[0]), xytext=(-0.44, y90_inter[0] - 0.55),
                fontsize=8.2, fontweight="bold", color="#1a5276")
    ax.annotate(f"{y90_inter[1]:+.2f}", xy=(1, y90_inter[1]), xytext=(1.04, 0.08),
                fontsize=8.4, fontweight="bold", color="#1a5276",
                arrowprops=dict(arrowstyle="->", color="#1a5276", lw=0.9))
    ax.annotate(f"{t83_pit['o2o']['net_sharpe']:+.2f}\n(T83 PIT)", xy=(1 + 0.25, y83_all[1]),
                xytext=(1.35, y83_all[1] + 0.35), fontsize=8.0, fontweight="bold", color="#8e44ad",
                arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=0.9))
    ax.annotate(f"{y90_intra_stt:+.2f} (2.5 bps STT)", xy=(5.0, y90_intra_stt),
                xytext=(4.42, 0.22), fontsize=7.8, fontweight="bold", color="#b9770e",
                arrowprops=dict(arrowstyle="->", color="#b9770e", lw=0.85))
    ax.annotate(f"{y90_intra_pit:+.2f} (PIT O2C)", xy=(5.0, y90_intra_pit),
                xytext=(3.78, y90_intra_pit - 0.22), fontsize=8.0, fontweight="bold", color="#b03a2e")

    ax.set_xticks(x_all)
    ax.set_xticklabels(x_labels, fontsize=8.6)
    ax.set_xlim(-0.5, len(x_labels) - 0.4)
    ax.set_ylim(-5.05, 4.48)
    ax.set_ylabel("Annualized Net Sharpe Ratio (After Modeled Costs)", fontsize=10.0)
    ax.set_title("Execution Timing & Specification Sensitivity Across Regimes (461 OOS Days, NSE 187 Equities)",
                 fontsize=11.0, fontweight="bold", pad=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", bbox_to_anchor=(0.995, 0.915), fontsize=7.4, frameon=True, framealpha=0.95, ncol=1)

    fig.savefig(FIG_DIR / "fig1_execution_regime_summary.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_execution_regime_summary.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig1_execution_regime_summary.pdf and .png cleanly!")


def generate_figure_2():
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        rep = json.load(f)

    t90 = rep["trial_90"]["full_erc"]
    s = t90["daily_series"]
    pit = t90["pit_fno_stt_sebi_with_slb"]

    dates = [pd.to_datetime(d) for d in s["dates"]]
    cum_c2c_pit = np.cumprod(1.0 + np.array(s["pit_slb_net_c2c"]))
    cum_o2o_pit = np.cumprod(1.0 + np.array(s["pit_slb_net_o2o"]))
    cum_bench = np.cumprod(1.0 + np.array(s["eq_bench"]))

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn_v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10.8, 5.1), dpi=300)

    ax.plot(dates, cum_c2c_pit, color="#1a5276", linewidth=2.3,
            label=f"Close-to-Close (PIT+STT+SLB: Net SR {pit['c2c']['net_sharpe']:+.2f}, ARR {pit['c2c']['net_arr_pct']:+.2f}%)")
    ax.plot(dates, cum_o2o_pit, color="#c0392b", linewidth=2.3,
            label=f"Next-Day Open-to-Open (PIT+STT+SLB: Net SR {pit['o2o']['net_sharpe']:+.2f}, ARR {pit['o2o']['net_arr_pct']:+.2f}%)")
    ax.plot(dates, cum_bench, color="#555555", linestyle="--", linewidth=1.6,
            label=f"Gross Daily Equal-Weight Cash Benchmark (+{(cum_bench[-1]-1)*100:.2f}% Cumulative)")

    ax.axhline(1.0, color="#2c3e50", linewidth=0.9, linestyle=":")

    # Non-overlapping end-of-curve annotations spaced vertically cleanly
    ax.annotate(f"+{(cum_bench[-1]-1)*100:.2f}% (Benchmark)", xy=(dates[-1], cum_bench[-1]),
                xytext=(dates[-1] + pd.Timedelta(days=10), cum_bench[-1] + 0.001),
                fontsize=8.2, color="#444444", va="center")
    ax.annotate(f"+{(cum_c2c_pit[-1]-1)*100:.2f}% (C2C PIT+SLB)", xy=(dates[-1], cum_c2c_pit[-1]),
                xytext=(dates[-1] + pd.Timedelta(days=10), cum_c2c_pit[-1] - 0.013),
                fontsize=8.4, fontweight="bold", color="#1a5276", va="center",
                arrowprops=dict(arrowstyle="-", color="#1a5276", lw=0.8))
    ax.annotate(f"{(cum_o2o_pit[-1]-1)*100:+.2f}% (O2O PIT+SLB)", xy=(dates[-1], cum_o2o_pit[-1]),
                xytext=(dates[-1] + pd.Timedelta(days=10), cum_o2o_pit[-1] - 0.008),
                fontsize=8.4, fontweight="bold", color="#c0392b", va="center")

    ax.set_ylabel("Portfolio Cumulative Wealth (Base = 1.00)", fontsize=10.0)
    ax.set_title("Out-of-Sample Cumulative Net Wealth Trajectories (461 Days, October 2024 – August 2026)",
                 fontsize=11.0, fontweight="bold", pad=10)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)
    y_min = float(min(np.min(cum_c2c_pit), np.min(cum_o2o_pit), np.min(cum_bench))) - 0.025
    ax.set_ylim(y_min, 1.21)
    ax.set_xlim(dates[0] - pd.Timedelta(days=5), dates[-1] + pd.Timedelta(days=135))

    fig.savefig(FIG_DIR / "fig2_walkforward_equity_curves.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_walkforward_equity_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig2_walkforward_equity_curves.pdf and .png cleanly!")


if __name__ == "__main__":
    generate_figure_1()
    generate_figure_2()
