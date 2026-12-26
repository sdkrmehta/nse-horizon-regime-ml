"""Generate vector PDF fig9_power_and_dp_drag.pdf directly from verified JSON/CSV outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "my_rp/ieee_paper_final/figures/fig9_power_and_dp_drag.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.55,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
})


def main() -> None:
    pw = json.loads((ROOT / "results/tables/v2_power_analysis.json").read_text(encoding="utf-8"))
    cs = pd.read_csv(ROOT / "results/tables/v2_cost_size_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), dpi=300)

    # Panel A: 80%-power MDE curve vs OOS sample length (years)
    yrs = np.linspace(2.0, 25.0, 200)
    n_ref = float(pw["ref_strategy_n_years"])
    mde_iid = pw["by_method"]["iid_legacy"]["mde_ann_alpha_80pct_pp"] * np.sqrt(n_ref / yrs)
    mde_nw = pw["by_method"]["newey_west_L20"]["mde_ann_alpha_80pct_pp"] * np.sqrt(n_ref / yrs)
    mde_mbb = pw["by_method"]["mbb_bl20"]["mde_ann_alpha_80pct_pp"] * np.sqrt(n_ref / yrs)
    mde_nwa = pw["by_method"]["newey_west_auto"]["mde_ann_alpha_80pct_pp"] * np.sqrt(n_ref / yrs)

    ax1.plot(yrs, mde_iid, color="#7f8c8d", ls="--", lw=1.2, label=f"IID (5.32y: {pw['by_method']['iid_legacy']['mde_ann_alpha_80pct_pp']:.2f} pp)")
    ax1.plot(yrs, mde_nw, color="#1f77b4", ls="-", lw=1.5, label=f"NW-HAC L=20 ({pw['by_method']['newey_west_L20']['mde_ann_alpha_80pct_pp']:.2f} pp)")
    ax1.plot(yrs, mde_mbb, color="#d62728", ls="-.", lw=1.3, label=f"MBB b=20 ({pw['by_method']['mbb_bl20']['mde_ann_alpha_80pct_pp']:.2f} pp)")
    ax1.plot(yrs, mde_nwa, color="#2ca02c", ls=":", lw=1.3, label=f"NW-HAC auto ({pw['by_method']['newey_west_auto']['mde_ann_alpha_80pct_pp']:.2f} pp)")
    ax1.axhline(3.0, color="#333333", ls="--", lw=0.8, alpha=0.7)
    ax1.text(24.6, 3.18, "3 pp/yr benchmark alpha", ha="right", va="bottom", fontsize=6.4, color="#333333")
    ax1.axvline(n_ref, color="#b8860b", ls="-", lw=0.9, alpha=0.8)
    ax1.text(n_ref + 0.35, 8.6, f"This study\n({n_ref:.2f} yrs)", ha="left", va="top", fontsize=6.4, color="#7a5d00")
    ax1.set_xlim(2.0, 25.0)
    ax1.set_ylim(1.5, 9.5)
    ax1.set_xlabel("Out-of-Sample Length (Years)")
    ax1.set_ylabel("80%-Power MDE (pp/yr)")
    ax1.set_title("(a) Minimum Detectable Annual Alpha")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Portfolio-size impact of CDSL DP fees & capped retail brokerage
    sizes = [100000, 500000, 2500000, 10000000]
    x_pos = np.arange(len(sizes))
    x_lbls = ["INR 1L", "INR 5L", "INR 25L", "INR 1Cr"]

    def get_series(st: str, brok: str) -> np.ndarray:
        sub = cs[
            (cs["strategy"] == st)
            & (cs["statutory_model"] == "date_dependent_hist_plus_DP")
            & (cs["brokerage_mode"] == brok)
            & (cs["slippage_rt_bps"] == 5)
        ].set_index("portfolio_size_inr")
        return np.array([float(sub.loc[s, "net_cagr_pct"]) for s in sizes])

    y_x_z = get_series("20d_XGB_Cls_Base36_Top5Tr20", "zero_delivery")
    y_x_b = get_series("20d_XGB_Cls_Base36_Top5Tr20", "retail_003pct_cap20")
    y_l_z = get_series("10d_LSTM_Huber_CS_Top5Tr20", "zero_delivery")
    y_r_z = get_series("10d_RF_Raw_Top5Tr20", "zero_delivery")

    ax2.plot(x_pos, y_x_z, marker="o", ms=4.5, lw=1.5, color="#1f77b4", label="20d XGB_Base36 (zero brok.)")
    ax2.plot(x_pos, y_x_b, marker="s", ms=4.0, lw=1.2, ls="--", color="#1f77b4", alpha=0.8, label="20d XGB_Base36 (0.03% cap20)")
    ax2.plot(x_pos, y_l_z, marker="^", ms=4.5, lw=1.4, color="#2ca02c", label="10d LSTM (zero brok.)")
    ax2.plot(x_pos, y_r_z, marker="D", ms=3.8, lw=1.2, ls=":", color="#ff7f0e", label="10d RF_Raw (zero brok.)")
    ax2.axhline(18.29, color="#111111", ls="--", lw=0.9, label="EW-15 TR (0 bps: 18.3%)")
    ax2.axhline(0.0, color="#999999", lw=0.7)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_lbls)
    ax2.set_ylim(-5.0, 24.5)
    ax2.set_xlabel("Initial Portfolio Size (20d-Tranched Top-5)")
    ax2.set_ylabel("Net CAGR (%, Hist. Circ. + 5 bps + DP)")
    ax2.set_title("(b) DP Fee & Brokerage Drag by Capital")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
