"""Auto-generate readable LaTeX tables for BOTH the strict 8-page manuscript
(my_rp/ieee_paper_final/tables_8p/) AND the supplementary document (tables_supp/).
Reads exclusively from verified cash-flow O2O v3_* and Muhurat-patched outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results/tables"
OUT_MAIN = ROOT / "my_rp/ieee_paper_final/tables_8p"
OUT_SUPP = ROOT / "my_rp/ieee_paper_final/tables_supp"
OUT_MAIN.mkdir(parents=True, exist_ok=True)
OUT_SUPP.mkdir(parents=True, exist_ok=True)


def fmt_p(val: float) -> str:
    if pd.isna(val):
        return "--"
    if float(val) < 0.001:
        return "$<$0.001"
    return f"{float(val):.3f}"


def tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("^", r"\^{}")


def gen_main_tables() -> None:
    # 1. Compact Expanding Splits Table
    conf = pd.read_csv(SRC / "v2_regime_year_confounding.csv").set_index("split")
    va = json.loads((ROOT / "data/processed/validation_audit.json").read_text(encoding="utf-8"))
    va_map = {(x["split"], int(x["horizon"])): x for x in va}
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"], usecols=["Date", "Ticker", "fwd_label_1d"])
    stk = ft[ft["Ticker"] != "^NSEI"]
    cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    yrs = {"split_1": "2020", "split_2": "2021", "split_3": "2022", "split_4": "2023", "split_5": "2024", "split_6_final": "25H1"}
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Split (Yr)} & \textbf{Days} & \textbf{Tr$_{1d}$} & \textbf{Te$_{1d}$} & \textbf{L\%} & \textbf{M\%} & \textbf{H\%} \\",
        r"\midrule",
    ]
    for sc in cfg["walk_forward"]["splits"]:
        sp = sc["label"]
        tr1 = int(((stk["Date"] >= sc["train_start"]) & (stk["Date"] <= va_map[(sp, 1)]["train_date_max"]) & stk["fwd_label_1d"].notna()).sum())
        te1 = int(((stk["Date"] >= sc["test_start"]) & (stk["Date"] <= sc["test_end"]) & stk["fwd_label_1d"].notna()).sum())
        rc = conf.loc[sp]
        sh = "S6" if sp == "split_6_final" else f"S{sp.split('_')[1]}"
        lines.append(f"{sh} ({yrs[sp]}) & {int(rc['n_dates'])} & {tr1:,} & {te1:,} & {rc['mkt_low_pct']:.1f} & {rc['mkt_med_pct']:.1f} & {rc['mkt_high_pct']:.1f} \\\\")
    lines += [
        r"\midrule",
        r"\textbf{Total} & \textbf{1,359$^*$} & \multicolumn{2}{c}{81,060 keys (24/24)} & \multicolumn{3}{c}{Year-conf.} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_MAIN / "tab_m_splits.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. C2C Predictive Target vs. Executable O2O Target IC (selected 10 key rows)
    icx = pd.read_csv(SRC / "v3_c2c_vs_o2o_ic_96.csv")
    picks = [
        (1, "CatBoost_Rank_CS", r"$\ddagger$"),
        (1, "LGBM_Cls_CS", ""),
        (1, "RF_Raw", ""),
        (1, "LogReg_CS", ""),
        (1, "ExtraTrees_CS", r"$\ddagger$"),
        (1, "ElasticNet_CS", r"$\ddagger$"),
        (1, "Ridge_CS", ""),
        (1, "XGB_Cls_Base36", r"$\dagger$"),
        (10, "XGB_Cls_Base36", r"$\dagger$"),
        (20, "XGB_Cls_Base36", r"$\dagger$"),
    ]
    lines2 = [
        r"\begin{tabular}{@{}llrrrrrc@{}}",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{C2C} & \textbf{O2O} & \textbf{Gap} & \textbf{BY$_{\text{C2C}}$} & \textbf{BY$_{\text{O2O}}$} & \textbf{Sig} \\",
        r"\midrule",
    ]
    for idx, (h, m, mk) in enumerate(picks):
        if idx in (5, 8):
            lines2.append(r"\midrule")
        r = icx[(icx["horizon"] == h) & (icx["model"] == m)].iloc[0]
        sg = "B" if bool(r["pass_bonf_o2o"]) else ("Y" if bool(r["pass_by_o2o"]) else ("F" if bool(r["pass_bh_o2o"]) else "--"))
        lines2.append(
            f"{h}d & {tex_esc(m)}{mk} & ${r['ic_c2c']:+.3f}$ & ${r['ic_o2o']:+.3f}$ & ${r['ic_c2o_gap']:+.3f}$ & {fmt_p(r['by_q_c2c'])} & {fmt_p(r['by_q_o2o'])} & {sg} \\\\"
        )
    lines2 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_MAIN / "tab_m_ic.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # 3. Primary Executable Cash-Flow O2O Portfolio Table (CONSISTENT O2O 96 & 510 DSR!)
    o2o = pd.read_csv(SRC / "v3_o2o_primary_audit.csv")
    order = [
        ("BENCH_NSEI_PR_O2O_PATCHED", "Nifty 50 PR O2O (Muh.\\ patched)"),
        ("BENCH_NSEI_PR_O2O_EXCL_MUH", "Nifty 50 PR O2O (excl.\\ Muh.)"),
        ("BENCH_EW15_PR_O2O", "EW-15 PR O2O (Open, 0 bps)"),
        ("BENCH_EW15_TR_O2O", "EW-15 TR O2O (Open+Div, 0 bps)"),
        ("1d_Ensemble_CS_EW_Pos", "1d Ens.\\_CS EW\\_Pos (daily)"),
        ("1d_XGB_Rank_CS_Top5Tr20", "1d XGB\\_Rank\\_CS Top5Tr20"),
        ("5d_XGB_Rank_CS_Top5Tr20", "5d XGB\\_Rank\\_CS Top5Tr20"),
        ("5d_SuperEns_Core3_Top5Tr20", "5d SuperEns\\_Core3$^*$ Top5Tr20"),
        ("10d_RF_Raw_Top5Tr20", "10d RF\\_Raw Top5Tr20"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "10d LSTM\\_Huber\\_CS$^*$ Top5Tr20"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "20d XGB\\_Cls\\_Base36$^{\\dagger}$ Top5Tr20"),
        ("10d_LSTM_Huber_CS_VolTg6", "10d LSTM$^*$ VolTg6 (6\\% cash)"),
        ("20d_XGB_Cls_Base36_VolTg6", "20d XGB\\_Base36$^{\\dagger}$ VolTg6 (6\\%)"),
    ]
    lines3 = [
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Strategy / Benchmark (O2O Exec.)} & \textbf{Days} & \textbf{O2O} & \textbf{C2C} & \textbf{Sh6} & \textbf{DD\%} & \textbf{Turn} & \textbf{$\alpha_{\text{EW}}$} & \textbf{NW $t_{7/20}$} & \textbf{DSR$_{96/510}^{N_{\text{eff}}}$} & \textbf{DSR$_{510}^{\text{O2O}}$} \\",
        r"\midrule",
    ]
    for i, (key, lbl) in enumerate(order):
        if i == 4:
            lines3.append(r"\midrule")
        r = o2o[o2o["strategy"] == key].iloc[0]
        cag = f"{r['cagr_pct']:.2f}\\%" if r["cagr_pct"] >= 0 else f"$-${abs(r['cagr_pct']):.2f}\\%"
        sh6 = f"{r['sharpe_rf6']:.2f}" if r["sharpe_rf6"] >= 0 else f"$-${abs(r['sharpe_rf6']):.2f}"
        dd = f"$-${abs(r['max_dd_pct']):.1f}"
        al = f"${r['alpha_vs_ew_pct']:+.2f}\\%$"
        if int(r["horizon"]) == 0:
            lines3.append(f"{lbl} & {int(r['n_days']):,} & {cag} & -- & {sh6} & {dd} & 0.0 & {al} & -- & -- & -- \\\\")
        else:
            c2c = f"{r['cagr_c2c_ref_pct']:.2f}\\%" if r["cagr_c2c_ref_pct"] >= 0 else f"$-${abs(r['cagr_c2c_ref_pct']):.2f}\\%"
            tp = f"${r['alpha_nw_t7']:+.2f}/{r['alpha_nw_t20']:+.2f}$"
            dpair = f"{fmt_p(r['dsr_96_Neff'])}/{fmt_p(r['dsr_510_Neff'])}"
            lines3.append(f"{lbl} & {int(r['n_days']):,} & {cag} & {c2c} & {sh6} & {dd} & {r['turn_x_yr']:.1f} & {al} & {tp} & {dpair} & {fmt_p(r['dsr_510_N510'])} \\\\")
    lines3 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_MAIN / "tab_m_o2o_portfolio.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # 4. O2O Power + Cost/DP Sensitivity
    pw = json.loads((SRC / "v3_o2o_power_analysis.json").read_text(encoding="utf-8"))
    bm = pw["by_method"]
    lines4 = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"\textbf{O2O Estimator} & \textbf{SE($\alpha$)} & \textbf{MDE$_{80}$} & \textbf{Yrs} \\",
        r"\midrule",
        f"IID (legacy) & {bm['iid_legacy']['se_ann_alpha_pp']:.2f} & {bm['iid_legacy']['mde_ann_alpha_80pct_pp']:.2f} & {bm['iid_legacy']['years_for_80pct_power_at_3pp_alpha']:.1f} \\\\",
        f"NW-HAC ($L$={bm['newey_west_auto']['nw_lag']}) & {bm['newey_west_auto']['se_ann_alpha_pp']:.2f} & {bm['newey_west_auto']['mde_ann_alpha_80pct_pp']:.2f} & {bm['newey_west_auto']['years_for_80pct_power_at_3pp_alpha']:.1f} \\\\",
        f"NW-HAC ($L$=20) & {bm['newey_west_L20']['se_ann_alpha_pp']:.2f} & \\textbf{{{bm['newey_west_L20']['mde_ann_alpha_80pct_pp']:.2f}}} & {bm['newey_west_L20']['years_for_80pct_power_at_3pp_alpha']:.1f} \\\\",
        f"MBB ($b$=20) & {bm['mbb_bl20']['se_ann_alpha_pp']:.2f} & \\textbf{{{bm['mbb_bl20']['mde_ann_alpha_80pct_pp']:.2f}}} & {bm['mbb_bl20']['years_for_80pct_power_at_3pp_alpha']:.1f} \\\\",
        f"MBB ($b$=40) & {bm['mbb_bl40']['se_ann_alpha_pp']:.2f} & {bm['mbb_bl40']['mde_ann_alpha_80pct_pp']:.2f} & {bm['mbb_bl40']['years_for_80pct_power_at_3pp_alpha']:.1f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_MAIN / "tab_m_power.tex").write_text("\n".join(lines4) + "\n", encoding="utf-8")

    cs = pd.read_csv(SRC / "v3_o2o_cost_size_sensitivity.csv")
    picks_cs = [
        ("20d_XGB_Cls_Base36_Top5Tr20", "std_rounded_23bps_exDP", "zero_delivery", 5, 10000000, "20d XGB Std.\\ 23+5 (ex-DP)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "20d XGB Hist.+5+DP (1 Cr)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 500000, "20d XGB Hist.+5+DP (5 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "20d XGB Hist.+5+DP (1 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "retail_003pct_cap20", 5, 100000, "20d XGB +0.03\\% cap20 (1 L)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "10d LSTM$^*$ Hist.+5+DP (1 Cr)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "10d LSTM$^*$ Hist.+5+DP (1 L)"),
        ("1d_Ensemble_CS_EW_Pos", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "1d Ens.\\ EW\\_Pos (1 L, ruin)"),
    ]
    lines5 = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{O2O Scenario} & \textbf{Eff.\ RT} & \textbf{DP Sum} & \textbf{$\Delta$CAGR} & \textbf{Net} & \textbf{Sh6} \\",
        r"\midrule",
    ]
    for st, sm, bm_k, sl, sz, lbl in picks_cs:
        r = cs[(cs["strategy"] == st) & (cs["statutory_model"] == sm) & (cs["brokerage_mode"] == bm_k) & (cs["slippage_rt_bps"] == sl) & (cs["portfolio_size_inr"] == sz)].iloc[0]
        cag = f"{r['net_cagr_pct']:.2f}\\%" if r["net_cagr_pct"] >= 0 else f"$-${abs(r['net_cagr_pct']):.2f}\\%"
        sh = f"{r['sharpe_rf6']:.2f}" if r["sharpe_rf6"] >= 0 else f"$-${abs(r['sharpe_rf6']):.2f}"
        lines5.append(f"{lbl} & {r['avg_eff_rt_bps']:.1f} & {r['dp_drag_sum_pp_yr']:.2f} & {r['dp_cagr_diff_pp']:.2f} & {cag} & {sh} \\\\")
    lines5 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_MAIN / "tab_m_cost_dp.tex").write_text("\n".join(lines5) + "\n", encoding="utf-8")

    # 5. RQ4 leakage ablation table
    rq4 = json.loads((SRC / "rq4_summary.json").read_text(encoding="utf-8"))
    plbls = [
        ("Random_5Fold_CV", "Random 5-fold (full)"),
        ("Random_5Fold_Matched_OOS", "Random 5-fold (OOS)"),
        ("Date_GroupKFold_OOS", "Date-grouped CV (OOS)"),
        ("Unpurged_WF_ScalerLeak", "Unpurged WF + scaler"),
        ("Unpurged_WF_CleanScaler", "Unpurged WF (clean)"),
    ]
    lines6 = [
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        r"\textbf{Protocol vs.\ Clean WF} & \textbf{$\overline{\Delta\text{AUC}}$} & \textbf{$\overline{\Delta\text{IC}}$} \\",
        r"\midrule",
    ]
    for k, lbl in plbls:
        d = rq4[k]
        am = d.get("auc_diff_mean", d.get("auc_mean"))
        im = d.get("ic_diff_mean", d.get("ic_mean"))
        lines6.append(f"{lbl} & ${am:+.4f}$ & ${im:+.4f}$ \\\\")
    lines6 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_MAIN / "tab_m_rq4.tex").write_text("\n".join(lines6) + "\n", encoding="utf-8")


def gen_supp_tables() -> None:
    # Full 96-row C2C vs O2O IC transfer longtable
    icx = pd.read_csv(SRC / "v3_c2c_vs_o2o_ic_96.csv")
    lines = [
        r"\begin{longtable}{@{}llrrrrrrrr@{}}",
        r"\caption{Complete 96-Row C2C vs.\ Executable Cash-Flow O2O Predictive-Target IC Transfer (BH-FDR, BY-FDR, NW-HAC)}\\ ",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{IC$_{\text{C2C}}$} & \textbf{BY$_{\text{C2C}}$} & \textbf{IC$_{\text{O2O}}$} & \textbf{$t_{\text{O2O}}$} & \textbf{BH$_{\text{O2O}}$} & \textbf{BY$_{\text{O2O}}$} & \textbf{Gap} & \textbf{$\Delta p$} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{10}{c}{{\bfseries Table S7 (continued)}}\\ ",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{IC$_{\text{C2C}}$} & \textbf{BY$_{\text{C2C}}$} & \textbf{IC$_{\text{O2O}}$} & \textbf{$t_{\text{O2O}}$} & \textbf{BH$_{\text{O2O}}$} & \textbf{BY$_{\text{O2O}}$} & \textbf{Gap} & \textbf{$\Delta p$} \\",
        r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{10}{r}{{Continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    prev = None
    for _, r in icx.iterrows():
        if prev is not None and int(r["horizon"]) != prev:
            lines.append(r"\midrule")
        prev = int(r["horizon"])
        lines.append(
            f"{int(r['horizon'])}d & {tex_esc(r['model'])} & ${r['ic_c2c']:+.4f}$ & {fmt_p(r['by_q_c2c'])} & "
            f"${r['ic_o2o']:+.4f}$ & ${r['nw_t_o2o']:+.2f}$ & {fmt_p(r['bh_q_o2o'])} & {fmt_p(r['by_q_o2o'])} & "
            f"${r['ic_c2o_gap']:+.4f}$ & {fmt_p(r['diff_nw_p'])} \\\\"
        )
    lines.append(r"\end{longtable}")
    (OUT_SUPP / "tab_s_ic96.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ^NSEI 8 missing Yahoo dates + Muhurat patch log
    fun = json.loads((SRC / "v3_data_funnel_muhurat_audit.json").read_text(encoding="utf-8"))
    ml = [
        r"\begin{tabular}{@{}lllp{5.0cm}@{}}",
        r"\toprule",
        r"\textbf{Date} & \textbf{Period} & \textbf{Yahoo Status} & \textbf{Benchmark / Feature Treatment} \\",
        r"\midrule",
    ]
    for dt in fun["nsei_missing_before_patch"]:
        if dt == "2020-11-14":
            ml.append(r"2020-11-14 & OOS & Missing (Muhurat) & Patched: O=12823.35, H=12828.70, L=12749.45, C=12780.25 (excl.-NaN sens.\ reported) \\")
        elif dt == "2015-01-01":
            ml.append(r"2015-01-01 & TRAIN & Missing (row 0) & Feat.\ bfill from 2015-01-02 (0 OOS impact); NaN in raw index series \\")
        else:
            ml.append(f"{dt} & TRAIN & Missing & Feat.\\ ffill; NaN in raw index series (no silent 0\\% fill) \\\\")
    ml += [r"\bottomrule", r"\end{tabular}"]
    (OUT_SUPP / "tab_s_nsei_missing.tex").write_text("\n".join(ml) + "\n", encoding="utf-8")

    # Consistent O2O DSR Pools & N_eff table (C2C 510 segregated as sensitivity ref!)
    dp = json.loads((SRC / "v3_dsr_pools_o2o.json").read_text(encoding="utf-8"))
    dl = [
        r"\begin{tabular}{@{}lrrrrrl@{}}",
        r"\toprule",
        r"\textbf{Trial Pool} & \textbf{$N$} & \textbf{$N_{\text{eff}}$} & \textbf{$\bar{\rho}$} & \textbf{IR SD} & \textbf{$E[\max\text{IR}|N]$} & \textbf{Basis / Notes} \\",
        r"\midrule",
    ]
    for key, lbl, note in [
        ("pool_24_1d_o2o", "1d Top5Tr20", "O2O TR (24 base, $h$=1d)"),
        ("pool_96_all_base_o2o", "Unified 24$\\times$4", "O2O TR ($E[\\max|N_{\\text{eff}}{=}3]$=0.311)"),
        ("pool_294_nb05_o2o", "NB05 Rule Grid", "O2O TR ($E[\\max|N_{\\text{eff}}{=}6]$=1.004)"),
        ("pool_510_all_grids_o2o", "All 3 Grids", "O2O TR ($E[\\max|N_{\\text{eff}}{=}4]$=0.688)"),
    ]:
        p = dp[key]
        dl.append(f"{lbl} & {p['N_nominal']} & {p['N_eff_participation']:.2f} & {p['mean_pairwise_corr']:.3f} & {p['ir_std_ann']:.3f} & {p['E_max_IR_Nnominal']:.3f} & {note} \\\\")
    cr = dp["c2c_510_sensitivity_ref_only"]
    dl += [
        r"\midrule",
        f"All 3 Grids (C2C Ref.) & {cr['N_nominal']} & -- & -- & {cr['ir_std_ann']:.3f} & {cr['E_max_IR_N510']:.3f} & Sensitivity ONLY (never mixed w/ O2O) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_SUPP / "tab_s_dsr_pools.tex").write_text("\n".join(dl) + "\n", encoding="utf-8")

    # O2O Regime-Conditional Routing table (RQ3)
    rt = pd.read_csv(SRC / "v3_regime_routing_o2o.csv")
    rl = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Pool (2021--25H1, O2O)} & \textbf{$h$} & \textbf{Routed} & \textbf{Global RF} & \textbf{$\Delta$ vs RF} & \textbf{$\alpha_{\text{EW}}$} & \textbf{NW $t$} \\",
        r"\midrule",
    ]
    for _, r in rt.iterrows():
        pl = "Expl.\\ 6-model" if r["pool"] == "post_hoc_6" else "Pre-spec.\\ 22-ML"
        rl.append(f"{pl} & {int(r['horizon'])}d & {r['routed_cagr_o2o_pct']:.2f}\\% & {r['global_rf_cagr_o2o_pct']:.2f}\\% & ${r['vs_global_rf_pp']:+.2f}$ pp & ${r['alpha_vs_ew_pct']:+.2f}\\%$ & ${r['alpha_nw_t']:+.2f}$ \\\\")
    rl += [r"\bottomrule", r"\end{tabular}"]
    (OUT_SUPP / "tab_s_routing_o2o.tex").write_text("\n".join(rl) + "\n", encoding="utf-8")


def main() -> None:
    gen_main_tables()
    gen_supp_tables()
    print(f"Generated 6 main v3 tables in {OUT_MAIN} and 4 supp v3 tables in {OUT_SUPP}")


if __name__ == "__main__":
    main()
