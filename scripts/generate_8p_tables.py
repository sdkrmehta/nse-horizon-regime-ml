"""Auto-generate readable LaTeX tables for BOTH the strict 8-page manuscript
(my_rp/ieee_paper_final/tables_8p/) AND the supplementary document (tables_supp/).
Enforces `<0.001` formatting for all p-values/DSR values below 0.0005.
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


def fmt_dsr(val: float) -> str:
    if pd.isna(val):
        return "--"
    if float(val) < 0.001:
        return "$<$0.001"
    return f"{float(val):.3f}"


def tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("^", r"\^{}")


def gen_main_tables() -> None:
    # 1. Compact Data & Splits + Key Model Summary (single-col)
    conf = pd.read_csv(SRC / "v2_regime_year_confounding.csv").set_index("split")
    va = json.loads((ROOT / "data/processed/validation_audit.json").read_text(encoding="utf-8"))
    va_map = {(x["split"], int(x["horizon"])): x for x in va}
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"], usecols=["Date", "Ticker", "fwd_label_1d", "fwd_label_20d"])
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

    # 2. Compact 2-column IC + Multiplicity summary (selected 10 key rows across 1/5/10/20d)
    ic = pd.read_csv(SRC / "v2_ic_stats_by_fdr.csv")
    picks = [
        (1, "ElasticNet_CS"), (1, "LogReg_CS"), (1, "RF_Raw"), (1, "CatBoost_Rank_CS"),
        (1, "CS_Transformer"), (1, "LSTM_Huber_CS"),
        (5, "RF_Raw"), (5, "ANN_RankMLP_CS"),
        (10, "XGB_Cls_Base36"), (20, "XGB_Cls_Base36"),
    ]
    lines2 = [
        r"\begin{tabular}{@{}llrrrrrc@{}}",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{IC} & \textbf{NW $t$} & \textbf{BH $q$} & \textbf{BY $q$} & \textbf{Cst} & \textbf{Sig} \\",
        r"\midrule",
    ]
    for idx, (h, m) in enumerate(picks):
        if idx in (6, 8):
            lines2.append(r"\midrule")
        r = ic[(ic["horizon"] == h) & (ic["model"] == m)].iloc[0]
        sg = "B" if bool(r["pass_bonf_05"]) else ("Y" if bool(r["pass_by_05"]) else ("F" if bool(r["pass_bh_05"]) else "--"))
        lines2.append(
            f"{h}d & {tex_esc(m)} & ${r['cs_ic_all']:+.4f}$ & ${r['nw_t']:+.2f}$ & {fmt_p(r['bh_q_96'])} & {fmt_p(r['by_q_96'])} & {int(r['n_const_days'])} & {sg} \\\\"
        )
    lines2 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_MAIN / "tab_m_ic.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")

    # 3. Primary Executable O2O Portfolio Table (with C2C ref & N_eff DSR, <0.001!)
    o2o = pd.read_csv(SRC / "v2_o2o_primary_audit.csv")
    order = [
        ("BENCH_NSEI_PR_O2O", "Nifty 50 PR O2O (0 bps)"),
        ("BENCH_EW15_PR_O2O", "EW-15 PR O2O (Open, 0 bps)"),
        ("BENCH_EW15_TR_O2O", "EW-15 TR O2O (Adj, 0 bps)"),
        ("1d_Ensemble_CS_EW_Pos", "1d Ens.\\_CS EW\\_Pos (daily)"),
        ("1d_XGB_Rank_CS_Top5Tr20", "1d XGB\\_Rank\\_CS Top5Tr20"),
        ("5d_XGB_Rank_CS_Top5Tr20", "5d XGB\\_Rank\\_CS Top5Tr20"),
        ("5d_SuperEns_Core3_Top5Tr20", "5d SuperEns\\_Core3 Top5Tr20"),
        ("10d_RF_Raw_Top5Tr20", "10d RF\\_Raw Top5Tr20"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "10d LSTM\\_Huber\\_CS$^*$ Top5Tr20"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "20d XGB\\_Cls\\_Base36$^{\\dagger}$ Top5Tr20"),
        ("10d_LSTM_Huber_CS_VolTg6", "10d LSTM$^*$ VolTg6 (6\\% cash)"),
        ("20d_XGB_Cls_Base36_VolTg6", "20d XGB\\_Base36$^{\\dagger}$ VolTg6 (6\\%)"),
    ]
    lines3 = [
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Strategy / Benchmark (O2O Exec.)} & \textbf{Days} & \textbf{O2O} & \textbf{C2C} & \textbf{Sh6} & \textbf{DD\%} & \textbf{Turn} & \textbf{$\alpha_{\text{EW}}$} & \textbf{NW $t_{7/20}$} & \textbf{DSR$_{24/N_{\text{eff}}}$} & \textbf{DSR$_{510}$} \\",
        r"\midrule",
    ]
    for i, (key, lbl) in enumerate(order):
        if i == 3:
            lines3.append(r"\midrule")
        r = o2o[o2o["strategy"] == key].iloc[0]
        cag = f"{r['cagr_pct']:.2f}\\%" if r["cagr_pct"] >= 0 else f"$-${abs(r['cagr_pct']):.2f}\\%"
        c2c = f"{r['cagr_c2c_ref_pct']:.2f}\\%" if r["cagr_c2c_ref_pct"] >= 0 else f"$-${abs(r['cagr_c2c_ref_pct']):.2f}\\%"
        sh6 = f"{r['sharpe_rf6']:.2f}" if r["sharpe_rf6"] >= 0 else f"$-${abs(r['sharpe_rf6']):.2f}"
        dd = f"$-${abs(r['max_dd_pct']):.1f}"
        al = f"${r['alpha_vs_ew_pct']:+.2f}\\%$"
        if int(r["horizon"]) == 0:
            lines3.append(f"{lbl} & {int(r['n_days']):,} & {cag} & -- & {sh6} & {dd} & 0.0 & {al} & -- & -- & -- \\\\")
        else:
            tp = f"${r['alpha_nw_t7']:+.2f}/{r['alpha_nw_t20']:+.2f}$"
            dpair = f"{fmt_dsr(r['dsr_uni96_N24'])}/{fmt_dsr(r['dsr_uni96_Neff'])}"
            lines3.append(f"{lbl} & {int(r['n_days']):,} & {cag} & {c2c} & {sh6} & {dd} & {r['turn_x_yr']:.1f} & {al} & {tp} & {dpair} & {fmt_dsr(r['dsr_510_N510'])} \\\\")
    lines3 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_MAIN / "tab_m_o2o_portfolio.tex").write_text("\n".join(lines3) + "\n", encoding="utf-8")

    # 4. Compact Power + O2O Cost/DP Sensitivity Pair
    pw = json.loads((SRC / "v2_o2o_power_analysis.json").read_text(encoding="utf-8"))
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

    cs = pd.read_csv(SRC / "v2_o2o_cost_size_sensitivity.csv")
    picks_cs = [
        ("20d_XGB_Cls_Base36_Top5Tr20", "std_rounded_23bps_exDP", "zero_delivery", 5, 10000000, "20d XGB Std.\\ 23+5 (ex-DP)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "20d XGB Hist.+5+DP (1 Cr)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 500000, "20d XGB Hist.+5+DP (5 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "20d XGB Hist.+5+DP (1 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "retail_003pct_cap20", 5, 100000, "20d XGB +0.03\\% cap20 (1 L)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "10d LSTM Hist.+5+DP (1 Cr)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "10d LSTM Hist.+5+DP (1 L)"),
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

    # 5. Compact RQ4 + Ablation pair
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
    # Full 96-row IC table (BH + BY + Bonferroni + 2025 H1 + Const days)
    ic = pd.read_csv(SRC / "v2_ic_stats_by_fdr.csv")
    lines = [
        r"\begin{tabular}{@{}llrrrrrrrc@{}}",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{IC} & \textbf{NW SE} & \textbf{NW $t$} & \textbf{$p$} & \textbf{BH $q$} & \textbf{BY $q$} & \textbf{25H1} & \textbf{Cst} \\",
        r"\midrule",
    ]
    prev = None
    for _, r in ic.iterrows():
        if prev is not None and int(r["horizon"]) != prev:
            lines.append(r"\midrule")
        prev = int(r["horizon"])
        h1 = "--" if pd.isna(r["cs_ic_25H1"]) else f"${float(r['cs_ic_25H1']):+.4f}$"
        lines.append(
            f"{int(r['horizon'])}d & {tex_esc(r['model'])} & ${r['cs_ic_all']:+.4f}$ & {r['nw_se']:.4f} & "
            f"${r['nw_t']:+.2f}$ & {fmt_p(r['nw_p'])} & {fmt_p(r['bh_q_96'])} & {fmt_p(r['by_q_96'])} & {h1} & {int(r['n_const_days'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_SUPP / "tab_s_ic96.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ^NSEI 8 missing dates table
    fun = json.loads((SRC / "v2_data_funnel_and_nsei_audit.json").read_text(encoding="utf-8"))
    ml = [
        r"\begin{tabular}{@{}lllc@{}}",
        r"\toprule",
        r"\textbf{Missing \^{}NSEI Date} & \textbf{Period} & \textbf{Feature Fill} & \textbf{In Raw Index Series?} \\",
        r"\midrule",
    ]
    for d in fun["nsei_missing_dates"]:
        ml.append(f"{d['date']} & {d['period']} & {tex_esc(d['imputation'])} & {'Yes' if d['in_benchmark_return_series'] else 'No (0.0\\%)'} \\\\")
    ml += [r"\bottomrule", r"\end{tabular}"]
    (OUT_SUPP / "tab_s_nsei_missing.tex").write_text("\n".join(ml) + "\n", encoding="utf-8")

    # DSR Pools & N_eff table
    dp = json.loads((SRC / "v2_dsr_pools_neff.json").read_text(encoding="utf-8"))
    dl = [
        r"\begin{tabular}{@{}lrrrrl@{}}",
        r"\toprule",
        r"\textbf{Trial Pool} & \textbf{$N$} & \textbf{$N_{\text{eff}}$} & \textbf{$\bar{\rho}$} & \textbf{IR SD} & \textbf{Notes} \\",
        r"\midrule",
        f"1d Top5Tr20 (O2O) & {dp['pool_24_1d_top5tr20_o2o']['N_nominal']} & {dp['pool_24_1d_top5tr20_o2o']['N_eff_participation']:.1f} & {dp['pool_24_1d_top5tr20_o2o']['mean_pairwise_corr']:.2f} & {dp['pool_24_1d_top5tr20_o2o']['ir_std_ann']:.3f} & 24 base models at $h$=1d \\\\",
        f"Unified 24$\\times$4 Top5Tr20 (O2O) & {dp['pool_96_all_base_top5tr20_o2o']['N_nominal']} & {dp['pool_96_all_base_top5tr20_o2o']['N_eff_participation']:.1f} & {dp['pool_96_all_base_top5tr20_o2o']['mean_pairwise_corr']:.2f} & {dp['pool_96_all_base_top5tr20_o2o']['ir_std_ann']:.3f} & $E[\\max\\mathrm{{IR}}|N_{{96}}]$={dp['pool_96_all_base_top5tr20_o2o']['E_max_IR_N96']:.3f} \\\\",
        f"NB05 Rule Grid (O2O) & {dp['pool_294_nb05_grid_o2o']['N_nominal']} & {dp['pool_294_nb05_grid_o2o']['N_eff_participation']:.1f} & {dp['pool_294_nb05_grid_o2o']['mean_pairwise_corr']:.2f} & {dp['pool_294_nb05_grid_o2o']['ir_std_ann']:.3f} & $E[\\max\\mathrm{{IR}}|N_{{294}}]$={dp['pool_294_nb05_grid_o2o']['E_max_IR_Nfull']:.3f} \\\\",
        f"All 3 Grids (C2C Ref.) & {dp['pool_510_all_grids_c2c_ref']['N_nominal']} & -- & -- & {dp['pool_510_all_grids_c2c_ref']['ir_std_ann']:.3f} & $E[\\max\\mathrm{{IR}}|N_{{510}}]$={dp['pool_510_all_grids_c2c_ref']['E_max_IR_N510']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_SUPP / "tab_s_dsr_pools.tex").write_text("\n".join(dl) + "\n", encoding="utf-8")


def main() -> None:
    gen_main_tables()
    gen_supp_tables()
    print(f"Generated 6 main 8p tables in {OUT_MAIN} and 3 supp tables in {OUT_SUPP}")


if __name__ == "__main__":
    main()
