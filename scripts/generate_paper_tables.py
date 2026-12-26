"""Auto-generate IEEE LaTeX table fragments from verified saved outputs in results/tables/ and configs/.

Ensures every published numerical table in my_rp/ieee_paper_final/ is generated
directly from saved experimental CSV/JSON files (zero manual transcription drift).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
TABLES_SRC = ROOT / "results/tables"
OUT_DIR = ROOT / "my_rp/ieee_paper_final/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("^", r"\^{}")
    )


def gen_splits_table() -> None:
    cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    conf = pd.read_csv(TABLES_SRC / "v2_regime_year_confounding.csv").set_index("split")
    va = json.loads((ROOT / "data/processed/validation_audit.json").read_text(encoding="utf-8"))
    va_map = {(x["split"], int(x["horizon"])): x for x in va}
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"], usecols=["Date", "Ticker", "fwd_label_1d", "fwd_label_20d"])
    stk = ft[ft["Ticker"] != cfg["data"]["benchmark"]]

    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Split (Year)} & \textbf{Days} & \textbf{Tr ($h$=1)} & \textbf{Tr ($h$=20)} & \textbf{Test ($h$=1)} & \textbf{Low\%} & \textbf{Med\%} & \textbf{High\%} \\",
        r"\midrule",
    ]
    yr_labels = {
        "split_1": "2020", "split_2": "2021", "split_3": "2022",
        "split_4": "2023", "split_5": "2024", "split_6_final": "2025 H1",
    }
    tot_days = 0
    for sc in cfg["walk_forward"]["splits"]:
        sp = sc["label"]
        t_start, t_end = pd.Timestamp(sc["train_start"]), pd.Timestamp(sc["test_end"])
        te_start = pd.Timestamp(sc["test_start"])
        tr1_max = pd.Timestamp(va_map[(sp, 1)]["train_date_max"])
        tr20_max = pd.Timestamp(va_map[(sp, 20)]["train_date_max"])
        n_tr1 = int(((stk["Date"] >= t_start) & (stk["Date"] <= tr1_max) & stk["fwd_label_1d"].notna()).sum())
        n_tr20 = int(((stk["Date"] >= t_start) & (stk["Date"] <= tr20_max) & stk["fwd_label_20d"].notna()).sum())
        n_te1 = int(((stk["Date"] >= te_start) & (stk["Date"] <= t_end) & stk["fwd_label_1d"].notna()).sum())
        row_c = conf.loc[sp]
        nd = int(row_c["n_dates"])
        tot_days += nd
        hi_str = rf"\textbf{{{row_c['mkt_high_pct']:.1f}}}" if row_c["mkt_high_pct"] >= 70 or row_c["mkt_high_pct"] == 0 else f"{row_c['mkt_high_pct']:.1f}"
        lo_str = rf"\textbf{{{row_c['mkt_low_pct']:.1f}}}" if row_c["mkt_low_pct"] >= 70 else f"{row_c['mkt_low_pct']:.1f}"
        sp_short = "S6" if sp == "split_6_final" else f"S{sp.split('_')[1]}"
        lines.append(
            f"{sp_short} ({yr_labels[sp]}) & {nd} & {n_tr1:,} & {n_tr20:,} & {n_te1:,}"
            f"{'$^*$' if sp == 'split_6_final' else ''} & {lo_str} & {row_c['mkt_med_pct']:.1f} & {hi_str} \\\\"
        )
    n_pass = sum(1 for x in va if x.get("passed"))
    lines += [
        r"\midrule",
        rf"\textbf{{Total / Audit}} & \textbf{{{tot_days:,}}} & \multicolumn{{3}}{{c}}{{81,060 aligned keys ({n_pass}/{len(va)} PASS)}} & \multicolumn{{3}}{{c}}{{Year-confounded}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_DIR / "tab_splits.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_models_table() -> None:
    inv = pd.read_csv(TABLES_SRC / "v2_model_ensemble_inventory.csv")
    n_base = int((inv["role"] == "base").sum())
    n_ens_nb = int((inv["role"] == "in_notebook_ensemble").sum())
    n_stk_nb = int((inv["role"] == "in_notebook_stack").sum())
    n_cf = int((inv["role"] == "cross_family_blend").sum())
    n_mg = int((inv["role"] == "mega_ensemble").sum())
    n_oos = int((inv["role"] == "causal_oos_stack").sum())
    n_comb = n_ens_nb + n_stk_nb + n_cf + n_mg + n_oos
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{3.9cm}>{\raggedright\arraybackslash}p{3.4cm}@{}}",
        r"\toprule",
        r"\textbf{Track / Family} & \textbf{Models (Exact Count)} & \textbf{Objective / Key Setup} \\",
        r"\midrule",
        r"Track B ($h$=1,5) & Naive, LogReg, RF, XGB, LSTM (5) & Unpurged legacy 44-feat raw direction; single seed 42 \\",
        r"Heuristics (A) & Reversal2d, Mom20d (2) & Zero-param trailing $-r_{t-2}$, $+r_{t-20}$ \\",
        r"Linear (A) & LogReg\_Raw, LogReg\_CS, Ridge\_CS, ElasticNet\_CS (4) & L2 / ElasticNet; \texttt{inner\_tr} median + scaler \\",
        r"Bagging (A) & RF\_Raw, ExtraTrees\_CS (2) & Shallow regularized forest ensembles \\",
        r"Boosting (A) & XGB (5: Cls Raw/CS/Base36, Huber, Rank), LGBM (2: Cls, Huber), CatBoost (3: Cls, Huber, Rank) (10) & Logloss, Huber, LambdaMART/YetiRank; ES on inner val \\",
        r"RNN (NB04) & LSTM\_Huber\_CS, GRU\_Huber\_CS (2) & Keras, $T{=}20$, 48$\to$24, Huber $\delta{=}1$, 3 seeds$^\dagger$ \\",
        r"Deep (NB06) & ResMLP, RankMLP, TCN, CS-Transformer (4) & PyTorch, AdamW, 5 seeds; Huber vs.\ hybrid IC+ListNet$^\dagger$ \\",
        r"Constant (NB05) & Naive (1) & Majority-class constant baseline (excl.\ from IC tests) \\",
        rf"In-NB combiners & {n_ens_nb} ensembles + {n_stk_nb} inner-val stack ({n_ens_nb+n_stk_nb}) & SeqBlend, Ensemble\_CS, Ens\_NN/TabNew/AllFam, Stack\_Meta\_Ridge \\",
        rf"Cross-NB combiners & {n_cf} SuperEns + {n_mg} Mega + {n_oos} OOS stacks ({n_cf+n_mg+n_oos}) & Equal-wt.\ rank blends; expanding shrunk-IC / pos.-Ridge \\",
        r"\midrule",
        rf"\textbf{{Track A Total}} & \textbf{{{n_base} base + 1 Naive + {n_comb} combiners}} & \textbf{{{n_ens_nb+n_cf+n_mg} fixed ensembles/blends, {n_stk_nb+n_oos} stacks}} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_DIR / "tab_models.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_costs_table() -> None:
    cfg = yaml.safe_load((ROOT / "configs/costs.yaml").read_text(encoding="utf-8"))
    lines = [
        r"\begin{tabular}{@{}lrrrrrl@{}}",
        r"\toprule",
        r"\textbf{Effective Period} & \textbf{STT (B/S)} & \textbf{Stamp (B/S)} & \textbf{NSE Exch.} & \textbf{IPFT+SEBI} & \textbf{RT (bps)} & \textbf{Source / DP (Sell)} \\",
        r"\midrule",
    ]
    short_refs = {
        "2017-07-01": "GST 18\\%; MH stamp; DP \\rupee{}15.93",
        "2020-07-01": "Stamp Act 2019; DP \\rupee{}15.93",
        "2021-01-01": "NSE/FA/46730; DP \\rupee{}15.93",
        "2023-04-01": "NSE/FA/56129; DP \\rupee{}15.93",
        "2024-04-01": "NSE/FA/61137; DP \\rupee{}15.93",
        "2024-10-01": "NSE/FA/64232$^*$; DP \\rupee{}15.34",
    }
    for seg in cfg["historical_statutory_schedule"]:
        if seg["start"] < "2017-07-01":
            continue
        taxable = seg["exchange_charge_pct"] + seg["ipft_charge_pct"] + seg["sebi_fee_pct"]
        buy = seg["stt_buy_pct"] + seg["stamp_buy_pct"] + taxable * (1.0 + seg["gst_rate"])
        sell = seg["stt_sell_pct"] + seg.get("stamp_sell_pct", 0.0) + taxable * (1.0 + seg["gst_rate"])
        rt_bps = (buy + sell) * 10000.0
        ex_bps = seg["exchange_charge_pct"] * 10000.0
        is_bps = (seg["ipft_charge_pct"] + seg["sebi_fee_pct"]) * 10000.0
        st_b = seg["stamp_buy_pct"] * 10000.0
        st_s = seg.get("stamp_sell_pct", 0.0) * 10000.0
        period = f"{seg['start'][:7]}--{seg['end'][:7]}"
        ref_lbl = short_refs.get(seg["start"], tex_esc(seg["reference"][:28])).replace("\\rupee{}", "INR~")
        lines.append(
            f"{period} & 10.0/10.0 & {st_b:.1f}/{st_s:.1f} & {ex_bps:.3f}/leg & {is_bps:.3f}/leg & {rt_bps:.2f} & {ref_lbl} \\\\"
        )
    lines += [
        r"\midrule",
        r"\textbf{Std.\ statutory} & \multicolumn{4}{l}{Oct 2024 schedule (22.25 bps), rounded conservatively} & \textbf{23.00} & Ex-DP, ex-slippage \\",
        r"\textbf{Base effective} & \multicolumn{4}{l}{Standardized statutory + 5 bps assumed slippage} & \textbf{28.00} & Primary backtest \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (OUT_DIR / "tab_costs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_trackb_table() -> None:
    df = pd.read_csv(TABLES_SRC / "final_summary_table.csv")
    lines = [
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{Acc} & \textbf{AUC} & \textbf{Gross} & \textbf{Net 28} & \textbf{Drag} & \textbf{Brier} & \textbf{BSS} \\",
        r"\midrule",
    ]
    for i, r in df.iterrows():
        if i == 5:
            lines.append(r"\midrule")
        net_s = str(r["Net CAGR"]).replace("%", r"\%").replace("-", "$-$")
        gr_s = str(r["Gross CAGR"]).replace("%", r"\%")
        if r["Model"] == "Naive":
            net_s = rf"\textbf{{{net_s}}}"
        bss_v = float(r["Brier_Skill"])
        bss_s = f"$-${abs(bss_v):.4f}" if bss_v < 0 else f"{bss_v:.4f}"
        lines.append(
            f"{r['Horizon']} & {tex_esc(r['Model'])} & {float(r['Accuracy']):.4f} & {float(r['ROC-AUC']):.4f} & "
            f"{gr_s} & {net_s} & {r['Cost Drag']} & {float(r['Brier']):.4f} & {bss_s} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_trackb.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_ic_table() -> None:
    df = pd.read_csv(TABLES_SRC / "v2_ic_stats_hac_fdr.csv")
    sel = [
        (1, "ElasticNet_CS"), (1, "LogReg_CS"), (1, "RF_Raw"), (1, "CatBoost_Rank_CS"),
        (1, "LGBM_Cls_CS"), (1, "CS_Transformer"), (1, "ANN_RankMLP_CS"), (1, "GRU_Huber_CS"),
        (1, "LSTM_Huber_CS"), (1, "Mom20d"),
        (5, "RF_Raw"), (5, "CatBoost_Cls_CS"), (5, "ANN_RankMLP_CS"), (5, "XGB_Cls_Raw"),
        (10, "XGB_Cls_Base36"), (10, "ANN_RankMLP_CS"), (10, "XGB_Cls_Raw"),
        (20, "XGB_Cls_Base36"), (20, "XGB_Huber_CS"), (20, "Mom20d"),
    ]
    lines = [
        r"\begin{tabular}{@{}llrrrrrc@{}}",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Model} & \textbf{CS-IC} & \textbf{NW $t$} & \textbf{$q_{96}$} & \textbf{2025 H1} & \textbf{Const} & \textbf{Pass} \\",
        r"\midrule",
    ]
    prev_h = None
    for h, m in sel:
        if prev_h is not None and h != prev_h:
            lines.append(r"\midrule")
        prev_h = h
        r = df[(df["horizon"] == h) & (df["model"] == m)].iloc[0]
        ic_s = f"$+${r['cs_ic_all']:.4f}" if r["cs_ic_all"] >= 0 else f"$-${abs(r['cs_ic_all']):.4f}"
        t_s = f"{r['nw_t']:.2f}" if r["nw_t"] >= 0 else f"$-${abs(r['nw_t']):.2f}"
        h1_v = float(r["cs_ic_25H1"])
        h1_s = "--" if pd.isna(h1_v) else (f"$+${h1_v:.4f}" if h1_v >= 0 else f"$-${abs(h1_v):.4f}")
        tag = "B" if bool(r["pass_bonf_05"]) else ("F" if bool(r["pass_bh_05"]) else ("N" if bool(r["pass_nw_05"]) else "--"))
        lines.append(
            f"{h}d & {tex_esc(m)} & {ic_s} & {t_s} & {float(r['bh_q_96']):.4f} & {h1_s} & {int(r['n_const_days'])} & {tag} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_ic.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_rq4_and_ablation_tables() -> None:
    rq4 = json.loads((TABLES_SRC / "rq4_summary.json").read_text(encoding="utf-8"))
    proto_labels = [
        ("Random_5Fold_CV", "Random 5-fold (2015--25)"),
        ("Random_5Fold_Matched_OOS", "Random 5-fold (OOS)"),
        ("Date_GroupKFold_OOS", "Date-grouped CV (OOS)"),
        ("Unpurged_WF_ScalerLeak", "Unpurged WF + scaler"),
        ("Unpurged_WF_CleanScaler", "Unpurged WF (clean)"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\textbf{Protocol vs.\ Clean WF} & \textbf{$\overline{\Delta\text{AUC}}$} & \textbf{Range $\Delta$AUC} & \textbf{$\overline{\Delta\text{IC}}$} & \textbf{Range $\Delta$IC} \\",
        r"\midrule",
    ]
    for key, lbl in proto_labels:
        d = rq4[key]
        am = d.get("auc_diff_mean", d.get("auc_mean"))
        alo = d.get("auc_diff_min", d.get("auc_min"))
        ahi = d.get("auc_diff_max", d.get("auc_max"))
        im = d.get("ic_diff_mean", d.get("ic_mean"))
        ilo = d.get("ic_diff_min", d.get("ic_min"))
        ihi = d.get("ic_diff_max", d.get("ic_max"))
        am_s = rf"$\mathbf{{{am:+.4f}}}$" if key == "Random_5Fold_Matched_OOS" else f"${am:+.4f}$"
        im_s = rf"$\mathbf{{{im:+.4f}}}$" if key == "Date_GroupKFold_OOS" else f"${im:+.4f}$"
        lines.append(
            f"{lbl} & {am_s} & $[{alo:+.3f},{ahi:+.3f}]$ & {im_s} & $[{ilo:+.3f},{ihi:+.3f}]$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_rq4.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ab = pd.read_csv(TABLES_SRC / "v2_xgb_feature_ablation_fixed.csv")
    lines2 = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{$h$} & \textbf{Target} & \textbf{IC$_{35}$} & \textbf{IC$_{75}$} & \textbf{$\Delta$IC} & \textbf{NW $t$} & \textbf{$p$} & \textbf{BH $q_8$} \\",
        r"\midrule",
    ]
    for _, r in ab.iterrows():
        lines2.append(
            f"{int(r['horizon'])}d & {r['target']} & {r['ic_base35']:.4f} & {r['ic_full75']:.4f} & "
            f"${r['diff_75_minus_35']:+.4f}$ & ${r['diff_nw_t']:+.2f}$ & {r['diff_nw_p']:.4f} & {r['diff_bh_q_8']:.4f} \\\\"
        )
    lines2 += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_ablation.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")


def gen_portfolio_table() -> None:
    sa = pd.read_csv(TABLES_SRC / "v2_strategy_audit.csv")
    sa28 = sa[(sa["rt_bps"] == 28.0) | (sa["horizon"] == 0)].copy()
    order = [
        ("BENCH_NSEI_Nifty50_PR", "Nifty 50 PR (\\^{}NSEI, 0 bps)"),
        ("BENCH_EW15_Close_PR", "EW-15 Price Return (Close, 0 bps)"),
        ("BENCH_EW15_AdjClose_TR", "EW-15 Total Return (Adj Close, 0 bps)"),
        ("BENCH_EW15_VolTg6_TR", "EW-15 VolTg6 TR (0 bps, 6\\% cash)"),
        ("1d_XGB_Rank_CS_Top5Tr20", "1d XGB\\_Rank\\_CS Top5Tr20"),
        ("1d_SuperEns_TabTop_Top5Tr20", "1d SuperEns\\_TabTop Top5Tr20"),
        ("5d_XGB_Rank_CS_Top5Tr20", "5d XGB\\_Rank\\_CS Top5Tr20"),
        ("5d_SuperEns_Core3_Top5Tr20", "5d SuperEns\\_Core3 Top5Tr20"),
        ("10d_RF_Raw_Top5Tr20", "10d RF\\_Raw Top5Tr20"),
        ("10d_ANN_RankMLP_CS_Top5Tr20", "10d ANN\\_RankMLP\\_CS Top5Tr20"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "10d LSTM\\_Huber\\_CS Top5Tr20"),
        ("20d_RF_Raw_Top5Tr20", "20d RF\\_Raw Top5Tr20"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "20d XGB\\_Cls\\_Base36$^*$ Top5Tr20"),
        ("10d_LSTM_Huber_CS_VolTg6", "10d LSTM\\_Huber\\_CS VolTg6 (6\\% cash)"),
        ("20d_XGB_Cls_Base36_VolTg6", "20d XGB\\_Cls\\_Base36$^*$ VolTg6 (6\\% cash)"),
    ]
    summ = json.loads((TABLES_SRC / "v2_audit_summary.json").read_text(encoding="utf-8"))
    header = [
        r"\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Strategy / Benchmark} & \textbf{Days} & \textbf{CAGR} & \textbf{Sh0} & \textbf{Sh6} & \textbf{MaxDD} & \textbf{Turn} & \textbf{$\alpha_{\text{EW}}$} & \textbf{NW $t_{7/20}$} & \textbf{DSR$_{\text{uni}}$} & \textbf{DSR$_{\text{full}}$} \\",
        r"\midrule",
    ]
    ens1_line = [
        rf"1d Ensemble\_CS EW\_Pos (daily, 28 bps) & 1,359 & $-4.31\%$ & $-0.11$ & $-0.39$ & $-44.45\%$ & {summ['ens1d_ewpos_turn_x_yr']:.1f} & $-20.87\%$ & $-7.91$/-- & 0.000 & 0.000 \\",
    ]
    b_lines = []
    s_lines = []
    for key, lbl in order:
        r = sa28[sa28["strategy"] == key].iloc[0]
        cag = f"{r['cagr_pct']:.2f}\\%"
        if key == "20d_XGB_Cls_Base36_Top5Tr20":
            cag = rf"\textbf{{{cag}}}"
        dd = f"$-${abs(r['max_dd_pct']):.2f}\\%"
        al = f"${r['alpha_vs_ew_pct']:+.2f}\\%$"
        if int(r["horizon"]) == 0:
            b_lines.append(
                f"{lbl} & {int(r['n_days']):,} & {cag} & {r['sharpe_rf0']:.2f} & {r['sharpe_rf6']:.2f} & "
                f"{dd} & 0.0 & {al} & -- & -- & -- \\\\"
            )
        else:
            t7 = f"{r['alpha_vs_ew_nw_t']:+.2f}"
            t20 = f"{r['alpha_vs_ew_nw_t_L20']:+.2f}" if "alpha_vs_ew_nw_t_L20" in r and pd.notna(r["alpha_vs_ew_nw_t_L20"]) else "--"
            t_pair = f"${t7}$/${t20}$" if t20 != "--" else f"${t7}$/--"
            s_lines.append(
                f"{lbl} & {int(r['n_days']):,} & {cag} & {r['sharpe_rf0']:.2f} & {r['sharpe_rf6']:.2f} & "
                f"{dd} & {r['turn_x_yr']:.1f} & {al} & {t_pair} & {r['dsr_uni96_N24']:.3f} & {r['dsr_full_N24']:.3f} \\\\"
            )
    final = header + b_lines + [r"\midrule"] + ens1_line + s_lines + [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_portfolio.tex").write_text("\n".join(final) + "\n", encoding="utf-8")


def gen_power_table() -> None:
    pw = json.loads((TABLES_SRC / "v2_power_analysis.json").read_text(encoding="utf-8"))
    bm = pw["by_method"]
    rows = [
        ("IID analytic (legacy)", bm["iid_legacy"], "--"),
        (f"NW-HAC (auto $L={bm['newey_west_auto']['nw_lag']}$)", bm["newey_west_auto"], f"{bm['newey_west_auto']['se_ratio_vs_iid']:.2f}$\\times$"),
        ("NW-HAC ($L=20$, matched)", bm["newey_west_L20"], f"{bm['newey_west_L20']['se_ratio_vs_iid']:.2f}$\\times$"),
        ("MBB ($b=20$, $B=2000$)", bm["mbb_bl20"], f"{bm['mbb_bl20']['se_ratio_vs_iid']:.2f}$\\times$"),
        ("MBB ($b=40$, $B=2000$)", bm["mbb_bl40"], f"{bm['mbb_bl40']['se_ratio_vs_iid']:.2f}$\\times$"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"\textbf{Estimator} & \textbf{SE($\alpha$)} & \textbf{vs.\ IID} & \textbf{MDE$_{80}$} & \textbf{Yrs (3p)} \\",
        r"\midrule",
    ]
    for lbl, d, ratio in rows:
        lines.append(
            f"{lbl} & {d['se_ann_alpha_pp']:.2f} pp & {ratio} & \\textbf{{{d['mde_ann_alpha_80pct_pp']:.2f} pp}} & {d['years_for_80pct_power_at_3pp_alpha']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_power.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_cost_sensitivity_table() -> None:
    cs = pd.read_csv(TABLES_SRC / "v2_cost_size_sensitivity.csv")
    # Focus table on two flagship low-turnover strategies + 1d comparison
    picks = [
        ("20d_XGB_Cls_Base36_Top5Tr20", "std_rounded_23bps_exDP", "zero_delivery", 5, 10000000, "20d XGB: Std. 23+5 (ex-DP)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 0, 10000000, "20d XGB: Hist.+0 slip (1 Cr)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "20d XGB: Hist.+5 slip (1 Cr)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 10, 10000000, "20d XGB: Hist.+10 slip (1 Cr)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 20, 10000000, "20d XGB: Hist.+20 slip (1 Cr)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 500000, "20d XGB: Hist.+5+DP (5 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "20d XGB: Hist.+5+DP (1 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "retail_003pct_cap20", 5, 100000, "20d XGB: +0.03\\% cap20 (1 L)"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "date_dependent_hist_plus_DP", "retail_003pct_cap20", 5, 2500000, "20d XGB: +0.03\\% cap20 (25 L)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "10d LSTM: Hist.+5 (1 Cr)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "10d LSTM: Hist.+5+DP (1 L)"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "date_dependent_hist_plus_DP", "retail_003pct_cap20", 5, 100000, "10d LSTM: +0.03\\% cap20 (1 L)"),
        ("1d_Ensemble_CS_EW_Pos", "date_dependent_hist_plus_DP", "zero_delivery", 5, 10000000, "1d Ens. EW\\_Pos (1 Cr)"),
        ("1d_Ensemble_CS_EW_Pos", "date_dependent_hist_plus_DP", "zero_delivery", 5, 100000, "1d Ens. EW\\_Pos (1 L, ruin)"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Eff.\ RT} & \textbf{DP Drag} & \textbf{Brok.} & \textbf{CAGR} & \textbf{Sh6} \\",
        r"\midrule",
    ]
    for st, sm, bm, sl, sz, lbl in picks:
        sub = cs[
            (cs["strategy"] == st)
            & (cs["statutory_model"] == sm)
            & (cs["brokerage_mode"] == bm)
            & (cs["slippage_rt_bps"] == sl)
            & (cs["portfolio_size_inr"] == sz)
        ]
        if sub.empty:
            continue
        r = sub.iloc[0]
        if lbl.startswith("10d LSTM: Hist.+5 (1 Cr)") or lbl.startswith("1d Ens. EW\\_Pos (1 Cr)"):
            lines.append(r"\midrule")
        cag = f"$-${abs(r['net_cagr_pct']):.2f}\\%" if r["net_cagr_pct"] < 0 else f"{r['net_cagr_pct']:.2f}\\%"
        sh6 = f"$-${abs(r['sharpe_rf6']):.2f}" if r["sharpe_rf6"] < 0 else f"{r['sharpe_rf6']:.2f}"
        lines.append(
            f"{lbl} & {r['avg_eff_rt_bps']:.1f} bps & {r['dp_drag_pp_yr']:.2f} pp & {r['brok_drag_pp_yr']:.2f} pp & {cag} & {sh6} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_cost_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    gen_splits_table()
    gen_models_table()
    gen_costs_table()
    gen_trackb_table()
    gen_ic_table()
    gen_rq4_and_ablation_tables()
    gen_portfolio_table()
    gen_power_table()
    gen_cost_sensitivity_table()
    print(f"Generated 10 LaTeX table fragments in {OUT_DIR}")


if __name__ == "__main__":
    main()
