import base64
from pathlib import Path
import markdown


def get_base64_image(image_path: Path) -> str:
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def fig_block(figures_dir: Path, filename: str, alt: str, caption: str) -> str:
    path = figures_dir / filename
    if not path.is_file():
        return ""
    b64 = get_base64_image(path)
    return (
        f'<div class="figure">'
        f'<img src="data:image/png;base64,{b64}" alt="{alt}">'
        f'<p class="caption">{caption}</p>'
        f"</div>"
    )


def inject_after_heading(html: str, heading_text: str, snippet: str, required: bool = True) -> str:
    for tag in ("h2", "h3"):
        target = f"<{tag}>{heading_text}</{tag}>"
        if target in html:
            return html.replace(target, target + "\n" + snippet, 1)
    if required:
        raise ValueError(f"Heading not found in rendered HTML: {heading_text!r}")
    return html


def main():
    project_root = Path(__file__).resolve().parent
    report_path = project_root / "reports" / "final_research_report.md"
    figures_dir = project_root / "results" / "figures"
    out_html = project_root / "NSE_Stock_Prediction_Research_Report.html"

    with open(report_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

    # Track B (Pre-Fix 44-Feat Baseline, re-evaluated at 28 bps RT) figures
    html_body = inject_after_heading(
        html_body,
        "4. Track B: Predictive Performance &amp; Calibration (Unpurged Legacy 44-Feat Baseline)",
        fig_block(
            figures_dir,
            "fig1_model_accuracy_auc.png",
            "Track B Accuracy & AUC",
            "Figure 1 (Track B): Accuracy and ROC-AUC across 1-day and 5-day horizons (mean ± std, 6 splits).",
        )
        + fig_block(
            figures_dir,
            "fig8_regression_metrics.png",
            "Track B Probabilistic Calibration Metrics",
            "Figure 2 (Track B): Proper probabilistic calibration metrics (Brier Score, LogLoss, Brier Skill, 10-bin ECE) across 1-day and 5-day horizons.",
        ),
    )

    html_body = inject_after_heading(
        html_body,
        "5. Track B: Trading Performance &amp; Cost Sensitivity (28 bps Effective RT)",
        fig_block(
            figures_dir,
            "fig2_net_cagr_comparison.png",
            "Track B Gross vs Net CAGR",
            "Figure 3 (Track B): Gross vs Net CAGR after corrected 28 bps NSE delivery effective round-trip costs (23 bps statutory both-side STT + 5 bps slippage).",
        )
        + fig_block(
            figures_dir,
            "fig7_equity_curves.png",
            "Track B Equity Curves",
            "Figure 4 (Track B): Net equity curves (1-day horizon, 28 bps RT) across 6 walk-forward splits (B&amp;H ≈ Naive; note 2020 COVID crash exceeds −37% despite −14.25% 6-split gross DD average).",
        )
        + fig_block(
            figures_dir,
            "fig3_cost_sensitivity.png",
            "Track B Cost Sensitivity",
            "Figure 5 (Track B): Transaction cost sensitivity sweep (0–50 bps RT, highlighting 23 bps statutory &amp; 28 bps effective RT).",
        ),
    )

    shap_row = (
        '<div class="figure-row">'
        + fig_block(figures_dir, "fig4_shap_importance_1d.png", "SHAP 1d", "Figure 6a: Reproducible 75-feature Fixed-150 SHAP Top 20 (1-day, raw direction).")
        + fig_block(figures_dir, "fig5_shap_importance_5d.png", "SHAP 5d", "Figure 6b: Reproducible 75-feature Fixed-150 SHAP Top 20 (5-day, raw direction).")
        + "</div>"
        + fig_block(
            figures_dir,
            "fig6_feature_stability.png",
            "Feature Stability",
            "Figure 7: 75-feature Fixed-150 SHAP ranking stability (raw direction, Spearman r &amp; tie-corrected Kendall's W) across retraining splits.",
        )
    )
    html_body = inject_after_heading(html_body, "6. Reproducible Feature Importance (SHAP, 75 Features, Fixed 150 Trees)", shap_row)

    # Track A (Upgraded v2 75-Feat Cross-Sectional Suite) figures
    html_body = inject_after_heading(
        html_body,
        "7. Track A (v2): Cross-Sectional Predictive Evaluation (24 Base Models, 96 Tests)",
        fig_block(
            figures_dir,
            "v2_fig1_cs_ic_comparison.png",
            "v2 CS-IC Comparison",
            "v2 Figure 1: Pooled daily cross-sectional Spearman IC with Newey–West HAC 95% CIs across all 24 base models; * = BH-FDR q &lt; 0.05 (96 tests), † = partial early-stop collapse.",
        )
        + fig_block(
            figures_dir,
            "v2_fig2_nn_loss_ablation.png",
            "v2 Neural Ablation",
            "v2 Figure 2: Neural architecture overview (uncontrolled cross-notebook) and controlled A/B loss ablation on identical 13,633-param ResMLP.",
        )
        + fig_block(
            figures_dir,
            "v2_fig3_cross_family_corr.png",
            "v2 Cross-Family Rank Correlation",
            "v2 Figure 3: Tabular vs neural Spearman prediction rank correlation at 1d and 10d horizons (lower = more diverse).",
        )
        + fig_block(
            figures_dir,
            "v2_fig4_acc_cs_vs_raw.png",
            "v2 Base Rate Skew",
            "v2 Figure 4: OOS (2020–2025 H1) structural target skew (Panel A: pooled rows) and 20-day acc_raw vs acc_cs side-by-side (Panel B: unweighted mean of 6 splits; split_6_final is half-year).",
        ),
    )

    html_body = inject_after_heading(
        html_body,
        "8. Track A (v2): Post-Cost Trading Audit (28 bps RT, One-Way Turnover, Dynamic Multi-Pool DSR)",
        fig_block(
            figures_dir,
            "v2_fig5_equity_curves_v2.png",
            "v2 Equity Curves",
            "v2 Figure 5: Daily MTM equity curves at 28 bps RT (rf = 6%), aligned to h=10 window (2020-01-01 to 2025-06-13, n=1,350), showing EW-15 TR, EW-15 PR (ex-dividends), ^NSEI PR, and 1d Ensemble_CS EW_Pos (−4.6% / Sh6 −0.41 vs −4.31% / Sh6 −0.39 on h=1 1,359d window).",
        )
        + fig_block(
            figures_dir,
            "v2_fig6_strategy_risk_return.png",
            "v2 Risk-Return Frontier",
            "v2 Figure 6: Tie-fair post-cost risk–return frontier across NB04+05+06 models († = partial early-stop collapse; incl. EW-15 + VolTg 0 bps / 6% cash control) and controlled fixed-model turnover test.",
        ),
    )

    html_body = inject_after_heading(
        html_body,
        "9. Regime, Horizon &amp; Decoupled 6-Protocol RQ4 Leakage Ablation",
        fig_block(
            figures_dir,
            "v2_fig7_regime_analysis.png",
            "v2 Regime Analysis",
            "v2 Figure 7: 1-day CS-IC by market volatility regime (±1.96 NW SE; naive Q p &lt; 0.05: 2/60, q &lt; 0.05: 0/60; MBB joint Wald p/q reported in Section 9) and matched market-vol regime-year confounding.",
        )
        + fig_block(
            figures_dir,
            "v2_fig8_rq4_leakage_ablation.png",
            "RQ4 Leakage Ablation",
            "v2 Figure 8: Decoupled 6-protocol RQ4 leakage ablation (incl. Random 5-Fold matched strictly to 2020–2025 H1 OOS and Date-GroupKFold blocking same-date cross-stock leakage) for ROC-AUC and CS-IC across 1d–20d.",
        ),
    )

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NSE Horizon- &amp; Regime-Specific ML — Audited Research Report</title>
    <style>
        :root {{
            --bg-color: #f9f9fb;
            --text-color: #24292f;
            --link-color: #0969da;
            --border-color: #d8dee4;
            --code-bg: #f6f8fa;
            --table-header-bg: #f6f8fa;
            --accent-color: #1f2328;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            line-height: 1.6;
            color: var(--text-color);
            background-color: var(--bg-color);
            max-width: 1120px;
            margin: 0 auto;
            padding: 36px 20px;
        }}
        .container {{
            background: #ffffff;
            padding: 46px 50px;
            border-radius: 10px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        }}
        h1, h2, h3, h4 {{
            color: var(--accent-color);
            margin-top: 24px;
            margin-bottom: 14px;
            font-weight: 600;
            line-height: 1.25;
        }}
        h1 {{ font-size: 1.9em; padding-bottom: 0.35em; border-bottom: 1px solid var(--border-color); text-align: center; }}
        h2 {{ font-size: 1.42em; padding-bottom: 0.3em; border-bottom: 1px solid var(--border-color); margin-top: 38px; }}
        h3 {{ font-size: 1.15em; }}
        p {{ margin: 0 0 14px 0; }}
        code {{ background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 0.88em; }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin-bottom: 22px;
            font-size: 0.86em;
            display: block;
            overflow-x: auto;
        }}
        table th, table td {{
            padding: 8px 11px;
            border: 1px solid var(--border-color);
            text-align: left;
            white-space: nowrap;
        }}
        table th {{ background-color: var(--table-header-bg); font-weight: 600; }}
        table tr:nth-child(even) {{ background-color: #fafbfc; }}
        blockquote {{
            color: #4b5563;
            border-left: 4px solid #d0d7de;
            margin: 0 0 16px 0;
            background: #f6f8fa;
            padding: 10px 16px;
            border-radius: 4px;
        }}
        hr {{ height: 1px; background-color: var(--border-color); border: 0; margin: 28px 0; }}
        .figure {{ margin: 26px 0; text-align: center; }}
        .figure img {{
            max-width: 100%;
            height: auto;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        }}
        .caption {{ font-size: 0.84em; color: #57606a; margin-top: 8px; font-style: italic; }}
        .figure-row {{ display: flex; gap: 18px; justify-content: space-between; align-items: flex-start; }}
        .figure-row .figure {{ width: 49%; margin: 10px 0; }}
        @media (max-width: 820px) {{
            .figure-row {{ flex-direction: column; }}
            .figure-row .figure {{ width: 100%; }}
            .container {{ padding: 24px 18px; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        {html_body}
    </div>
</body>
</html>
"""

    embedded_count = html_template.count("data:image/png;base64,")
    assert embedded_count == 16, f"Expected 16 embedded PNG figures, found {embedded_count}"
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_template)

    print(f"Successfully created self-contained HTML report at: {out_html} ({embedded_count}/16 figures embedded)")


if __name__ == "__main__":
    main()
