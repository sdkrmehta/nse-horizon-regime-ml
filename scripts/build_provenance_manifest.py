"""Generate SHA-256 provenance manifest for datasets, configs, artifacts, results, and environment."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(rel: str) -> dict:
    p = ROOT / rel
    if not p.is_file():
        return {"path": rel, "exists": False}
    return {
        "path": rel,
        "exists": True,
        "size_bytes": p.stat().st_size,
        "sha256": sha256_file(p),
    }


def main() -> None:
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_head, git_branch = "unknown", "unknown"

    pkgs = {}
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "torch", "shap", "matplotlib", "seaborn", "yaml", "yfinance", "pytest"):
        try:
            mod = __import__(pkg)
            pkgs[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            pkgs[pkg] = "not_installed"

    tracked_files = [
        "configs/experiment.yaml",
        "configs/models.yaml",
        "configs/costs.yaml",
        "data/raw/download_metadata.json",
        "data/processed/all_stocks_ohlcv.csv",
        "data/processed/features_targets.csv",
        "data/processed/feature_list.txt",
        "data/processed/validation_audit.json",
        "artifacts/upgraded_models/predictions_all_splits.csv",
        "artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv",
        "artifacts/upgraded_models/notebook-5/upgraded_tabular_models_artifacts/predictions_all_splits.csv",
        "artifacts/upgraded_models/notebook-6/predictions_all_splits.csv",
        "artifacts/upgraded_models/strategy_grid.csv",
        "artifacts/upgraded_models/cross_family_strategy_grid.csv",
        "artifacts/upgraded_models/mega_ensemble/mega_strategy_grid.csv",
        "artifacts/kaggle/tabular_ml_models/predictions_all_splits.csv",
        "artifacts/kaggle/lstm_sequence_models/lstm_predictions_all_splits.csv",
        "results/tables/v2_ic_stats_hac_fdr.csv",
        "results/tables/v2_strategy_audit.csv",
        "results/tables/v2_power_analysis.json",
        "results/tables/v2_cost_size_sensitivity.csv",
        "results/tables/v2_model_ensemble_inventory.csv",
        "results/tables/v2_regime_analysis.csv",
        "results/tables/v2_regime_conditional_routing.csv",
        "results/tables/v2_horizon_ranking.csv",
        "results/tables/v2_xgb_feature_ablation_fixed.csv",
        "results/tables/v2_collapse_diagnostics.csv",
        "results/tables/rq4_leakage_ablation.csv",
        "results/tables/rq4_boundary_effect.csv",
        "results/tables/rq4_summary.json",
        "results/tables/explainability_summary.json",
        "results/tables/final_summary_table.csv",
        "results/tables/regression_metrics_pooled.csv",
        "results/tables/v2_audit_summary.json",
        "results/tables/v2_o2o_primary_audit.csv",
        "results/tables/v2_o2o_power_analysis.json",
        "results/tables/v2_o2o_cost_size_sensitivity.csv",
        "results/tables/v2_ic_stats_by_fdr.csv",
        "results/tables/v2_regime_analysis_by_fdr.csv",
        "results/tables/v2_dsr_pools_neff.json",
        "results/tables/v2_data_funnel_and_nsei_audit.json",
        "configs/nsei_muhurat_2020_11_14_patch.json",
        "results/tables/v3_data_funnel_muhurat_audit.json",
        "results/tables/v3_c2c_vs_o2o_ic_96.csv",
        "results/tables/v3_pool_510_o2o.csv",
        "results/tables/v3_dsr_pools_o2o.json",
        "results/tables/v3_o2o_primary_audit.csv",
        "results/tables/v3_regime_routing_o2o.csv",
        "results/tables/v3_o2o_power_analysis.json",
        "results/tables/v3_o2o_cost_size_sensitivity.csv",
        "my_rp/ieee_paper_final/research_paper_final.pdf",
        "my_rp/ieee_paper_final/supplementary.pdf",
    ]

    manifest = {
        "schema_version": "1.2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": git_branch,
        "git_head": git_head,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "random_seeds": {
            "primary_config_seed": 42,
            "xgb_ablation_seeds": [42, 101, 202],
            "nb04_rnn_seeds": [42, 101, 202],
            "nb06_neural_seeds": 5,
            "mbb_regime_wald_seed_formula": "42 + horizon",
            "mbb_power_bl20_seed": 42,
            "mbb_power_bl40_seed": 43,
        },
        "packages": pkgs,
        "dataset_version": "yahoo_finance_yfinance_1.7.0_2015-01-01_to_2025-06-27",
        "provenance_notes": [
            "Archived NB04 (notebook-4/predictions_all_splits (1).csv) and NB06 (notebook-6/predictions_all_splits.csv) predate post-audit code patches (NB04 inner_tr median imputation + rv_med_tr; NB06 scipy.stats.rankdata Spearman) and were NOT retrained locally (tensorflow/catboost unavailable on Python 3.14 Windows CPU).",
            "Local NB05 predictions (artifacts/upgraded_models/predictions_all_splits.csv) are used by v2_comprehensive_analysis.py; Kaggle NB05 copy is preserved separately for provenance.",
            "Track B predictions under artifacts/kaggle/ are legacy unpurged outputs (zero purge/embargo) retained as read-only provenance; patched notebooks/01-03 cannot reproduce them verbatim.",
            "Prediction CSVs under artifacts/upgraded_models/**/predictions_all_splits*.csv are gitignored due to GitHub file-size limits (20-107 MB each); store via Zenodo/Git LFS/Kaggle release for full fresh-clone reproduction.",
        ],
        "files": [file_entry(rel) for rel in tracked_files],
    }

    out = ROOT / "results/tables/provenance_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(manifest['files'])} entries, "
          f"{sum(1 for e in manifest['files'] if e['exists'])} present)")


if __name__ == "__main__":
    main()
