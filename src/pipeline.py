"""
pipeline.py — Master Pipeline Runner
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Executes the local analysis pipeline in logical chronological order:
  1.  Data Loader & Audit         (src/data_loader.py)
  2.  Target Construction         (src/target_engineering.py)
  3.  Feature Engineering         (src/feature_engineering.py)
  4.  Market Regime Detection     (src/regime_detection.py)
  5.  Validation Framework        (src/walk_forward_validation.py)
  6.  Backtesting & Costs         (src/portfolio_backtest.py)         [Track B]
  7.  Robustness & Sensitivity    (src/robustness_analysis.py)        [Track B]
  8.  SHAP Explainability         (src/shap_explainability.py)        [75-feat Raw+CS]
  9.  Regression & Calibration    (src/regression_metrics.py)         [Track B]
  10. Fixed-Tree XGB Ablation     (src/ablation_xgb_fixed.py)         [Track A]
  11. RQ4 Leakage Ablation        (src/rq4_leakage_ablation.py)       [Track A]
  12. v2 Comprehensive Audit      (src/v2_comprehensive_analysis.py)  [Track A]
  13. v2 Figures                  (src/generate_v2_figures.py)        [Track A]
  14. Reports & Visualizations    (src/report_generator.py)
  15. Standalone HTML Report      (build_html_report.py)

Note: Track A deep-learning artifacts (`notebooks/04`, `notebooks/06`) require
optional/Kaggle packages (`tensorflow`, `catboost`). Local Track A tabular
retraining lives in `src/train_upgraded_models.py` (invoke directly or via
`--step train_upgraded_models`; excluded from the default run-all sequence).

Usage:
  python src/pipeline.py                          # Run entire pipeline
  python src/pipeline.py --step portfolio_backtest # Run single step
"""

import sys
import json
import time
import platform
import subprocess
import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("pipeline")

STEPS = [
    ("data_loader",               "src.data_loader",               "Stage 1: Data Acquisition & Audit"),
    ("target_engineering",        "src.target_engineering",        "Stage 2a: Target Construction"),
    ("feature_engineering",       "src.feature_engineering",       "Stage 2b: Feature Engineering"),
    ("regime_detection",          "src.regime_detection",          "Stage 3: Market Regime Detection"),
    ("walk_forward_validation",   "src.walk_forward_validation",   "Stage 4: Walk-Forward Validation Setup"),
    ("portfolio_backtest",        "src.portfolio_backtest",        "Stage 5: Track B Backtesting & Trading Costs"),
    ("robustness_analysis",       "src.robustness_analysis",       "Stage 6: Track B Robustness & Sensitivity"),
    ("shap_explainability",       "src.shap_explainability",       "Stage 7: SHAP Feature Importance (75-feat Raw+CS)"),
    ("regression_metrics",        "src.regression_metrics",        "Stage 8: Track B Calibration & Regression Metrics"),
    ("ablation_xgb_fixed",        "src.ablation_xgb_fixed",        "Stage 9: Track A Fixed-Tree XGB Feature Ablation"),
    ("rq4_leakage_ablation",      "src.rq4_leakage_ablation",      "Stage 10: Track A 6-Protocol RQ4 Leakage Ablation"),
    ("v2_comprehensive_analysis", "src.v2_comprehensive_analysis", "Stage 11: Track A v2 Comprehensive Audit"),
    ("generate_v2_figures",       "src.generate_v2_figures",       "Stage 12: Track A v2 Figures (v2_fig1..8)"),
    ("report_generator",          "src.report_generator",          "Stage 13: Track B Figures & Final Markdown Report"),
    ("build_html_report",         "build_html_report",             "Stage 14: Self-Contained HTML Report Compiler"),
]

OPTIONAL_STEPS = [
    ("train_upgraded_models",     "src.train_upgraded_models",     "Optional: Local NB05 Tabular Retraining (15 models)"),
]

# Aliases for backward compatibility
STEP_ALIASES = {
    "targets": "target_engineering",
    "features": "feature_engineering",
    "regimes": "regime_detection",
    "validation": "walk_forward_validation",
    "backtest": "portfolio_backtest",
    "robustness": "robustness_analysis",
    "explainability": "shap_explainability",
    "ablation": "ablation_xgb_fixed",
    "rq4": "rq4_leakage_ablation",
    "v2_audit": "v2_comprehensive_analysis",
    "v2_figures": "generate_v2_figures",
    "html": "build_html_report",
}


def run_step(step_name: str, module_path: str, description: str):
    logger.info("=" * 70)
    logger.info("STARTING STEP: %s (%s)", step_name, description)
    logger.info("=" * 70)
    try:
        module = __import__(module_path, fromlist=["main"])
        if hasattr(module, "main"):
            module.main()
        else:
            logger.warning("Module %s does not define main(), skipping direct invocation.", module_path)
        logger.info("SUCCESS: Step %s completed.", step_name)
    except Exception as e:
        logger.error("FAILED: Step %s raised exception: %s", step_name, e, exc_info=True)
        raise


def _write_experiment_log(steps_run: list[dict], total_sec: float):
    log_dir = PROJECT_ROOT / "results" / "experiment_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        git_sha = "unknown"
    pkgs = {}
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "lightgbm", "torch", "shap", "matplotlib"):
        try:
            mod = __import__(pkg)
            pkgs[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            pkgs[pkg] = "not_installed"
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_head": git_sha,
        "packages": pkgs,
        "total_runtime_sec": round(total_sec, 2),
        "steps": steps_run,
    }
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = log_dir / f"run_{ts_tag}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved experiment log: %s", out_path)


def main():
    all_steps = STEPS + OPTIONAL_STEPS
    step_choices = [s[0] for s in all_steps] + list(STEP_ALIASES.keys())
    parser = argparse.ArgumentParser(description="Run the NSE ML project pipeline.")
    parser.add_argument(
        "--step",
        choices=step_choices,
        help="Run a specific pipeline step instead of the full pipeline.",
    )
    args = parser.parse_args()

    t_start = time.time()
    steps_log = []
    if args.step:
        target_step = STEP_ALIASES.get(args.step, args.step)
        for name, mod, desc in all_steps:
            if name == target_step:
                t0 = time.time()
                run_step(name, mod, desc)
                steps_log.append({"step": name, "runtime_sec": round(time.time() - t0, 2), "status": "ok"})
                break
    else:
        logger.info("Starting full pipeline execution (%d steps)...", len(STEPS))
        for name, mod, desc in STEPS:
            t0 = time.time()
            run_step(name, mod, desc)
            steps_log.append({"step": name, "runtime_sec": round(time.time() - t0, 2), "status": "ok"})
        logger.info("All pipeline steps completed successfully!")
    _write_experiment_log(steps_log, time.time() - t_start)


if __name__ == "__main__":
    main()
