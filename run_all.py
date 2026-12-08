"""End-to-end orchestrator: ingest -> warehouse -> features -> modeling -> plots."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.features import run_feature_pipeline
from src.ingest import ingest_olist
from src.modeling import run_all_models
from src.plots import generate_figures
from src.warehouse import build_warehouse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Last-Mile Delays to Churn pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw CSVs.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg_path = Path(args.config).resolve()
    ingest_olist(cfg_path, force=args.force_download)
    build_warehouse(cfg_path)
    run_feature_pipeline(cfg_path)
    run_all_models(cfg_path)
    generate_figures(cfg_path)


if __name__ == "__main__":
    main()
