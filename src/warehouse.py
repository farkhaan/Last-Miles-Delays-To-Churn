"""Relational DuckDB warehouse builder for the Olist dataset.

Loads raw CSVs into normalized raw_* tables, executes sql/analytics_views.sql,
and exports the leakage-free customer-level cohort table to Parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd

from src.ingest import load_config

LOGGER = logging.getLogger(__name__)

TABLE_MAPPING = {
    "raw_orders": "olist_orders_dataset.csv",
    "raw_customers": "olist_customers_dataset.csv",
    "raw_order_items": "olist_order_items_dataset.csv",
    "raw_order_payments": "olist_order_payments_dataset.csv",
    "raw_order_reviews": "olist_order_reviews_dataset.csv",
    "raw_products": "olist_products_dataset.csv",
    "raw_sellers": "olist_sellers_dataset.csv",
    "raw_geolocation": "olist_geolocation_dataset.csv",
    "raw_category_translation": "product_category_name_translation.csv",
}


def build_warehouse(config_path: Path | str = "config.yaml") -> pd.DataFrame:
    """Populate DuckDB raw tables, create SQL views, and return cohort DataFrame."""
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent
    raw_dir = root / cfg["data"]["raw_dir"]
    processed_dir = root / cfg["data"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    db_path = root / cfg["data"]["duckdb_path"]
    sql_path = root / "sql" / "analytics_views.sql"

    con = duckdb.connect(str(db_path))
    try:
        for table_name, filename in TABLE_MAPPING.items():
            csv_path = (raw_dir / filename).resolve().as_posix()
            con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS "
                f"SELECT * FROM read_csv_auto('{csv_path}', header=true, ignore_errors=false);"
            )
            cnt = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            LOGGER.info("Loaded %-26s (%d rows)", table_name, cnt)

        sql_script = sql_path.read_text(encoding="utf-8")
        con.execute(sql_script)
        cohort_df = con.execute("SELECT * FROM v_customer_cohort").df()
    finally:
        con.close()

    out_parquet = processed_dir / "customer_cohort.parquet"
    cohort_df.to_parquet(out_parquet, index=False)
    LOGGER.info("Exported cohort table (%d unique customers) to %s", len(cohort_df), out_parquet)
    return cohort_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    build_warehouse()
