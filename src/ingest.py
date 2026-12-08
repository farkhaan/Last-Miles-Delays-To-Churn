"""Idempotent data ingestion for the Olist Brazilian E-Commerce dataset.

Downloads the 9 relational CSV files from the official Olist GitHub repository
(with a community mirror fallback), verifies non-empty schemas, and logs
dataset checksums and row counts for full reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

LOGGER = logging.getLogger(__name__)


def load_config(config_path: Path | str = "config.yaml") -> dict[str, Any]:
    """Load YAML project configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream-download a URL to a destination path atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)


def ingest_olist(
    config_path: Path | str = "config.yaml",
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Download and validate all Olist CSV tables into data/raw/.

    Returns a manifest mapping table filename -> {rows, cols, sha256, source_url}.
    """
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent
    raw_dir = root / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    primary_base = cfg["data"]["primary_base_url"].rstrip("/")
    fallback_base = cfg["data"]["fallback_base_url"].rstrip("/")
    tables: list[str] = cfg["data"]["tables"]

    manifest_path = root / cfg["data"]["processed_dir"] / "data_manifest.json"
    if not force and manifest_path.exists():
        all_present = all((raw_dir / t).exists() and (raw_dir / t).stat().st_size > 0 for t in tables)
        if all_present:
            LOGGER.info("All %d raw CSV tables cached; skipping re-verification (use --force-download to refresh).", len(tables))
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)

    manifest: dict[str, dict[str, Any]] = {}
    for filename in tables:
        dest = raw_dir / filename
        source_url = "local_cache"

        if force or not dest.exists() or dest.stat().st_size == 0:
            urls_to_try = [f"{primary_base}/{filename}", f"{fallback_base}/{filename}"]
            last_err: Exception | None = None
            for url in urls_to_try:
                try:
                    LOGGER.info("Downloading %s ...", url)
                    download_file(url, dest)
                    source_url = url
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    LOGGER.warning("Failed %s: %s", url, exc)
            else:
                raise RuntimeError(
                    f"Could not download {filename} from any mirror: {last_err}"
                )

        df = pd.read_csv(dest)
        manifest[filename] = {
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "sha256": sha256_file(dest),
            "source_url": source_url,
        }
        LOGGER.info(
            "Verified %-42s | %7d rows | %2d cols",
            filename,
            len(df),
            df.shape[1],
        )

    manifest_path = root / cfg["data"]["processed_dir"] / "data_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    ingest_olist()
