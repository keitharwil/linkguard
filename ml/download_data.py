"""Download the UCI PhiUSIIL Phishing URL dataset (ID 967) to ml/data/.

Security & Academic Integrity Note:
    This script ONLY fetches the benchmark dataset archive from the UCI Machine
    Learning Repository API via the official ``ucimlrepo`` library. It NEVER
    fetches, pings, curls, or opens any URL listed inside the dataset.

Why the raw CSV is gitignored:
    The PhiUSIIL dataset is ~235k rows (tens of megabytes). Keeping raw data
    out of Git keeps repository clones fast and clean while this script makes
    data acquisition reproducible on any machine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

import pandas as pd

# UCI Machine Learning Repository identifier for:
# "PhiUSIIL Phishing URL (Website)" — Prasad & Chandra (2023), CC BY 4.0.
DATASET_ID = 967

# Resolve paths relative to this script so it works from any working directory
# on Windows (PowerShell / Git Bash) and Linux.
ML_DIR = Path(__file__).resolve().parent
DATA_DIR = ML_DIR / "data"
OUTPUT_CSV = DATA_DIR / "phiusiil_raw.csv"


def _combine_uci_tables(dataset: object) -> pd.DataFrame:
    """Merge UCI ``ids``, ``features``, and ``targets`` without duplicate columns.

    Why we merge all three:
        ``ucimlrepo`` splits identifier columns (such as ``FILENAME`` or ``URL``),
        feature columns, and target columns (``label``) into separate DataFrames.
        Step 1's audit must inspect ALL original columns together to verify
        leakage proxies, duplicates, and label polarity.
    """
    data = getattr(dataset, "data", None)
    if data is None:
        raise ValueError("UCI response did not include a 'data' payload.")

    parts: list[pd.DataFrame] = []
    seen_columns: set[str] = set()

    for attr_name in ("ids", "features", "targets"):
        table = getattr(data, attr_name, None)
        if table is None or not isinstance(table, pd.DataFrame) or table.empty:
            continue

        # Preserve exact column order while preventing duplicate column names
        # if UCI returns an overlapping column across sections.
        unique_cols = [col for col in table.columns if col not in seen_columns]
        if unique_cols:
            parts.append(table[unique_cols].reset_index(drop=True))
            seen_columns.update(unique_cols)

    if not parts:
        raise ValueError("UCI dataset payload contained no tabular columns.")

    return pd.concat(parts, axis=1)


def download_dataset(output_path: Path, force: bool = False) -> int:
    """Fetch dataset ID 967 via ucimlrepo and write it as UTF-8 CSV."""
    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(
            f"[skip] Raw dataset already exists at {output_path} "
            f"({size_mb:.2f} MB). Pass --force to re-download."
        )
        return 0

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        print(
            "[error] 'ucimlrepo' is not installed in this Python environment.\n"
            "        Activate .venv and install backend/requirements.txt first:\n"
            "        .\\.venv\\Scripts\\python.exe -m pip install -r backend/requirements.txt\n"
            f"        Details: {exc}",
            file=sys.stderr,
        )
        return 1

    print(f"[info] Fetching UCI dataset ID {DATASET_ID} (PhiUSIIL Phishing URL)...")
    try:
        dataset = fetch_ucirepo(id=DATASET_ID)
    except (HTTPError, URLError, ConnectionError, TimeoutError, OSError) as exc:
        print(
            "[error] Network/connection failure while downloading from UCI ML Repository.\n"
            "        If you are offline or behind a restrictive firewall:\n"
            "          1. Check your internet connection and retry this script.\n"
            "          2. Alternatively, download the PhiUSIIL Phishing URL CSV manually\n"
            "             from https://archive.ics.uci.edu/dataset/967 and place it at:\n"
            f"             {output_path}\n"
            f"        Details: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:  # noqa: BLE001 — surface clear guidance for ucimlrepo errors
        print(
            "[error] Failed to retrieve UCI PhiUSIIL dataset via ucimlrepo.\n"
            "        The UCI API may be temporarily unavailable or the machine may be offline.\n"
            f"        Manual fallback path: {output_path}\n"
            f"        Details: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    try:
        df = _combine_uci_tables(dataset)
    except ValueError as exc:
        print(f"[error] Could not assemble dataset table: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Write UTF-8 without pandas index column so audit counts match true columns.
    df.to_csv(output_path, index=False, encoding="utf-8")

    metadata = getattr(dataset, "metadata", {}) or {}
    dataset_name = metadata.get("name", "PhiUSIIL Phishing URL")
    target_cols = (
        list(dataset.data.targets.columns)
        if getattr(dataset.data, "targets", None) is not None
        else []
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)

    print(f"[ok] Saved '{dataset_name}' (UCI ID {DATASET_ID}) to {output_path}")
    print(f"     Rows: {len(df):,} | Columns: {len(df.columns)} | Size: {size_mb:.2f} MB")
    print(f"     Target column(s): {target_cols}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download UCI PhiUSIIL Phishing URL dataset (ID 967) to ml/data/phiusiil_raw.csv."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite ml/data/phiusiil_raw.csv even if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return download_dataset(OUTPUT_CSV, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
