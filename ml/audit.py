"""Offline audit script for the UCI PhiUSIIL Phishing URL dataset (ID 967).

What this script produces:
    Writes ``backend/artifacts/audit_report.json`` with strictly computed,
    reproducible facts from ``ml/data/phiusiil_raw.csv``:
      - row/column counts, exact column list, dtypes, and missing value counts
      - class counts confirming PhiUSIIL's inverted polarity (label=1 legitimate,
        label=0 phishing -> inverted to is_phishing = 1 - label)
      - exact duplicate rows, duplicate URLs, conflicting-label URLs, and
        duplicate/cross-class domains (critical for leakage-free splitting!)
      - exact URLSimilarityIndex distribution per class + trivial-rule accuracy
        to quantitatively PROVE target leakage
      - raw URL prefix/structure rates per class (https://, http://, ://www.,
        trailing '/') to catch dataset collection / formatting shortcuts
      - full column categorization separating URL-string vs webpage-only columns

Strict Offline Safety Guarantee:
    This script NEVER fetches, pings, curls, or opens any URL from the dataset.
    Domain parsing uses ``tldextract.TLDExtract(suffix_list_urls=())`` so it
    relies solely on the bundled Public Suffix List snapshot with zero network I/O.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import tldextract

# Resolve paths relative to repository root so script works from any directory.
ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
RAW_CSV_PATH = ML_DIR / "data" / "phiusiil_raw.csv"
ARTIFACTS_DIR = REPO_ROOT / "backend" / "artifacts"
REPORT_PATH = ARTIFACTS_DIR / "audit_report.json"

# Known PhiUSIIL column groups.
# Any unexpected column found in the CSV is placed in 'uncategorized' so we
# never silently drop or misclassify schema changes.
IDENTIFIER_AND_RAW_COLS = {
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
}

TARGET_COLS = {"label"}

# URLSimilarityIndex is computed by comparing each URL against the dataset's
# legitimate reference list / profile — a textbook target-leakage proxy that
# cannot exist at real-world inference time for unseen URLs.
LEAKAGE_PROXY_COLS = {"URLSimilarityIndex"}

# Columns derived from fetching, downloading, or parsing live webpage HTML/DOM
# (or DNS/redirect responses). Excluded because LinkGuard PH is strictly an
# offline URL-string lexical scanner (no SSRF, latency, or malware exposure).
WEBPAGE_HTML_ONLY_COLS = {
    "Title",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasTitle",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
    "LineOfCode",
    "LargestLineLength",
}

# Columns describing the URL string itself (offline lexical/structural features).
# Note: TLDLegitimateProb, URLCharProb, and CharContinuationRate are flagged in
# the audit output because corpus-probability tables derived from dataset labels
# must be reviewed carefully before Step 2 feature engineering.
URL_STRING_LEXICAL_COLS = {
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
}

# Precomputed/dataset-derived lexical stats that merit special review in Step 2
# so we do not accidentally leak global corpus statistics into training folds.
DATASET_DERIVED_LEXICAL_NOTES = {
    "TLDLegitimateProb": (
        "Dataset-computed probability of the TLD appearing in legitimate sites; "
        "do NOT blindly reuse raw CSV values at inference — either exclude or "
        "compute strictly on the training split."
    ),
    "URLCharProb": (
        "Dataset-computed character probability score derived from reference URL "
        "frequencies; must be reviewed for train/test leakage before modeling."
    ),
    "CharContinuationRate": (
        "Character-type continuation ratio from PhiUSIIL paper; verify exact "
        "reproducibility purely from raw URL string before including."
    ),
}

# Offline Public Suffix List extractor — suffix_list_urls=() guarantees ZERO
# network calls at runtime.
_OFFLINE_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and non-finite floats for JSON.

    Why this exists:
        Python's default ``json.dump`` emits non-standard ``NaN`` / ``Infinity``
        tokens that break strict JSON parsers (JavaScript ``JSON.parse``, RFC 8259).
        Converting non-finite values to ``None`` lets us safely pass
        ``allow_nan=False`` to ``json.dump()``.
    """
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        float_val = float(value)
        return float_val if math.isfinite(float_val) else None
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _round_or_none(value: Any, digits: int = 6) -> float | None:
    """Convert numeric value to a finite rounded float, or None if missing/non-finite."""
    if value is None:
        return None
    try:
        float_val = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(float_val):
        return None
    return round(float_val, digits)


def _extract_registered_domain_offline(raw_value: str) -> str:
    """Extract registered domain (eTLD+1) strictly offline from a URL or host string."""
    text = raw_value.strip()
    if not text:
        return ""

    # Prepend a synthetic scheme only for pure string parsing with urlsplit so
    # bare hostnames like "example.com/path" land in .hostname instead of .path.
    parsed = urlsplit(text if "://" in text else f"http://{text}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return ""

    ext = _OFFLINE_EXTRACTOR(host)
    # tldextract 5.x exposes top_domain_under_public_suffix (replaces deprecated
    # registered_domain). Fall back to host for IPs or non-PSL hostnames.
    registered = ext.top_domain_under_public_suffix
    return (registered or host).lower()


def compute_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize missing cells across every column without inflating JSON size."""
    missing_per_col = df.isna().sum()
    row_count = len(df)
    cols_with_missing: dict[str, dict[str, Any]] = {}

    for col, count in missing_per_col.items():
        int_count = int(count)
        if int_count > 0:
            pct = (int_count / row_count * 100.0) if row_count else 0.0
            cols_with_missing[str(col)] = {
                "count": int_count,
                "pct": _round_or_none(pct, 4),
            }

    return {
        "total_missing_cells": int(missing_per_col.sum()),
        "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
        "columns_with_missing_count": len(cols_with_missing),
        "columns_with_zero_missing_count": int(len(df.columns) - len(cols_with_missing)),
        "columns_with_missing": cols_with_missing,
    }


def compute_class_distribution(df: pd.DataFrame) -> dict[str, Any]:
    """Verify raw label counts, inverted target mapping, and class polarity."""
    if "label" not in df.columns:
        raise KeyError("Expected target column 'label' was not found in CSV.")

    total = len(df)
    raw_counts = df["label"].value_counts(dropna=False).sort_index()
    raw_summary: dict[str, dict[str, Any]] = {}
    for key, count in raw_counts.items():
        key_str = "missing" if pd.isna(key) else str(int(key))
        int_count = int(count)
        raw_summary[key_str] = {
            "count": int_count,
            "pct": _round_or_none(int_count / total * 100.0 if total else 0.0, 4),
        }

    # Confirm polarity numerically using independent lexical & page indicators:
    # In PhiUSIIL, label=1 = legitimate and label=0 = phishing, so we expect
    # legitimate rows to have much higher HTTPS, copyright, social links, and
    # URLSimilarityIndex, and much lower IP-host usage than phishing rows.
    polarity_indicators: dict[str, dict[str, float | None]] = {}
    candidate_means = ["IsHTTPS", "IsDomainIP", "URLSimilarityIndex", "HasCopyrightInfo", "HasSocialNet"]
    for label_val in (0, 1):
        subset = df[df["label"] == label_val]
        row_stats: dict[str, float | None] = {}
        for col in candidate_means:
            if col in subset.columns:
                row_stats[f"{col}_mean"] = _round_or_none(subset[col].mean(), 6)
        if "URLLength" in subset.columns:
            row_stats["URLLength_median"] = _round_or_none(subset["URLLength"].median(), 4)
        polarity_indicators[f"label_{label_val}"] = row_stats

    inverted_counts = (1 - df["label"].dropna().astype(int)).value_counts().sort_index()
    inverted_summary: dict[str, dict[str, Any]] = {}
    for key, count in inverted_counts.items():
        int_key = int(key)
        int_count = int(count)
        semantic_name = "legitimate" if int_key == 0 else "phishing"
        inverted_summary[f"is_phishing_{int_key}_{semantic_name}"] = {
            "is_phishing": int_key,
            "meaning": semantic_name,
            "count": int_count,
            "pct": _round_or_none(int_count / total * 100.0 if total else 0.0, 4),
        }

    return {
        "raw_label_meaning": {
            "1": "legitimate (MUST invert for phishing detection)",
            "0": "phishing (MUST invert for phishing detection)",
        },
        "raw_label_counts": raw_summary,
        "inverted_target_formula": "is_phishing = 1 - label",
        "inverted_target_counts": inverted_summary,
        "polarity_verification_indicators": polarity_indicators,
    }


def compute_raw_url_pattern_rates(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-class raw URL prefix/structure rates to expose scraping shortcuts.

    Why we measure these explicitly:
        If legitimate URLs almost always start with ``https://www.`` and end with
        ``/`` while phishing URLs do not (or vice versa), a lexical model can
        silently memorize dataset collection formatting rather than genuine
        phishing signals. Knowing these rates informs Step 2 normalization.
    """
    if "URL" not in df.columns:
        return {"available": False, "reason": "Column 'URL' not present."}

    urls_stripped = df["URL"].fillna("").astype(str).str.strip()
    urls_lower = urls_stripped.str.lower()

    patterns = {
        "starts_with_https": urls_lower.str.startswith("https://"),
        "starts_with_http": urls_lower.str.startswith("http://"),
        "contains_scheme_www": urls_lower.str.contains("://www.", regex=False),
        "ends_with_slash": urls_stripped.str.endswith("/"),
    }

    total_rows = len(df)
    mask_legit = df["label"] == 1
    mask_phish = df["label"] == 0
    count_legit = int(mask_legit.sum())
    count_phish = int(mask_phish.sum())

    results: dict[str, Any] = {}
    for name, mask in patterns.items():
        overall_count = int(mask.sum())
        legit_count = int((mask & mask_legit).sum())
        phish_count = int((mask & mask_phish).sum())

        overall_rate = overall_count / total_rows if total_rows else None
        legit_rate = legit_count / count_legit if count_legit else None
        phish_rate = phish_count / count_phish if count_phish else None
        diff_pp = (
            (legit_rate - phish_rate) * 100.0
            if (legit_rate is not None and phish_rate is not None)
            else None
        )

        results[name] = {
            "overall": {
                "count": overall_count,
                "rate": _round_or_none(overall_rate, 6),
                "pct": _round_or_none(overall_rate * 100.0 if overall_rate is not None else None, 4),
            },
            "label_1_legitimate": {
                "count": legit_count,
                "total": count_legit,
                "rate": _round_or_none(legit_rate, 6),
                "pct": _round_or_none(legit_rate * 100.0 if legit_rate is not None else None, 4),
            },
            "label_0_phishing": {
                "count": phish_count,
                "total": count_phish,
                "rate": _round_or_none(phish_rate, 6),
                "pct": _round_or_none(phish_rate * 100.0 if phish_rate is not None else None, 4),
            },
            "legit_minus_phish_pct_points": _round_or_none(diff_pp, 4),
        }

    return {
        "available": True,
        "normalization_note": (
            "Computed on stripped raw URLs (case-insensitive for scheme and '://www.' checks)."
        ),
        "patterns": results,
    }


def compute_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Audit exact duplicate rows, URL duplicates, and cross-class domain overlap.

    Why domain overlap matters:
        If the same domain appears in both train and test splits, a random split
        can inflate evaluation metrics via memorization. These counts guide our
        group/domain-aware split in Step 2.
    """
    summary: dict[str, Any] = {
        "exact_duplicate_rows": int(df.duplicated().sum()),
    }

    if "URL" in df.columns:
        urls_exact = df["URL"].fillna("").astype(str)
        urls_norm = urls_exact.str.strip().str.lower()
        exact_vc = urls_exact.value_counts()
        norm_vc = urls_norm.value_counts()

        conflicting_norm_urls = int(
            (df.assign(_url_norm=urls_norm).groupby("_url_norm")["label"].nunique() > 1).sum()
        )
        summary["url"] = {
            "total_rows": len(df),
            "unique_exact_urls": int(exact_vc.size),
            "duplicate_exact_url_rows_beyond_first": int(urls_exact.duplicated().sum()),
            "unique_exact_urls_appearing_more_than_once": int((exact_vc > 1).sum()),
            "unique_normalized_urls_strip_lower": int(norm_vc.size),
            "duplicate_normalized_url_rows_beyond_first": int(urls_norm.duplicated().sum()),
            "normalized_urls_with_conflicting_labels": conflicting_norm_urls,
        }

    if "Domain" in df.columns:
        domain_norm = df["Domain"].fillna("").astype(str).str.strip().str.lower()
        domain_vc = domain_norm.value_counts()
        domain_label_nunique = (
            df.assign(_domain_norm=domain_norm).groupby("_domain_norm")["label"].nunique()
        )
        cross_class_domains = domain_label_nunique[domain_label_nunique > 1].index

        # Top 10 repeated domains with exact class breakdown.
        top_domains: list[dict[str, Any]] = []
        top_keys = list(domain_vc.head(10).index)
        subset_top = df.assign(_domain_norm=domain_norm)
        subset_top = subset_top[subset_top["_domain_norm"].isin(top_keys)]
        ct = pd.crosstab(subset_top["_domain_norm"], subset_top["label"])
        for dom in top_keys:
            top_domains.append(
                {
                    "domain": dom,
                    "total_rows": int(domain_vc[dom]),
                    "label_0_phishing": int(ct.loc[dom, 0]) if (dom in ct.index and 0 in ct.columns) else 0,
                    "label_1_legitimate": int(ct.loc[dom, 1]) if (dom in ct.index and 1 in ct.columns) else 0,
                }
            )

        summary["dataset_domain_column"] = {
            "unique_domains_lower": int(domain_vc.size),
            "duplicate_domain_rows_beyond_first": int(domain_norm.duplicated().sum()),
            "unique_domains_appearing_more_than_once": int((domain_vc > 1).sum()),
            "domains_appearing_in_both_classes": int(len(cross_class_domains)),
            "top_10_domains": top_domains,
        }

        # Map unique values only with offline tldextract for fast eTLD+1 auditing.
        unique_domains = domain_norm.unique()
        reg_map = {d: _extract_registered_domain_offline(d) for d in unique_domains}
        reg_series = domain_norm.map(reg_map)
        reg_vc = reg_series.value_counts()
        reg_label_nunique = (
            df.assign(_reg_domain=reg_series).groupby("_reg_domain")["label"].nunique()
        )
        summary["offline_registered_domain_etld1"] = {
            "extractor": "tldextract.TLDExtract(suffix_list_urls=())",
            "source_column": "Domain",
            "unique_registered_domains": int(reg_vc.size),
            "duplicate_registered_domain_rows_beyond_first": int(reg_series.duplicated().sum()),
            "unique_registered_domains_appearing_more_than_once": int((reg_vc > 1).sum()),
            "registered_domains_appearing_in_both_classes": int((reg_label_nunique > 1).sum()),
        }

    return summary


def _series_quantiles(series: pd.Series) -> dict[str, Any]:
    """Compute detailed descriptive stats for a numeric Series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    missing_count = int(len(series) - len(clean))
    if clean.empty:
        return {"count": 0, "missing": missing_count}

    quantiles = clean.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    return {
        "count": int(len(clean)),
        "missing": missing_count,
        "min": _round_or_none(clean.min(), 6),
        "q01": _round_or_none(quantiles.loc[0.01], 6),
        "q05": _round_or_none(quantiles.loc[0.05], 6),
        "q25": _round_or_none(quantiles.loc[0.25], 6),
        "median": _round_or_none(quantiles.loc[0.50], 6),
        "q75": _round_or_none(quantiles.loc[0.75], 6),
        "q95": _round_or_none(quantiles.loc[0.95], 6),
        "q99": _round_or_none(quantiles.loc[0.99], 6),
        "max": _round_or_none(clean.max(), 6),
        "mean": _round_or_none(clean.mean(), 6),
        "std": _round_or_none(clean.std(ddof=1), 6),
        "count_eq_100": int((clean == 100.0).sum()),
        "pct_eq_100": _round_or_none((clean == 100.0).mean() * 100.0, 4),
        "count_lt_100": int((clean < 100.0).sum()),
        "pct_lt_100": _round_or_none((clean < 100.0).mean() * 100.0, 4),
    }


def _histogram_buckets(series: pd.Series) -> dict[str, int]:
    """Bucket URLSimilarityIndex into readable ranges for docs and UI charts."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "[0, 20)": int(((clean >= 0) & (clean < 20)).sum()),
        "[20, 40)": int(((clean >= 20) & (clean < 40)).sum()),
        "[40, 60)": int(((clean >= 40) & (clean < 60)).sum()),
        "[60, 80)": int(((clean >= 60) & (clean < 80)).sum()),
        "[80, 100)": int(((clean >= 80) & (clean < 100)).sum()),
        "== 100": int((clean == 100).sum()),
        "outside_0_100": int(((clean < 0) | (clean > 100)).sum()),
    }


def compute_url_similarity_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify target leakage in ``URLSimilarityIndex`` across both classes."""
    col = "URLSimilarityIndex"
    if col not in df.columns:
        return {"available": False, "reason": f"Column '{col}' not found."}

    legit = df.loc[df["label"] == 1, col]
    phish = df.loc[df["label"] == 0, col]

    valid_mask = df[col].notna() & df["label"].isin([0, 1])
    y_true_legit = (df.loc[valid_mask, "label"] == 1).astype(int)
    y_pred_legit = (pd.to_numeric(df.loc[valid_mask, col], errors="coerce") == 100.0).astype(int)

    tp = int(((y_pred_legit == 1) & (y_true_legit == 1)).sum())
    fp = int(((y_pred_legit == 1) & (y_true_legit == 0)).sum())
    tn = int(((y_pred_legit == 0) & (y_true_legit == 0)).sum())
    fn = int(((y_pred_legit == 0) & (y_true_legit == 1)).sum())
    n_valid = tp + fp + tn + fn

    accuracy = (tp + tn) / n_valid if n_valid else None
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )

    min_legit = pd.to_numeric(legit, errors="coerce").min()
    max_phish = pd.to_numeric(phish, errors="coerce").max()
    phish_ge_min_legit = int((pd.to_numeric(phish, errors="coerce") >= min_legit).sum())

    return {
        "available": True,
        "column": col,
        "why_it_is_target_leakage": (
            "URLSimilarityIndex measures similarity against PhiUSIIL's legitimate "
            "reference URL index. Almost every legitimate row scores exactly 100.0 "
            "while phishing rows score strictly lower, making a trivial single-rule "
            "threshold nearly perfect on the benchmark despite being impossible to "
            "compute cleanly for unseen URLs in production."
        ),
        "per_class": {
            "label_1_legitimate": _series_quantiles(legit),
            "label_0_phishing": _series_quantiles(phish),
        },
        "histogram_per_class": {
            "label_1_legitimate": _histogram_buckets(legit),
            "label_0_phishing": _histogram_buckets(phish),
        },
        "trivial_rule_eq_100_predicts_legitimate": {
            "rule": "predict label=1 (legitimate) iff URLSimilarityIndex == 100.0",
            "evaluated_rows": n_valid,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "accuracy": _round_or_none(accuracy, 6),
            "precision_legitimate": _round_or_none(precision, 6),
            "recall_legitimate": _round_or_none(recall, 6),
            "f1_legitimate": _round_or_none(f1, 6),
        },
        "class_overlap_check": {
            "label_1_legitimate_min": _round_or_none(min_legit, 6),
            "label_0_phishing_max": _round_or_none(max_phish, 6),
            "phishing_rows_at_or_above_min_legitimate": phish_ge_min_legit,
            "strictly_disjoint_ranges": bool(max_phish < min_legit)
            if (pd.notna(max_phish) and pd.notna(min_legit))
            else None,
        },
    }


def categorize_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Partition 100% of dataset columns into mutually exclusive categories."""
    actual_cols = list(df.columns)
    buckets: dict[str, list[str]] = {
        "identifier_and_raw_string": [],
        "target": [],
        "leakage_proxy": [],
        "webpage_html_only": [],
        "url_string_lexical": [],
        "uncategorized": [],
    }

    for col in actual_cols:
        if col in TARGET_COLS:
            buckets["target"].append(col)
        elif col in LEAKAGE_PROXY_COLS:
            buckets["leakage_proxy"].append(col)
        elif col in IDENTIFIER_AND_RAW_COLS:
            buckets["identifier_and_raw_string"].append(col)
        elif col in WEBPAGE_HTML_ONLY_COLS:
            buckets["webpage_html_only"].append(col)
        elif col in URL_STRING_LEXICAL_COLS:
            buckets["url_string_lexical"].append(col)
        else:
            buckets["uncategorized"].append(col)

    # Assert our partition accounts for every column exactly once.
    categorized_flat = [c for cols in buckets.values() for c in cols]
    assert len(categorized_flat) == len(actual_cols), "Column categorization count mismatch."
    assert set(categorized_flat) == set(actual_cols), "Column categorization set mismatch."

    return {
        "counts": {name: len(cols) for name, cols in buckets.items()},
        "columns": buckets,
        "dataset_derived_lexical_review_notes": {
            col: note
            for col, note in DATASET_DERIVED_LEXICAL_NOTES.items()
            if col in actual_cols
        },
    }


def run_audit(csv_path: Path, report_path: Path) -> int:
    """Execute the full offline dataset audit and emit strict JSON report."""
    if not csv_path.exists():
        print(
            f"[error] Raw dataset not found at: {csv_path}\n"
            "        Run ml/download_data.py first:\n"
            "        .\\.venv\\Scripts\\python.exe ml/download_data.py",
            file=sys.stderr,
        )
        return 1

    print(f"[info] Loading {csv_path} (offline read only)...")
    # Keep default dtype inference for numeric columns while preserving strings cleanly.
    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    print(f"[info] Loaded {len(df):,} rows x {len(df.columns)} columns. Auditing...")

    report = {
        "metadata": {
            "dataset_name": "UCI PhiUSIIL Phishing URL (Website)",
            "uci_dataset_id": 967,
            "citation_doi": "10.1016/j.cose.2023.103545",
            "license": "CC BY 4.0",
            "source_csv_relpath": csv_path.relative_to(REPO_ROOT).as_posix(),
            "source_csv_size_bytes": int(csv_path.stat().st_size),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "pandas_version": pd.__version__,
            "tldextract_version": tldextract.__version__,
            "offline_guarantee": (
                "No URL from the dataset was fetched, pinged, curled, or opened. "
                "Domain parsing used tldextract.TLDExtract(suffix_list_urls=())."
            ),
        },
        "shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "columns": [str(col) for col in df.columns],
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": compute_missing_values(df),
        "class_distribution": compute_class_distribution(df),
        "raw_url_pattern_rates": compute_raw_url_pattern_rates(df),
        "duplicates": compute_duplicates(df),
        "url_similarity_index_leakage": compute_url_similarity_leakage(df),
        "column_categorization": categorize_columns(df),
    }

    sanitized = sanitize_for_json(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        # allow_nan=False enforces strict RFC-8259 JSON compliance.
        json.dump(sanitized, fh, indent=2, allow_nan=False)
        fh.write("\n")

    # Print concise highlights so reviewers can immediately verify key findings.
    raw_counts = sanitized["class_distribution"]["raw_label_counts"]
    leak_rule = sanitized["url_similarity_index_leakage"].get(
        "trivial_rule_eq_100_predicts_legitimate", {}
    )
    cat_counts = sanitized["column_categorization"]["counts"]
    print(f"[ok] Audit report written to {report_path}")
    print(f"     Shape: {sanitized['shape']['rows']:,} rows x {sanitized['shape']['columns']} cols")
    print(f"     Missing cells: {sanitized['missing_values']['total_missing_cells']:,}")
    print(
        f"     Raw labels: label=0 (phishing)={raw_counts.get('0', {}).get('count', 0):,} | "
        f"label=1 (legitimate)={raw_counts.get('1', {}).get('count', 0):,}"
    )
    print(
        f"     URLSimilarityIndex==100 rule accuracy: {leak_rule.get('accuracy')} "
        f"(TP={leak_rule.get('tp')}, FP={leak_rule.get('fp')}, "
        f"TN={leak_rule.get('tn')}, FN={leak_rule.get('fn')})"
    )
    print(
        f"     Columns: url_string_lexical={cat_counts['url_string_lexical']}, "
        f"webpage_html_only={cat_counts['webpage_html_only']}, "
        f"identifier_and_raw_string={cat_counts['identifier_and_raw_string']}, "
        f"leakage_proxy={cat_counts['leakage_proxy']}, "
        f"target={cat_counts['target']}, "
        f"uncategorized={cat_counts['uncategorized']}"
    )
    return 0


def main() -> int:
    return run_audit(RAW_CSV_PATH, REPORT_PATH)


if __name__ == "__main__":
    raise SystemExit(main())
