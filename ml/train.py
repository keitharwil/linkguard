"""Leakage-free offline Layer 1 training & robustness pipeline for LinkGuard PH.

Strict Anti-Leakage Design:
    1. Loads ONLY ``URL`` and ``label`` from ``ml/data/phiusiil_raw.csv``.
       All precomputed CSV columns (``URLSimilarityIndex``, 29 HTML/DOM columns,
       21 CSV-precomputed lexical/probability columns such as ``TLDLegitimateProb``,
       ``URLCharProb``, ``CharContinuationRate``, and ``FILENAME`` if present)
       are never loaded into memory.
    2. Inverts target polarity: ``is_phishing = 1 - label`` (PhiUSIIL uses
       ``label = 1`` for legitimate and ``label = 0`` for phishing).
    3. Recomputes 100% of features fresh from raw URL strings via
       ``ml/features.py`` (format-invariant mode: ``include_format_shortcuts=False``).
    4. Deduplicates normalized URLs (asserting 0 conflicting labels) and splits
       strictly by offline registered domain (``eTLD+1``) using 20-fold
       ``StratifiedGroupKFold`` -> ~70% train / 15% validation / 15% test with
       explicit zero-overlap assertions.
    5. Selects the winning ML model and tunes ``Safe`` / ``Suspicious`` /
       ``High-Risk`` triage thresholds strictly on the validation split.
    6. Saves ALL 4 compact ML models to ``backend/artifacts/`` so Steps 3-4 can
       switch models live, while discarding the shortcut-enabled ablation model
       in memory only.

Layer 2 Hook Contract (verified against ``ml/eval_deceptive.py``):
    ``run_deceptive_evaluation`` ALREADY refangs fixture strings via
    ``refang_url()`` before calling ``layer1_predict_proba(refanged_urls)``.
    Therefore the wrapper below passes URLs straight into ``ml/features.py``
    without adding any refanging to production feature extraction.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

# Ensure repository root is importable when invoked as `python ml/train.py`.
ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.eval_deceptive import (  # noqa: E402
    DEFAULT_ROBUSTNESS_REPORT_PATH,
    merge_into_robustness_report,
    run_deceptive_evaluation,
)
from ml.features import (  # noqa: E402
    BASE_FEATURE_NAMES,
    SHORTCUT_FEATURE_NAMES,
    extract_registered_domain,
    extract_url_features,
    get_feature_names,
    normalize_url,
    _parse_url_parts,  # Used only to construct problem-space mutation URLs cleanly.
)

RAW_CSV_PATH = ML_DIR / "data" / "phiusiil_raw.csv"
ARTIFACTS_DIR = REPO_ROOT / "backend" / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEATURE_SCHEMA_PATH = ARTIFACTS_DIR / "feature_schema.json"
FEATURE_IMPORTANCES_PATH = ARTIFACTS_DIR / "feature_importances.json"

# Fixed seed for reproducible splits and model training across machines.
RANDOM_STATE = 42

# Exact saved model filenames inside backend/artifacts/.
MODEL_FILENAMES: dict[str, tuple[str, str]] = {
    "logistic_regression": ("model_logistic_regression.joblib", "joblib"),
    "calibrated_linear_svc": ("model_calibrated_linear_svc.joblib", "joblib"),
    "random_forest": ("model_random_forest.joblib", "joblib"),
    "xgboost": ("model_xgboost.ubj", "xgboost_ubj"),
}

# Precomputed/banned CSV columns documented in feature_schema.json for auditability.
BANNED_CSV_COLUMNS: list[str] = [
    "FILENAME",
    "URLSimilarityIndex",
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "Title",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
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
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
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
]

HEURISTIC_RULE_DESCRIPTION = (
    "Non-ML transparent heuristic baseline summing clipped offline lexical risk signals: "
    "0.55*is_ip_host + 0.55*has_at_symbol + 0.45*has_punycode + 0.35*has_non_ascii_host + "
    "0.30*is_url_shortener + 0.25*is_high_abuse_tld + 0.20*has_double_slash_in_path + "
    "0.15*min(suspicious_keyword_count, 3) + 0.15*(subdomain_count >= 3), clipped to [0, 1]."
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and reject NaN/Infinity for RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Refusing to serialize non-finite float: {val}")
        return val
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write strict RFC-8259 JSON (``allow_nan=False``) with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2, allow_nan=False)
        fh.write("\n")


def _load_and_deduplicate(csv_path: Path) -> tuple[list[str], list[str], np.ndarray, list[str], dict[str, Any]]:
    """Load ONLY ``URL`` and ``label``, invert polarity, and deduplicate normalized URLs."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {csv_path}. Run ml/download_data.py first."
        )

    # Reading ONLY URL and label structurally prevents any precomputed CSV column
    # (including URLSimilarityIndex, HTML columns, and TLDLegitimateProb) from entering RAM.
    df = pd.read_csv(csv_path, usecols=["URL", "label"])
    raw_row_count = int(len(df))

    # Convert explicitly to plain Python str list cleanly under pandas 3.1.2.
    raw_urls = [str(u) for u in df["URL"].fillna("").tolist()]
    raw_labels = df["label"].astype(int).to_numpy()
    if not set(np.unique(raw_labels).tolist()).issubset({0, 1}):
        raise ValueError("Expected binary PhiUSIIL 'label' column containing only 0 and 1.")

    # CRITICAL PhiUSIIL polarity inversion: label=1 is legitimate, label=0 is phishing.
    is_phishing_all = (1 - raw_labels).astype(np.int8)

    # First pass: collect label sets per canonical normalized URL.
    # Why a two-pass check: audit_report.json found 0 conflicts on `strip().lower()`,
    # whereas canonicalizing trailing '/' reveals 1 URL appearing as both phishing
    # (with trailing '/') and legitimate (without trailing '/'). Dropping ALL rows
    # of any conflicting normalized URL avoids arbitrary first-row label bias.
    labels_by_norm: dict[str, set[int]] = {}
    first_raw_by_norm: dict[str, str] = {}
    norm_list: list[str] = []

    for raw_u, y_val in zip(raw_urls, is_phishing_all.tolist()):
        norm_u = normalize_url(raw_u)
        norm_list.append(norm_u)
        if not norm_u:
            continue
        if norm_u not in labels_by_norm:
            labels_by_norm[norm_u] = {y_val}
            first_raw_by_norm[norm_u] = raw_u
        else:
            labels_by_norm[norm_u].add(y_val)

    conflicting_norms = {nu for nu, lbls in labels_by_norm.items() if len(lbls) > 1}
    dropped_conflicting_rows = sum(1 for nu in norm_list if nu in conflicting_norms)

    seen_kept: set[str] = set()
    keep_raw_urls: list[str] = []
    keep_norm_urls: list[str] = []
    keep_labels: list[int] = []
    keep_domains: list[str] = []
    duplicate_count = 0

    for raw_u, norm_u, y_val in zip(raw_urls, norm_list, is_phishing_all.tolist()):
        if not norm_u or norm_u in conflicting_norms:
            continue
        if norm_u in seen_kept:
            duplicate_count += 1
            continue
        seen_kept.add(norm_u)
        keep_raw_urls.append(first_raw_by_norm[norm_u])
        keep_norm_urls.append(norm_u)
        keep_labels.append(y_val)
        reg_dom = extract_registered_domain(raw_u)
        # Fallback to normalized URL so empty/unparseable hosts never merge into one group.
        keep_domains.append(reg_dom if reg_dom else norm_u)

    y_arr = np.asarray(keep_labels, dtype=np.int8)
    stats = {
        "raw_rows": raw_row_count,
        "dropped_duplicate_normalized_urls": duplicate_count,
        "conflicting_label_normalized_urls": int(len(conflicting_norms)),
        "dropped_conflicting_rows": int(dropped_conflicting_rows),
        "conflict_resolution_policy": (
            "Drop all rows belonging to any normalized URL with conflicting labels "
            "(audit_report.json checked strip+lower with 0 conflicts; stripping trailing '/' "
            "exposes conflicting duplicate(s) that are removed rather than arbitrarily assigned)."
        ),
        "deduplicated_rows": int(len(y_arr)),
        "unique_registered_domains": int(len(set(keep_domains))),
        "phishing_count": int(y_arr.sum()),
        "legitimate_count": int(len(y_arr) - y_arr.sum()),
        "phishing_rate": round(float(y_arr.mean()), 6),
    }
    return keep_raw_urls, keep_norm_urls, y_arr, keep_domains, stats


def _build_domain_grouped_splits(
    y: np.ndarray,
    groups: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Split ~70/15/15 by offline ``eTLD+1`` with explicit zero-overlap assertions."""
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=RANDOM_STATE)
    fold_ids = np.full(len(y), -1, dtype=np.int16)
    group_arr = np.asarray(groups, dtype=object)

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(y)), y, group_arr)):
        fold_ids[val_idx] = fold_idx

    assert not np.any(fold_ids < 0), "Every row must be assigned to exactly one fold."

    train_idx = np.where(fold_ids < 14)[0]                     # 14/20 ~= 70%
    val_idx = np.where((fold_ids >= 14) & (fold_ids < 17))[0]  #  3/20 ~= 15%
    test_idx = np.where(fold_ids >= 17)[0]                     #  3/20 ~= 15%

    train_domains = {groups[i] for i in train_idx}
    val_domains = {groups[i] for i in val_idx}
    test_domains = {groups[i] for i in test_idx}

    # Explicit zero-overlap invariants — fail fast if any domain leaks across splits.
    assert train_domains.isdisjoint(val_domains), "eTLD+1 leakage between train and val!"
    assert train_domains.isdisjoint(test_domains), "eTLD+1 leakage between train and test!"
    assert val_domains.isdisjoint(test_domains), "eTLD+1 leakage between val and test!"

    def _split_summary(idx: np.ndarray, doms: set[str]) -> dict[str, Any]:
        y_sub = y[idx]
        return {
            "rows": int(len(idx)),
            "share_pct": round(100.0 * len(idx) / len(y), 4),
            "unique_etld1": int(len(doms)),
            "phishing_count": int(y_sub.sum()),
            "legitimate_count": int(len(y_sub) - y_sub.sum()),
            "phishing_rate": round(float(y_sub.mean()), 6),
        }

    split_stats = {
        "method": "StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42) grouped by offline eTLD+1",
        "fold_assignment": {"train": "0..13", "val": "14..16", "test": "17..19"},
        "zero_domain_overlap_verified": True,
        "train": _split_summary(train_idx, train_domains),
        "val": _split_summary(val_idx, val_domains),
        "test": _split_summary(test_idx, test_domains),
    }
    return train_idx, val_idx, test_idx, split_stats


def _build_feature_matrix(
    urls: list[str],
    feature_names: list[str],
    include_format_shortcuts: bool,
) -> np.ndarray:
    """Extract a compact ``float32`` feature matrix directly via ``ml/features.py``."""
    mat = np.empty((len(urls), len(feature_names)), dtype=np.float32)
    for row_i, raw_u in enumerate(urls):
        feats = extract_url_features(raw_u, include_format_shortcuts=include_format_shortcuts)
        for col_j, name in enumerate(feature_names):
            mat[row_i, col_j] = feats[name]
    if not np.all(np.isfinite(mat)):
        raise ValueError("Feature matrix contains non-finite values!")
    return mat


def _heuristic_baseline_proba(X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Simple transparent non-ML rule scorer used as Model 1 baseline."""
    idx = {name: i for i, name in enumerate(feature_names)}
    score = (
        0.55 * X[:, idx["is_ip_host"]]
        + 0.55 * X[:, idx["has_at_symbol"]]
        + 0.45 * X[:, idx["has_punycode"]]
        + 0.35 * X[:, idx["has_non_ascii_host"]]
        + 0.30 * X[:, idx["is_url_shortener"]]
        + 0.25 * X[:, idx["is_high_abuse_tld"]]
        + 0.20 * X[:, idx["has_double_slash_in_path"]]
        + 0.15 * np.minimum(X[:, idx["suspicious_keyword_count"]], 3.0)
        + 0.15 * (X[:, idx["subdomain_count"]] >= 3.0).astype(np.float32)
    )
    return np.clip(score, 0.0, 1.0).astype(np.float64)


def _mutate_to_legit_formatting(raw_url: str) -> str:
    """Problem-space mutation mimicking PhiUSIIL's legitimate formatting style.

    Converts scheme to ``https://``, prepends ``www.`` (skipping IP literals and
    hosts already starting with ``www.``), and strips trailing ``/``.
    """
    parts = _parse_url_parts(raw_url)
    if not parts.host:
        return raw_url.strip().rstrip("/")

    if parts.is_ip:
        host_disp = f"[{parts.host}]" if parts.host_is_bracketed_ipv6 else parts.host
    elif parts.host.startswith("www."):
        host_disp = parts.host
    else:
        host_disp = f"www.{parts.host}"

    auth = f"{parts.userinfo}@" if parts.userinfo else ""
    auth += host_disp
    if parts.port is not None:
        auth += f":{parts.port}"

    mutated = f"https://{auth}{parts.path}"
    if parts.query:
        mutated += f"?{parts.query}"
    if parts.fragment:
        mutated += f"#{parts.fragment}"
    return mutated


def _tune_thresholds_on_validation(y_val: np.ndarray, p_val: np.ndarray) -> dict[str, Any]:
    """Tune binary F1, ``Suspicious``, and ``High-Risk`` thresholds on validation ONLY."""
    precision_arr, recall_arr, thresholds = precision_recall_curve(y_val, p_val)
    # precision_recall_curve returns len(thresholds) + 1 entries; align with thresholds.
    prec = precision_arr[:-1]
    rec = recall_arr[:-1]

    f1_arr = np.where((prec + rec) > 0, 2.0 * prec * rec / (prec + rec), 0.0)
    best_f1_idx = int(np.argmax(f1_arr))
    binary_f1_thr = float(thresholds[best_f1_idx])

    # High-Risk band: lowest threshold with validation precision >= 0.95.
    high_candidates = np.where(prec >= 0.95)[0]
    if len(high_candidates) > 0:
        high_thr = float(thresholds[int(high_candidates[0])])
    else:
        high_thr = binary_f1_thr

    # Suspicious band: highest threshold with validation recall >= 0.90 strictly < high_thr.
    susp_candidates = np.where((rec >= 0.90) & (thresholds < high_thr))[0]
    if len(susp_candidates) > 0:
        susp_thr = float(thresholds[int(susp_candidates[-1])])
    else:
        susp_thr = float(max(0.05, min(binary_f1_thr, high_thr - 0.10)))

    def _stats_at(thr: float) -> dict[str, float]:
        y_pred = (p_val >= thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        return {
            "threshold": round(float(thr), 6),
            "precision": round(float(precision_score(y_val, y_pred, zero_division=0)), 6),
            "recall": round(float(recall_score(y_val, y_pred, zero_division=0)), 6),
            "f1": round(float(f1_score(y_val, y_pred, zero_division=0)), 6),
            "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 6),
        }

    return {
        "binary_f1_threshold": round(binary_f1_thr, 6),
        "suspicious_threshold": round(susp_thr, 6),
        "high_risk_threshold": round(high_thr, 6),
        "validation_at_binary_f1": _stats_at(binary_f1_thr),
        "validation_at_suspicious": _stats_at(susp_thr),
        "validation_at_high_risk": _stats_at(high_thr),
    }


def _evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    latency_ms_per_1000: float | None = None,
) -> dict[str, Any]:
    """Compute exact classification + calibration metrics without defaults/stubs."""
    preds = (probs >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0

    out: dict[str, Any] = {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 6),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "fpr": round(fpr, 6),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    if latency_ms_per_1000 is not None:
        out["latency_ms_per_1000_urls"] = round(float(latency_ms_per_1000), 4)
    return out


def _instantiate_ml_model(model_key: str) -> Any:
    """Construct one of the 4 RAM-safe Layer 1 ML classifiers."""
    if model_key == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
    if model_key == "calibrated_linear_svc":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        )
    if model_key == "random_forest":
        # Depth and tree caps keep serialized model and runtime RAM safe for Render Free (512 MB).
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=18,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if model_key == "xgboost":
        return XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model key: {model_key}")


def _extract_feature_importances(
    model_key: str,
    model: Any,
    feature_names: list[str],
) -> dict[str, Any]:
    """Extract normalized global feature importances for the winning Layer 1 model."""
    method = ""
    raw_scores: np.ndarray

    if model_key == "xgboost":
        booster = model.get_booster()
        gain_map = booster.get_score(importance_type="gain")
        raw_scores = np.array(
            [float(gain_map.get(f"f{i}", 0.0)) for i in range(len(feature_names))],
            dtype=np.float64,
        )
        method = "xgboost_gain"
    elif model_key == "random_forest":
        raw_scores = np.asarray(model.feature_importances_, dtype=np.float64)
        method = "random_forest_gini_importance"
    elif model_key == "logistic_regression":
        coef = np.asarray(model.named_steps["clf"].coef_, dtype=np.float64).ravel()
        raw_scores = np.abs(coef)
        method = "logistic_regression_abs_standardized_coef"
    elif model_key == "calibrated_linear_svc":
        cal = model.named_steps["clf"]
        coefs = [
            np.abs(np.asarray(cc.estimator.coef_, dtype=np.float64).ravel())
            for cc in cal.calibrated_classifiers_
        ]
        raw_scores = np.mean(np.vstack(coefs), axis=0)
        method = "calibrated_linear_svc_mean_abs_standardized_coef"
    else:
        raw_scores = np.zeros(len(feature_names), dtype=np.float64)
        method = "unavailable"

    total = float(raw_scores.sum())
    norm_scores = (raw_scores / total) if total > 0 else raw_scores

    ranked = sorted(
        [
            {
                "feature": name,
                "raw_importance": round(float(raw_v), 6),
                "normalized_importance": round(float(norm_v), 6),
            }
            for name, raw_v, norm_v in zip(feature_names, raw_scores, norm_scores)
        ],
        key=lambda item: item["normalized_importance"],
        reverse=True,
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": model_key,
        "importance_method": method,
        "feature_count": len(feature_names),
        "ranked_features": ranked,
    }


def _bare_homepage_audit(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    label: str,
) -> dict[str, Any]:
    """Compute per-class ``has_path`` and ``has_query`` percentages."""
    idx_path = feature_names.index("has_path")
    idx_query = feature_names.index("has_query")
    result: dict[str, Any] = {"scope": label, "classes": {}}

    for cls_val, cls_name in ((0, "legitimate_is_phishing_0"), (1, "phishing_is_phishing_1")):
        mask = y == cls_val
        n = int(mask.sum())
        has_path_n = int((X[mask, idx_path] >= 1.0).sum())
        has_query_n = int((X[mask, idx_query] >= 1.0).sum())
        result["classes"][cls_name] = {
            "count": n,
            "has_path_count": has_path_n,
            "has_path_pct": round(100.0 * has_path_n / n, 4) if n else 0.0,
            "bare_homepage_no_path_pct": round(100.0 * (n - has_path_n) / n, 4) if n else 0.0,
            "has_query_count": has_query_n,
            "has_query_pct": round(100.0 * has_query_n / n, 4) if n else 0.0,
        }
    return result


def main() -> int:
    t0 = time.perf_counter()
    print("[1/7] Loading URL & label only (zero precomputed CSV columns)...")
    raw_urls, _norm_urls, y, groups, data_stats = _load_and_deduplicate(RAW_CSV_PATH)
    print(
        f"      raw_rows={data_stats['raw_rows']:,} | dedup={data_stats['deduplicated_rows']:,} | "
        f"dup_dropped={data_stats['dropped_duplicate_normalized_urls']:,} | "
        f"conflict_urls={data_stats['conflicting_label_normalized_urls']} "
        f"(rows_dropped={data_stats['dropped_conflicting_rows']}) | "
        f"unique_etld1={data_stats['unique_registered_domains']:,} | "
        f"phishing={data_stats['phishing_count']:,} ({data_stats['phishing_rate']*100:.2f}%)"
    )

    print("[2/7] Building domain-grouped 70/15/15 splits (StratifiedGroupKFold n_splits=20)...")
    train_idx, val_idx, test_idx, split_stats = _build_domain_grouped_splits(y, groups)
    print(
        f"      train={split_stats['train']['rows']:,} | val={split_stats['val']['rows']:,} | "
        f"test={split_stats['test']['rows']:,} | zero eTLD+1 overlap verified."
    )

    feature_names = get_feature_names(include_format_shortcuts=False)
    print(f"[3/7] Extracting {len(feature_names)} format-invariant lexical features via ml/features.py...")
    tf = time.perf_counter()
    X_all = _build_feature_matrix(raw_urls, feature_names, include_format_shortcuts=False)
    print(f"      Feature extraction finished in {time.perf_counter() - tf:.2f}s (float32 shape={X_all.shape}).")

    X_train, y_train = X_all[train_idx], y[train_idx]
    X_val, y_val = X_all[val_idx], y[val_idx]
    X_test, y_test = X_all[test_idx], y[test_idx]
    test_raw_urls = [raw_urls[i] for i in test_idx]

    # Step 4: Train and compare 5 models (1 baseline + 4 compact ML models).
    print("[4/7] Training & evaluating 5 models on format-invariant features...")
    model_results: dict[str, Any] = {}
    trained_models: dict[str, Any] = {}
    val_thresholds_map: dict[str, dict[str, Any]] = {}

    # 1) Non-ML heuristic baseline.
    b_val_probs = _heuristic_baseline_proba(X_val, feature_names)
    b_thr = _tune_thresholds_on_validation(y_val, b_val_probs)
    t_inf = time.perf_counter()
    b_test_probs = _heuristic_baseline_proba(X_test, feature_names)
    b_latency = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / max(len(X_test), 1))
    model_results["dummy_heuristic_baseline"] = {
        "model_type": "heuristic_rule_baseline",
        "rule_formula": HEURISTIC_RULE_DESCRIPTION,
        "saved_artifact": None,
        "validation_metrics_at_binary_f1": _evaluate_predictions(
            y_val, b_val_probs, b_thr["binary_f1_threshold"]
        ),
        "thresholds": b_thr,
        "test_metrics": _evaluate_predictions(
            y_test, b_test_probs, b_thr["binary_f1_threshold"], latency_ms_per_1000=b_latency
        ),
    }

    # 2-5) Four compact ML models (ALL saved to backend/artifacts/).
    saved_models_meta: dict[str, dict[str, Any]] = {}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    ml_keys = ["logistic_regression", "calibrated_linear_svc", "random_forest", "xgboost"]
    for key in ml_keys:
        t_fit = time.perf_counter()
        clf = _instantiate_ml_model(key)
        clf.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t_fit

        p_val = clf.predict_proba(X_val)[:, 1]
        thr_info = _tune_thresholds_on_validation(y_val, p_val)
        val_metrics = _evaluate_predictions(y_val, p_val, thr_info["binary_f1_threshold"])

        t_inf = time.perf_counter()
        p_test = clf.predict_proba(X_test)[:, 1]
        lat_ms_1k = (time.perf_counter() - t_inf) * 1000.0 * (1000.0 / max(len(X_test), 1))
        test_metrics = _evaluate_predictions(
            y_test, p_test, thr_info["binary_f1_threshold"], latency_ms_per_1000=lat_ms_1k
        )

        filename, fmt = MODEL_FILENAMES[key]
        out_path = ARTIFACTS_DIR / filename
        if fmt == "xgboost_ubj":
            clf.save_model(str(out_path))
        else:
            joblib.dump(clf, out_path, compress=3)

        size_bytes = int(out_path.stat().st_size)
        size_mb = round(size_bytes / (1024 * 1024), 4)
        saved_models_meta[key] = {
            "relpath": out_path.relative_to(REPO_ROOT).as_posix(),
            "filename": filename,
            "format": fmt,
            "size_bytes": size_bytes,
            "size_mb": size_mb,
        }

        trained_models[key] = clf
        val_thresholds_map[key] = thr_info
        model_results[key] = {
            "model_type": fmt,
            "train_time_seconds": round(fit_sec, 3),
            "saved_artifact": saved_models_meta[key],
            "validation_metrics_at_binary_f1": val_metrics,
            "thresholds": thr_info,
            "test_metrics": test_metrics,
        }
        print(
            f"      {key:22s} | fit={fit_sec:5.2f}s | val PR-AUC={val_metrics['pr_auc']:.4f} "
            f"Brier={val_metrics['brier_score']:.4f} | test PR-AUC={test_metrics['pr_auc']:.4f} "
            f"F1={test_metrics['f1']:.4f} | size={size_mb:.3f} MB"
        )

    # Select winning ML model strictly by validation PR-AUC (tie-break: ROC-AUC, F1, -Brier).
    winning_key = max(
        ml_keys,
        key=lambda k: (
            model_results[k]["validation_metrics_at_binary_f1"]["pr_auc"],
            model_results[k]["validation_metrics_at_binary_f1"]["roc_auc"],
            model_results[k]["validation_metrics_at_binary_f1"]["f1"],
            -model_results[k]["validation_metrics_at_binary_f1"]["brier_score"],
        ),
    )
    winning_model = trained_models[winning_key]
    winning_thresholds = val_thresholds_map[winning_key]
    print(f"      --> Winning Layer 1 model (selected on val): {winning_key}")

    # Step 5: Shortcut ablation & problem-space mutation test (discard ablation model in memory).
    print("[5/7] Running shortcut ablation & problem-space mutation test...")
    shortcut_feature_names = get_feature_names(include_format_shortcuts=True)
    train_raw_urls = [raw_urls[i] for i in train_idx]
    val_raw_urls = [raw_urls[i] for i in val_idx]

    X_train_sc = _build_feature_matrix(train_raw_urls, shortcut_feature_names, include_format_shortcuts=True)
    X_val_sc = _build_feature_matrix(val_raw_urls, shortcut_feature_names, include_format_shortcuts=True)
    X_test_sc = _build_feature_matrix(test_raw_urls, shortcut_feature_names, include_format_shortcuts=True)

    # Match winning model architecture for an apples-to-apples ablation (NOT saved to disk).
    ablation_model = _instantiate_ml_model(winning_key)
    ablation_model.fit(X_train_sc, y_train)
    p_val_sc = ablation_model.predict_proba(X_val_sc)[:, 1]
    sc_thr = _tune_thresholds_on_validation(y_val, p_val_sc)
    p_test_sc = ablation_model.predict_proba(X_test_sc)[:, 1]

    # Mutate test PHISHING URLs only: prepend https://www. (skipping IP literals & existing www.)
    # and strip trailing "/".
    phish_mask = y_test == 1
    test_phish_urls = [u for u, is_p in zip(test_raw_urls, phish_mask.tolist()) if is_p]
    mutated_phish_urls = [_mutate_to_legit_formatting(u) for u in test_phish_urls]

    X_mut_invar = _build_feature_matrix(mutated_phish_urls, feature_names, include_format_shortcuts=False)
    X_mut_sc = _build_feature_matrix(mutated_phish_urls, shortcut_feature_names, include_format_shortcuts=True)

    invar_bin_thr = float(winning_thresholds["binary_f1_threshold"])
    sc_bin_thr = float(sc_thr["binary_f1_threshold"])

    # Recall before vs. after on test phishing URLs.
    p_invar_before = winning_model.predict_proba(X_test[phish_mask])[:, 1]
    p_invar_after = winning_model.predict_proba(X_mut_invar)[:, 1]
    rec_invar_before = float((p_invar_before >= invar_bin_thr).mean())
    rec_invar_after = float((p_invar_after >= invar_bin_thr).mean())
    shift_invar_pp = round((rec_invar_after - rec_invar_before) * 100.0, 6)

    p_sc_before = ablation_model.predict_proba(X_test_sc[phish_mask])[:, 1]
    p_sc_after = ablation_model.predict_proba(X_mut_sc)[:, 1]
    rec_sc_before = float((p_sc_before >= sc_bin_thr).mean())
    rec_sc_after = float((p_sc_after >= sc_bin_thr).mean())
    shift_sc_pp = round((rec_sc_after - rec_sc_before) * 100.0, 6)

    # Hard invariant: format-invariant model must show ~0.00 pp shift under https://www. + trailing-/ mutation.
    assert abs(shift_invar_pp) < 1e-6, (
        f"Format-invariance violated! Recall shifted by {shift_invar_pp} pp after https://www. mutation."
    )

    shortcut_ablation_section = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture_matched_to": winning_key,
        "ablation_model_saved_to_disk": False,
        "mutation_rule": (
            "On all test phishing URLs: force scheme to https://, prepend 'www.' "
            "(skipping IP literals and hosts already starting with 'www.'), and strip trailing '/'."
        ),
        "test_phishing_urls_mutated": int(len(mutated_phish_urls)),
        "format_invariant_model": {
            "feature_count": len(feature_names),
            "includes_format_shortcuts": False,
            "decision_threshold": round(invar_bin_thr, 6),
            "test_metrics": model_results[winning_key]["test_metrics"],
            "phishing_recall_before_mutation": round(rec_invar_before, 6),
            "phishing_recall_after_mutation": round(rec_invar_after, 6),
            "recall_shift_pp": shift_invar_pp,
            "max_abs_prob_delta": round(float(np.max(np.abs(p_invar_after - p_invar_before))), 8),
        },
        "shortcut_enabled_ablation_model": {
            "feature_count": len(shortcut_feature_names),
            "added_shortcut_features": list(SHORTCUT_FEATURE_NAMES),
            "decision_threshold": round(sc_bin_thr, 6),
            "test_metrics": _evaluate_predictions(y_test, p_test_sc, sc_bin_thr),
            "phishing_recall_before_mutation": round(rec_sc_before, 6),
            "phishing_recall_after_mutation": round(rec_sc_after, 6),
            "recall_shift_pp": shift_sc_pp,
            "max_abs_prob_delta": round(float(np.max(np.abs(p_sc_after - p_sc_before))), 8),
        },
    }

    bare_homepage_section = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Measures how often legitimate vs. phishing URLs carry a path or query string. "
            "PhiUSIIL contains many bare legitimate homepages, which is an important academic limitation."
        ),
        "deduplicated_full_dataset": _bare_homepage_audit(X_all, y, feature_names, "deduplicated_full_dataset"),
        "test_split": _bare_homepage_audit(X_test, y_test, feature_names, "test_split"),
    }

    # Explicitly free the discarded ablation model before writing reports.
    del ablation_model, X_train_sc, X_val_sc, X_test_sc, X_mut_sc

    # Step 6: Connect winning Layer 1 model to existing Layer 2 evaluator hook.
    print("[6/7] Calling existing ml/eval_deceptive.py hook with winning Layer 1 model...")

    def _layer1_predict_proba(refanged_urls: list[str]) -> list[float]:
        # Verified: run_deceptive_evaluation() already applies refang_url() before this call.
        X_fx = _build_feature_matrix(refanged_urls, feature_names, include_format_shortcuts=False)
        probs = winning_model.predict_proba(X_fx)[:, 1]
        return [float(p) for p in probs]

    deceptive_section = run_deceptive_evaluation(
        layer1_predict_proba=_layer1_predict_proba,
        layer1_model_name=winning_key,
        decision_threshold=invar_bin_thr,
    )
    deceptive_section["fixture_label"] = (
        "Synthetic 40-case defanged stress-test fixture (NOT real-world PH prevalence; "
        "used to verify Layer 2 catches brand spoofing missed by lexical Layer 1 ML)."
    )
    deceptive_section["layer1_triage_thresholds"] = {
        "binary_f1_threshold_used_above": round(invar_bin_thr, 6),
        "suspicious_threshold": winning_thresholds["suspicious_threshold"],
        "high_risk_threshold": winning_thresholds["high_risk_threshold"],
    }

    # First merge deceptive_domain_stress_test via existing helper, then merge our new sections.
    merge_into_robustness_report(deceptive_section, report_path=DEFAULT_ROBUSTNESS_REPORT_PATH)
    with DEFAULT_ROBUSTNESS_REPORT_PATH.open("r", encoding="utf-8") as fh:
        robustness_payload = json.load(fh)
    robustness_payload["shortcut_ablation_and_mutation"] = shortcut_ablation_section
    robustness_payload["bare_homepage_bias_audit"] = bare_homepage_section
    _write_json(DEFAULT_ROBUSTNESS_REPORT_PATH, robustness_payload)

    # Verify merge did not clobber any of the three top-level robustness sections.
    with DEFAULT_ROBUSTNESS_REPORT_PATH.open("r", encoding="utf-8") as fh:
        reloaded = json.load(fh)
    for required_key in (
        "deceptive_domain_stress_test",
        "shortcut_ablation_and_mutation",
        "bare_homepage_bias_audit",
    ):
        assert required_key in reloaded, f"robustness_report.json lost required key: {required_key}"
    assert reloaded["deceptive_domain_stress_test"]["layer1_vs_layer1_plus_layer2"]["status"] == "evaluated"

    # Step 7: Write feature_schema.json, feature_importances.json, and metrics.json.
    print("[7/7] Writing feature_schema.json, feature_importances.json, and metrics.json...")
    generated_at = datetime.now(timezone.utc).isoformat()
    total_models_mb = round(sum(m["size_bytes"] for m in saved_models_meta.values()) / (1024 * 1024), 4)

    feature_schema_payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": generated_at,
        "include_format_shortcuts": False,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "shortcut_features_excluded": list(SHORTCUT_FEATURE_NAMES),
        "normalization_notes": (
            "strip whitespace, lowercase scheme/host, strip trailing '/'. "
            "When include_format_shortcuts=False, lexical features are computed on a "
            "scheme-less, leading-'www.'-stripped (only when subdomain == 'www' or starts "
            "with 'www.'), trailing-'/'-stripped view."
        ),
        "banned_precomputed_csv_columns": BANNED_CSV_COLUMNS,
        "winning_model_key": winning_key,
        "saved_models": saved_models_meta,
    }
    _write_json(FEATURE_SCHEMA_PATH, feature_schema_payload)

    importances_payload = _extract_feature_importances(winning_key, winning_model, feature_names)
    _write_json(FEATURE_IMPORTANCES_PATH, importances_payload)

    metrics_payload = {
        "generated_at_utc": generated_at,
        "environment": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "dataset": {
            "source_relpath": RAW_CSV_PATH.relative_to(REPO_ROOT).as_posix(),
            "columns_loaded": ["URL", "label"],
            "target_inversion": "is_phishing = 1 - label",
            **data_stats,
        },
        "splits": split_stats,
        "feature_count": len(feature_names),
        "include_format_shortcuts": False,
        "winning_model_key": winning_key,
        "winning_model_selection_rule": (
            "Highest validation PR-AUC (tie-break: ROC-AUC, F1, lowest Brier score) among the 4 ML models."
        ),
        "winning_model_thresholds": winning_thresholds,
        "saved_models": saved_models_meta,
        "total_saved_models_mb": total_models_mb,
        "models": model_results,
        "total_training_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    _write_json(METRICS_PATH, metrics_payload)

    # Print crisp stop-gate summary directly from saved artifacts.
    print("\n=== 5-MODEL TEST METRICS (FORMAT-INVARIANT, UNTOUCHED eTLD+1 TEST SPLIT) ===")
    header = (
        f"{'Model':26s} | {'PR-AUC':7s} | {'ROC-AUC':7s} | {'F1':7s} | {'Prec':7s} | "
        f"{'Rec':7s} | {'FPR':7s} | {'Brier(V)':8s} | {'ms/1k':7s} | {'TP/FP/TN/FN'}"
    )
    print(header)
    print("-" * len(header))
    for k in ["dummy_heuristic_baseline", *ml_keys]:
        tm = model_results[k]["test_metrics"]
        vb = model_results[k]["validation_metrics_at_binary_f1"]["brier_score"]
        star = "*" if k == winning_key else " "
        print(
            f"{k + star:26s} | {tm['pr_auc']:7.4f} | {tm['roc_auc']:7.4f} | {tm['f1']:7.4f} | "
            f"{tm['precision']:7.4f} | {tm['recall']:7.4f} | {tm['fpr']:7.4f} | {vb:8.4f} | "
            f"{tm['latency_ms_per_1000_urls']:7.2f} | {tm['tp']}/{tm['fp']}/{tm['tn']}/{tm['fn']}"
        )

    print("\n=== SHORTCUT ABLATION & MUTATION TEST (https://www. + strip trailing '/') ===")
    fi = shortcut_ablation_section["format_invariant_model"]
    sc = shortcut_ablation_section["shortcut_enabled_ablation_model"]
    print(
        f"Format-invariant : before={fi['phishing_recall_before_mutation']*100:.2f}% -> "
        f"after={fi['phishing_recall_after_mutation']*100:.2f}% (shift={fi['recall_shift_pp']:+.4f} pp)"
    )
    print(
        f"Shortcut-enabled : before={sc['phishing_recall_before_mutation']*100:.2f}% -> "
        f"after={sc['phishing_recall_after_mutation']*100:.2f}% (shift={sc['recall_shift_pp']:+.4f} pp)"
    )

    print("\n=== BARE-HOMEPAGE BIAS AUDIT (TEST SPLIT) ===")
    for cname, cinfo in bare_homepage_section["test_split"]["classes"].items():
        print(
            f"{cname:26s}: has_path={cinfo['has_path_pct']:.2f}% | "
            f"bare_homepage={cinfo['bare_homepage_no_path_pct']:.2f}% | "
            f"has_query={cinfo['has_query_pct']:.2f}%"
        )

    print("\n=== LAYER 1 vs LAYER 1+2 (SYNTHETIC 40-CASE STRESS-TEST FIXTURE) ===")
    comp = reloaded["deceptive_domain_stress_test"]["layer1_vs_layer1_plus_layer2"]
    m1 = comp["layer1_only"]["metrics"]
    m12 = comp["layer1_plus_layer2"]["metrics"]
    print(f"Decision threshold used: {reloaded['deceptive_domain_stress_test']['decision_threshold']}")
    print(f"Layer 1 only     : Acc={m1['accuracy']:.4f} Prec={m1['precision']:.4f} Rec={m1['recall']:.4f} F1={m1['f1']:.4f} FP={m1['fp']} FN={m1['fn']}")
    print(f"Layer 1 + Layer 2: Acc={m12['accuracy']:.4f} Prec={m12['precision']:.4f} Rec={m12['recall']:.4f} F1={m12['f1']:.4f} FP={m12['fp']} FN={m12['fn']}")

    print("\n=== ARTIFACT SIZES (MB) ===")
    for p in sorted(ARTIFACTS_DIR.iterdir()):
        if p.is_file():
            print(f"{p.name:38s}: {p.stat().st_size / (1024 * 1024):.4f} MB ({p.stat().st_size:,} bytes)")
    print(f"Total 4 ML models combined            : {total_models_mb:.4f} MB")
    print(f"\n[ok] Completed in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
