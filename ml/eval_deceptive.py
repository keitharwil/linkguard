"""Evaluate Layer 2 deceptive-domain detection (and optionally Layer 1 vs. Layer 1 + Layer 2).

Why this module exists separately from ``ml/train.py``:
    The primary PhiUSIIL ML benchmark must stay fair and uncontaminated (zero
    hardcoded Philippine brand rules inside Layer 1 training). This script runs
    the synthetic/defanged stress-test fixture ``ml/tests/deceptive_stress_test.json``
    and merges the results into ``backend/artifacts/robustness_report.json``.

    When ``ml/train.py`` is added, it can call ``run_deceptive_evaluation`` with
    its trained ``layer1_predict_proba`` callable to record a true side-by-side
    Layer 1 vs. Layer 1 + Layer 2 comparison. When run standalone without a
    trained model, it records Layer 2 standalone heuristic metrics and explicitly
    marks Layer 1 ML comparison as ``"pending_ml_train_py"`` (never inventing
    placeholder metrics).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Ensure repo root is importable when invoked as `python ml/eval_deceptive.py`.
ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.deceptive_domain import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    analyze_deceptive_domain,
    combine_layer1_and_layer2,
    load_brand_registry,
    refang_url,
)

DEFAULT_FIXTURE_PATH = ML_DIR / "tests" / "deceptive_stress_test.json"
DEFAULT_ROBUSTNESS_REPORT_PATH = REPO_ROOT / "backend" / "artifacts" / "robustness_report.json"


def _compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute exact confusion matrix and classification metrics without inventing defaults."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    total = tp + fp + tn + fn

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "false_positive_rate": round(fpr, 6),
    }


def _category_breakdown(
    cases: list[dict[str, Any]],
    preds: list[int],
) -> dict[str, dict[str, Any]]:
    """Summarize detection/false-positive counts per fixture category."""
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for case, pred in zip(cases, preds):
        grouped[str(case["category"])].append((int(case["is_phishing"]), int(pred)))

    summary: dict[str, dict[str, Any]] = {}
    for category, pairs in sorted(grouped.items()):
        total = len(pairs)
        correct = sum(1 for yt, yp in pairs if yt == yp)
        flagged = sum(1 for _, yp in pairs if yp == 1)
        summary[category] = {
            "total": total,
            "flagged_as_phishing": flagged,
            "correct": correct,
            "accuracy": round(correct / total, 6) if total else 0.0,
        }
    return summary


def run_deceptive_evaluation(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    layer1_predict_proba: Callable[[list[str]], list[float]] | None = None,
    layer1_model_name: str | None = None,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    """Run Layer 2 standalone (and optional Layer 1 vs. Layer 1 + Layer 2) evaluation."""
    registry = load_brand_registry(registry_path)
    with fixture_path.open("r", encoding="utf-8") as fh:
        fixture = json.load(fh)

    cases: list[dict[str, Any]] = list(fixture.get("cases", []))
    refanged_urls = [refang_url(c["defanged_url"]) for c in cases]
    y_true = [int(c["is_phishing"]) for c in cases]

    layer2_results = [analyze_deceptive_domain(url, registry=registry) for url in refanged_urls]
    layer2_preds = [1 if res.heuristic_flagged else 0 for res in layer2_results]
    layer2_high_only_preds = [1 if res.max_severity == "high" else 0 for res in layer2_results]

    layer1_probs: list[float] | None = None
    layer1_preds: list[int] | None = None
    combined_probs: list[float] | None = None
    combined_preds: list[int] | None = None

    if layer1_predict_proba is not None:
        raw_probs = layer1_predict_proba(refanged_urls)
        layer1_probs = [round(float(p), 6) for p in raw_probs]
        layer1_preds = [1 if p >= decision_threshold else 0 for p in layer1_probs]
        combined_probs = [
            combine_layer1_and_layer2(p1, res)
            for p1, res in zip(layer1_probs, layer2_results)
        ]
        combined_preds = [1 if p >= decision_threshold else 0 for p in combined_probs]

    per_case: list[dict[str, Any]] = []
    for idx, (case, res) in enumerate(zip(cases, layer2_results)):
        row: dict[str, Any] = {
            "id": case["id"],
            "defanged_url": case["defanged_url"],
            "category": case["category"],
            "is_phishing": int(case["is_phishing"]),
            "registered_domain": res.registered_domain,
            "is_official_registry_match": res.is_official_registry_match,
            "official_match_note": res.official_match_note,
            "layer2_flagged": res.heuristic_flagged,
            "layer2_max_severity": res.max_severity,
            "layer2_boost": res.risk_boost_suggested,
            "layer2_signal_codes": [s.code for s in res.signals],
            "matched_brand_ids": res.matched_brand_ids,
        }
        if layer1_probs is not None and layer1_preds is not None and combined_probs is not None and combined_preds is not None:
            row["layer1_probability"] = layer1_probs[idx]
            row["layer1_pred"] = layer1_preds[idx]
            row["layer1_plus_layer2_probability"] = combined_probs[idx]
            row["layer1_plus_layer2_pred"] = combined_preds[idx]
        per_case.append(row)

    section: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fixture_relpath": fixture_path.relative_to(REPO_ROOT).as_posix(),
        "fixture_safety_notice": fixture.get("safety_notice", ""),
        "registry_relpath": registry_path.relative_to(REPO_ROOT).as_posix(),
        "registry_brand_count": len(registry.brands),
        "registry_coverage_disclaimer": registry.coverage_disclaimer,
        "decision_threshold": decision_threshold,
        "layer2_standalone_any_signal": {
            "metrics": _compute_binary_metrics(y_true, layer2_preds),
            "by_category": _category_breakdown(cases, layer2_preds),
        },
        "layer2_standalone_high_severity_only": {
            "metrics": _compute_binary_metrics(y_true, layer2_high_only_preds),
            "by_category": _category_breakdown(cases, layer2_high_only_preds),
        },
        "per_case_results": per_case,
    }

    if layer1_preds is not None and combined_preds is not None:
        section["layer1_vs_layer1_plus_layer2"] = {
            "status": "evaluated",
            "layer1_model_name": layer1_model_name or "unspecified",
            "combination_formula": "1 - (1 - p_layer1) * (1 - boost_layer2)",
            "layer1_only": {
                "metrics": _compute_binary_metrics(y_true, layer1_preds),
                "by_category": _category_breakdown(cases, layer1_preds),
            },
            "layer1_plus_layer2": {
                "metrics": _compute_binary_metrics(y_true, combined_preds),
                "by_category": _category_breakdown(cases, combined_preds),
            },
        }
    else:
        section["layer1_vs_layer1_plus_layer2"] = {
            "status": "pending_ml_train_py",
            "note": (
                "Layer 1 ML model (ml/train.py) has not been created yet. "
                "Re-run run_deceptive_evaluation() from ml/train.py with its trained "
                "layer1_predict_proba callable to populate true Layer 1 vs. "
                "Layer 1 + Layer 2 metrics without benchmark contamination."
            ),
        }

    return section


def merge_into_robustness_report(
    section: dict[str, Any],
    report_path: Path = DEFAULT_ROBUSTNESS_REPORT_PATH,
) -> Path:
    """Update only the ``deceptive_domain_stress_test`` key of ``robustness_report.json``."""
    existing: dict[str, Any] = {}
    if report_path.exists():
        with report_path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict):
                existing = loaded

    existing["deceptive_domain_stress_test"] = section
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2, allow_nan=False)
        fh.write("\n")
    return report_path


def main() -> int:
    section = run_deceptive_evaluation()
    report_path = merge_into_robustness_report(section)
    m_any = section["layer2_standalone_any_signal"]["metrics"]
    m_high = section["layer2_standalone_high_severity_only"]["metrics"]
    print(f"[ok] Saved deceptive-domain evaluation into {report_path}")
    print(
        f"     Layer 2 (any signal):  Acc={m_any['accuracy']} Prec={m_any['precision']} "
        f"Rec={m_any['recall']} F1={m_any['f1']} "
        f"(TP={m_any['tp']}, FP={m_any['fp']}, TN={m_any['tn']}, FN={m_any['fn']})"
    )
    print(
        f"     Layer 2 (high only):   Acc={m_high['accuracy']} Prec={m_high['precision']} "
        f"Rec={m_high['recall']} F1={m_high['f1']} "
        f"(TP={m_high['tp']}, FP={m_high['fp']}, TN={m_high['tn']}, FN={m_high['fn']})"
    )
    print(f"     Layer 1 vs L1+L2:      {section['layer1_vs_layer1_plus_layer2']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
