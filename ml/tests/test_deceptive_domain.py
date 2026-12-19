"""Unit and stress-test checks for the offline Layer 2 deceptive-domain module.

All URLs used here are either verified official domains (parsed purely as
strings, never fetched) or synthetic RFC 2606 ``.example`` / ``.test`` domains.
"""
from __future__ import annotations

import socket
import pytest

import json
from pathlib import Path

@pytest.fixture(autouse=True)
def block_network_calls(monkeypatch):
    """
    Fails immediately if any Layer 2 code attempts DNS lookup or TCP traffic.
    Why: LinkGuard PH must stay 100% offline when analyzing suspicious URLs.
    """
    def _forbid(*args, **kwargs):
        raise AssertionError("Offline invariant violated: network call attempted!")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)

from ml.deceptive_domain import (
    DEFAULT_REGISTRY_PATH,
    OFFICIAL_MATCH_NOTE,
    analyze_deceptive_domain,
    ascii_confusable_skeleton,
    combine_layer1_and_layer2,
    load_brand_registry,
    refang_url,
)
from ml.eval_deceptive import DEFAULT_FIXTURE_PATH, run_deceptive_evaluation


def test_registry_schema_and_disclaimer() -> None:
    raw = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    assert raw["brand_count"] == len(raw["brands"])
    assert 35 <= raw["brand_count"] <= 45
    assert "non-exhaustive" in raw["coverage_disclaimer"].lower()

    ids = [entry["id"] for entry in raw["brands"]]
    assert len(ids) == len(set(ids)), "Brand IDs must be unique."

    # Verify required global + PH brands requested in spec exist.
    required = {
        "gcash",
        "maya",
        "bdo",
        "bpi",
        "landbank",
        "shopee",
        "lazada",
        "lbc",
        "google",
        "facebook",
        "apple",
        "microsoft",
        "paypal",
    }
    assert required.issubset(set(ids))

    # Every official domain must be lowercase with no scheme or trailing slash.
    for entry in raw["brands"]:
        assert entry["official_domains"], f"{entry['id']} missing official_domains"
        assert entry["source_note"], f"{entry['id']} missing traceable source_note"
        for dom in entry["official_domains"]:
            assert dom == dom.lower()
            assert "://" not in dom and "/" not in dom


def test_official_match_is_indicator_only_and_still_runs_ml() -> None:
    registry = load_brand_registry()
    res = analyze_deceptive_domain("https://online.bpi.com.ph/login", registry=registry)
    assert res.is_official_registry_match is True
    assert res.official_match_note == OFFICIAL_MATCH_NOTE
    assert res.official_match_indicator_only is True
    assert res.should_still_run_ml is True
    assert res.heuristic_flagged is False
    assert res.risk_boost_suggested == 0.0

    # Official indicator MUST NOT suppress a high Layer 1 ML risk score.
    assert combine_layer1_and_layer2(0.83, res) == 0.83
    assert combine_layer1_and_layer2(0.04, res) == 0.04


def test_brand_in_subdomain_userinfo_and_path() -> None:
    registry = load_brand_registry()

    sub = analyze_deceptive_domain(
        refang_url("hxxps://gcash[.]com[.]verify-login[.]example/otp"),
        registry=registry,
    )
    assert sub.is_official_registry_match is False
    assert sub.heuristic_flagged is True
    assert any(s.location == "subdomain" and s.brand_id == "gcash" for s in sub.signals)

    userinfo = analyze_deceptive_domain(
        refang_url("hxxps://gcash[.]com[@]evil-portal[.]example/login"),
        registry=registry,
    )
    assert userinfo.has_userinfo_at is True
    assert userinfo.is_official_registry_match is False
    assert any(s.location == "userinfo" and s.brand_id == "gcash" for s in userinfo.signals)

    path_hit = analyze_deceptive_domain(
        refang_url("hxxps://parcel-fee[.]example/lbc/redelivery"),
        registry=registry,
    )
    assert path_hit.heuristic_flagged is True
    assert any(s.code == "brand_in_path" and s.brand_id == "lbc" for s in path_hit.signals)
    assert path_hit.max_severity == "medium"


def test_ascii_confusable_skeleton_and_rapidfuzz_distances() -> None:
    assert ascii_confusable_skeleton("g00g1e") == ascii_confusable_skeleton("google")
    assert ascii_confusable_skeleton("paypa1") == ascii_confusable_skeleton("paypal")
    assert ascii_confusable_skeleton("rnicrosoft") == ascii_confusable_skeleton("microsoft")
    assert ascii_confusable_skeleton("bd0") == ascii_confusable_skeleton("bdo")
    assert ascii_confusable_skeleton("bp1") == ascii_confusable_skeleton("bpi")

    registry = load_brand_registry()
    # Adjacent transposition: Damerau-Levenshtein = 1, Levenshtein = 2.
    transposed = analyze_deceptive_domain("https://gacsh.example/login", registry=registry)
    assert transposed.heuristic_flagged is True
    typo_sig = next(s for s in transposed.signals if s.code == "typosquat_edit_distance")
    assert typo_sig.brand_id == "gcash"
    assert typo_sig.damerau_levenshtein_distance == 1
    assert typo_sig.levenshtein_distance == 2

    # Confusable skeleton match on a short 3-letter brand ("bd0" -> "bdo").
    bdo_lookalike = analyze_deceptive_domain("https://bd0-verify.example/", registry=registry)
    assert any(s.code == "confusable_skeleton_match" and s.brand_id == "bdo" for s in bdo_lookalike.signals)


def test_punycode_mixed_script_and_invisible_unicode() -> None:
    registry = load_brand_registry()

    # Valid punycode decoding to Cyrillic 'а' inside "pаypal.example".
    puny = analyze_deceptive_domain("https://xn--pypal-4ve.example/login", registry=registry)
    assert puny.punycode_labels == ["xn--pypal-4ve"]
    assert puny.has_mixed_scripts is True
    assert "CYRILLIC" in puny.scripts_detected and "LATIN" in puny.scripts_detected
    codes = {s.code for s in puny.signals}
    assert {"punycode_idn", "mixed_script_unicode", "unicode_homoglyph_brand"}.issubset(codes)
    assert "paypal" in puny.matched_brand_ids

    # Malformed punycode must NOT crash and must emit malformed_punycode.
    bad_puny = analyze_deceptive_domain("https://xn--invalid_label$$$.example/", registry=registry)
    assert any(s.code == "malformed_punycode" for s in bad_puny.signals)

    # Invisible zero-width space (category Cf) inside hostname.
    zwsp = analyze_deceptive_domain("https://gc\u200bash.example/", registry=registry)
    assert any(s.code == "invisible_unicode_chars" for s in zwsp.signals)


def test_benign_edge_cases_avoid_false_positives() -> None:
    registry = load_brand_registry()
    benign_urls = [
        "https://secure-api-docs.example/v1/status",
        "https://pineapple-recipes.example/birthday/assets",
        "https://callback-hub.example/sms-alerts",
        "https://local-cafe.example/grab-a-bite",
        "https://home-tips.example/smart-energy-guide",
        "https://campus-library.test/research/catalog",
    ]
    for url in benign_urls:
        res = analyze_deceptive_domain(url, registry=registry)
        assert res.heuristic_flagged is False, f"Unexpected FP on {url}: {res.signals}"


def test_combine_layer1_and_layer2_monotonicity() -> None:
    registry = load_brand_registry()
    phish = analyze_deceptive_domain("https://paypa1-verify.example/login", registry=registry)
    combined = combine_layer1_and_layer2(0.08, phish)
    assert combined > 0.70
    assert combined <= 1.0


def test_stress_test_fixture_evaluation_and_layer1_hook() -> None:
    # Standalone Layer 2 run.
    standalone = run_deceptive_evaluation(fixture_path=DEFAULT_FIXTURE_PATH)
    m_any = standalone["layer2_standalone_any_signal"]["metrics"]
    assert m_any["fp"] == 0
    assert m_any["fn"] == 0
    assert m_any["precision"] == 1.0
    assert m_any["recall"] == 1.0
    assert standalone["layer1_vs_layer1_plus_layer2"]["status"] == "pending_ml_train_py"

    # Verify the Layer 1 hook interface works cleanly with a synthetic callback.
    with_hook = run_deceptive_evaluation(
        fixture_path=DEFAULT_FIXTURE_PATH,
        layer1_predict_proba=lambda urls: [0.10] * len(urls),
        layer1_model_name="synthetic_unit_test_callback",
    )
    comp = with_hook["layer1_vs_layer1_plus_layer2"]
    assert comp["status"] == "evaluated"
    assert comp["layer1_plus_layer2"]["metrics"]["recall"] > comp["layer1_only"]["metrics"]["recall"]
    assert comp["layer1_plus_layer2"]["metrics"]["fp"] == 0
