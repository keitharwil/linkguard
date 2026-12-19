"""Unit, anti-leakage, and AST import-order tests for Layer 1 feature extraction.

All URLs in this test suite use RFC 2606 safe domains (``.example``, ``.test``,
``.invalid``, ``example.com``), RFC 5737 TEST-NET-1 IP literals (``192.0.2.1``),
or offline string parsing only. Network sockets are blocked automatically.
"""

from __future__ import annotations

import ast
import math
import socket
from pathlib import Path

import pytest
from ml.features import extract_url_features, get_url_anatomy


@pytest.mark.parametrize(
    "base_url, mutated_url",
    [
        # Format-invariance invariant: adding https://, www., and trailing / must change NOTHING
        ("http://shop-portal.example/items", "https://www.shop-portal.example/items/"),
        ("login.test/account/help", "HTTPS://WWW.LOGIN.TEST/account/help///"),
    ],
)
def test_format_invariant_features_match_across_mutations(base_url, mutated_url):
    # Why: PhiUSIIL puts https://www. on 100% of legitimate rows and never ends them with /
    assert extract_url_features(base_url, include_format_shortcuts=False) == (
        extract_url_features(mutated_url, include_format_shortcuts=False)
    )


def test_www_and_keyword_boundary_guards():
    # Edge case: `www2.` must NOT be stripped like `www.`
    assert get_url_anatomy("https://www2.example.com/home")["subdomain"] == "www2"
    # Negative / false-positive guard: `author` must NOT trigger the `auth` phishing keyword
    benign = extract_url_features("https://library.example/author/guide")
    assert benign["suspicious_keyword_count"] == 0.0
    
from ml.features import (
    BASE_FEATURE_NAMES,
    SHORTCUT_FEATURE_NAMES,
    explain_url_signals,
    extract_registered_domain,
    extract_url_features,
    get_feature_names,
    get_url_anatomy,
    normalize_url,
)

ML_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def block_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately if any Layer 1 feature code attempts DNS or TCP I/O."""

    def _forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("Offline invariant violated: network call attempted!")

    monkeypatch.setattr(socket, "getaddrinfo", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)


@pytest.mark.parametrize(
    ("raw_url", "expected_flag"),
    [
        ("http://192.0.2.1/login", "is_ip_host"),
        ("https://example.com@portal.invalid/verify", "has_at_symbol"),
        ("https://example.com/@profile", "has_at_symbol"),
        ("https://xn--pypal-4ve.example/signin", "has_punycode"),
        ("https://bit.ly/3xYzAbC", "is_url_shortener"),
        ("https://portal.invalid//redirect/path", "has_double_slash_in_path"),
    ],
)
def test_happy_path_lexical_flags_and_finiteness(raw_url: str, expected_flag: str) -> None:
    feats = extract_url_features(raw_url, include_format_shortcuts=False)
    assert list(feats.keys()) == list(BASE_FEATURE_NAMES)
    assert all(isinstance(v, float) and math.isfinite(v) for v in feats.values())
    assert feats[expected_flag] == 1.0

    chips = explain_url_signals(raw_url, feats)
    assert isinstance(chips, list)
    assert len(chips) >= 1
    assert all({"code", "severity", "label", "detail", "value"}.issubset(c.keys()) for c in chips)


def test_at_symbol_in_fragment_does_not_trigger_userinfo_trick() -> None:
    feats = extract_url_features("https://docs.example.com/guide#section@2")
    assert feats["has_at_symbol"] == 0.0


@pytest.mark.parametrize(
    "raw_url",
    [
        "",
        "   ",
        "not a url",
        "HTTPS://EXAMPLE.COM/Path/",
        "http://[invalid",
        "example.com/docs/",
    ],
)
def test_edge_and_malformed_inputs_never_crash(raw_url: str) -> None:
    norm = normalize_url(raw_url)
    assert isinstance(norm, str)
    assert not norm.endswith("/") or norm == ""

    anatomy = get_url_anatomy(raw_url)
    assert set(anatomy.keys()) == {"scheme", "subdomain", "domain", "suffix", "path_and_query"}

    feats = extract_url_features(raw_url, include_format_shortcuts=False)
    assert len(feats) == len(BASE_FEATURE_NAMES)
    assert all(math.isfinite(v) for v in feats.values())


def test_uppercase_scheme_and_trailing_slash_normalization() -> None:
    assert normalize_url("  HTTPS://Sub.EXAMPLE.COM/Path/  ") == "https://sub.example.com/Path"
    assert normalize_url("https://example.com/") == "https://example.com"
    assert get_url_anatomy("online.example.com.ph/docs?v=1") == {
        "scheme": "",
        "subdomain": "online",
        "domain": "example",
        "suffix": "com.ph",
        "path_and_query": "/docs?v=1",
    }


@pytest.mark.parametrize(
    "benign_url",
    [
        "https://docs.example.com/guide/getting-started",
        "https://campus-library.test/research/author-index",
        "https://www.research-portal.invalid/papers/2026",
        "https://www2.example.com/about",
    ],
)
def test_benign_urls_avoid_suspicious_flags(benign_url: str) -> None:
    feats = extract_url_features(benign_url, include_format_shortcuts=False)
    assert feats["is_ip_host"] == 0.0
    assert feats["has_at_symbol"] == 0.0
    assert feats["has_punycode"] == 0.0
    assert feats["has_double_slash_in_path"] == 0.0
    assert feats["is_url_shortener"] == 0.0
    assert feats["is_high_abuse_tld"] == 0.0
    # Token-boundary guard: "author" MUST NOT match keyword "auth".
    assert feats["suspicious_keyword_count"] == 0.0


def test_www_stripping_respects_www2_and_two_label_hosts() -> None:
    # Leading "www." subdomain is stripped in format-invariant mode.
    f_plain = extract_url_features("http://example.com/docs", include_format_shortcuts=False)
    f_mut = extract_url_features("https://www.example.com/docs/", include_format_shortcuts=False)
    assert f_plain == f_mut

    # "www.online.example.com" strips only the leading "www." label.
    f_sub = extract_url_features("http://online.example.com/docs", include_format_shortcuts=False)
    f_sub_www = extract_url_features("https://www.online.example.com/docs/", include_format_shortcuts=False)
    assert f_sub == f_sub_www

    # "www2.example.com" MUST NOT be stripped to "example.com".
    f_www2 = extract_url_features("https://www2.example.com/docs", include_format_shortcuts=False)
    assert f_www2["subdomain_count"] == 1.0
    assert f_www2["host_length"] == float(len("www2.example.com"))

    # Two-label domain "www.com" MUST NOT be stripped.
    f_two_label = extract_url_features("https://www.com/docs", include_format_shortcuts=False)
    assert f_two_label["host_length"] == float(len("www.com"))
    assert f_two_label["subdomain_count"] == 0.0


@pytest.mark.parametrize(
    ("raw_url", "expected_etld1"),
    [
        ("https://online.bpi.com.ph/login", "bpi.com.ph"),
        ("https://www.sss.gov.ph/index", "sss.gov.ph"),
        ("https://verify.portal.example/step", "portal.example"),
        ("https://campus-library.test/catalog", "campus-library.test"),
        ("https://sub.host.invalid/docs", "host.invalid"),
        ("http://192.0.2.1:8080/check", "192.0.2.1"),
    ],
)
def test_offline_registered_domain_extraction(raw_url: str, expected_etld1: str) -> None:
    assert extract_registered_domain(raw_url) == expected_etld1


def test_format_shortcut_toggle_invariant() -> None:
    base = extract_url_features("https://www.example.com/docs", include_format_shortcuts=False)
    with_sc = extract_url_features("https://www.example.com/docs", include_format_shortcuts=True)

    assert get_feature_names(False) == list(BASE_FEATURE_NAMES)
    assert get_feature_names(True) == list(BASE_FEATURE_NAMES + SHORTCUT_FEATURE_NAMES)

    for sc_col in SHORTCUT_FEATURE_NAMES:
        assert sc_col not in base
        assert sc_col in with_sc
    assert with_sc["has_https"] == 1.0
    assert with_sc["has_www"] == 1.0


def test_layer1_features_has_zero_layer2_coupling() -> None:
    source = (ML_ROOT / "features.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="ml/features.py")

    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module)

    forbidden = {"ml.deceptive_domain", "deceptive_domain", "rapidfuzz"}
    assert imported_names.isdisjoint(forbidden), f"Forbidden Layer 2 imports: {imported_names & forbidden}"
    # Confirm code does not open or read brand_registry.json (exclude module docstring node).
    module_doc_node = (
        tree.body[0].value
        if (
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        )
        else None
    )
    non_doc_mentions = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "brand_registry.json" in node.value
        and node is not module_doc_node
    ]
    assert non_doc_mentions == []


def test_future_annotations_import_ordering_across_ml_tree() -> None:
    py_files = sorted(ML_ROOT.rglob("*.py"))
    assert py_files, "Expected Python files under ml/."

    for path in py_files:
        src = path.read_text(encoding="utf-8")
        # compile() catches `from __future__` placed after non-future imports.
        compile(src, str(path), "exec")
        tree = ast.parse(src, filename=str(path))
        seen_non_future_import = False
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                assert not seen_non_future_import, (
                    f"{path.relative_to(ML_ROOT.parent)} places `from __future__ import` after another import!"
                )
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                seen_non_future_import = True
