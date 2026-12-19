"""Offline Layer 2 deceptive-domain detector for LinkGuard PH.

Architectural Role (Layer 1 vs. Layer 2 separation):
    Layer 1 is the primary ML classifier trained strictly on lexical URL features
    from the UCI PhiUSIIL dataset WITHOUT hardcoding Philippine brand names.
    This module implements Layer 2: a transparent, offline heuristic engine backed
    by ``backend/artifacts/brand_registry.json`` (~40 curated everyday Philippine
    and global brands). Keeping these layers separate prevents benchmark
    contamination while still catching targeted local spoofing attacks.

What this module detects (zero network calls):
    1. Exact ``eTLD+1`` official-domain match note ("Matches registered official
       domain in registry" — indicator only; Layer 1 ML MUST still run).
    2. Brand-in-subdomain / userinfo / path / TLD mismatch detection when the
       registered domain (``eTLD+1``) does not belong to that brand.
    3. ASCII confusable skeleton normalization (``0->o``, ``1->l``, ``rn->m``,
       etc.) combined with ``rapidfuzz`` Levenshtein and Damerau-Levenshtein
       edit distances (up to ``<= 2``, scaled down for short 3–5 char brands
       to avoid false positives on everyday words like ``api`` or ``sms``).
    4. Punycode (``xn--``) decoding and mixed-script Unicode / invisible-char
       detection using Python's stdlib ``unicodedata`` (no external homoglyph
       packages such as ``confusable-homoglyphs``).

Strict Offline Safety Guarantee:
    This module NEVER fetches, pings, resolves DNS for, curls, or opens any URL.
    Public-suffix parsing uses ``tldextract.TLDExtract(suffix_list_urls=())``.
"""

from __future__ import annotations

import ipaddress
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import tldextract
from rapidfuzz.distance import DamerauLevenshtein, Levenshtein

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = REPO_ROOT / "backend" / "artifacts" / "brand_registry.json"

# Bundled Public Suffix List only — suffix_list_urls=() guarantees zero network I/O.
_OFFLINE_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

OFFICIAL_MATCH_NOTE = "Matches registered official domain in registry"

# Common English dictionary words that happen to be brand names. We still check
# them in subdomains, userinfo, exact SLD/TLD mismatches, and confusable/typosquat
# attacks, but skip standalone path-token matches so benign paths like
# "/smart-tips" or "/apple-pie" do not trigger noise.
_PATH_AMBIGUOUS_BRAND_TOKENS = frozenset({"apple", "globe", "grab", "smart"})

# Multi-character visual digraphs MUST be replaced BEFORE single-character
# substitutions so sequences like "rn" become "m" instead of staying "rn".
# ("nn" is intentionally omitted to avoid distorting legitimate words such as
# "banner", "connect", or "unionbank".)
_ASCII_MULTI_CHAR_SUBS: tuple[tuple[str, str], ...] = (
    ("rn", "m"),
    ("vv", "w"),
    ("cl", "d"),
)

# Single-character ASCII confusable/leetspeak map.
# Both candidate tokens AND official brand tokens pass through this exact same
# canonicalizer so e.g. "bpi" -> "bpl" and "bp1" -> "bpl", and "paypal" and
# "paypa1" / "paypai" both collapse to "paypal".
_ASCII_SINGLE_CHAR_MAP = str.maketrans(
    {
        "0": "o",
        "1": "l",
        "i": "l",
        "|": "l",
        "!": "l",
        "2": "z",
        "3": "e",
        "4": "a",
        "@": "a",
        "5": "s",
        "$": "s",
        "6": "g",
        "9": "g",
        "7": "t",
        "8": "b",
    }
)

# Small stdlib-only map of high-frequency Cyrillic and Greek visual homoglyphs
# used exclusively AFTER Unicode script detection so decoded punycode domains
# like "pаypal.example" (Cyrillic U+0430) can also identify the spoofed brand.
_UNICODE_CONFUSABLE_MAP = str.maketrans(
    {
        # Cyrillic lowercase & uppercase lookalikes
        "\u0430": "a",  # а
        "\u0410": "a",  # А
        "\u0432": "b",  # в
        "\u0412": "b",  # В
        "\u0441": "c",  # с
        "\u0421": "c",  # С
        "\u0435": "e",  # е
        "\u0415": "e",  # Е
        "\u0455": "s",  # ѕ
        "\u0405": "s",  # Ѕ
        "\u0456": "i",  # і
        "\u0406": "i",  # І
        "\u0458": "j",  # ј
        "\u043a": "k",  # к
        "\u041a": "k",  # К
        "\u04cf": "l",  # ӏ
        "\u043c": "m",  # м
        "\u041c": "m",  # М
        "\u043d": "h",  # н
        "\u041d": "h",  # Н
        "\u043e": "o",  # о
        "\u041e": "o",  # О
        "\u0440": "p",  # р
        "\u0420": "p",  # Р
        "\u0442": "t",  # т
        "\u0422": "t",  # Т
        "\u0443": "y",  # у
        "\u0423": "y",  # У
        "\u0445": "x",  # х
        "\u0425": "x",  # Х
        "\u04bb": "h",  # һ
        "\u0501": "d",  # ԁ
        "\u051b": "q",  # ԛ
        "\u051d": "w",  # ԝ
        # Greek lowercase & uppercase lookalikes
        "\u03b1": "a",  # α
        "\u0391": "a",  # Α
        "\u03b2": "b",  # β
        "\u0392": "b",  # Β
        "\u03b5": "e",  # ε
        "\u0395": "e",  # Ε
        "\u03b9": "i",  # ι
        "\u0399": "i",  # Ι
        "\u03ba": "k",  # κ
        "\u039a": "k",  # Κ
        "\u03bc": "m",  # μ
        "\u039c": "m",  # Μ
        "\u03bd": "v",  # ν
        "\u039d": "n",  # Ν
        "\u03bf": "o",  # ο
        "\u039f": "o",  # Ο
        "\u03c1": "p",  # ρ
        "\u03a1": "p",  # Ρ
        "\u03c4": "t",  # τ
        "\u03a4": "t",  # Τ
        "\u03c5": "u",  # υ
        "\u03c7": "x",  # χ
        "\u03a7": "x",  # Χ
        "\u03b6": "z",  # ζ
        "\u0396": "z",  # Ζ
    }
)

# Severity -> noisy-OR heuristic boost contribution.
# Official matches contribute 0.0 (indicator only; never suppress Layer 1 ML).
_SEVERITY_BOOST = {
    "high": 0.72,
    "medium": 0.35,
    "low": 0.15,
    "info": 0.0,
}

# Known Unicode script prefixes extracted from unicodedata.name(ch).
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class BrandEntry:
    """Validated entry loaded from ``backend/artifacts/brand_registry.json``."""

    id: str
    display_name: str
    region: str
    category: str
    official_domains: tuple[str, ...]
    brand_tokens: tuple[str, ...]
    allow_substring_in_sld: bool
    source_note: str
    verified_date: str


@dataclass(frozen=True)
class BrandRegistry:
    """Immutable in-memory index of the curated non-exhaustive brand registry."""

    schema_version: str
    registry_type: str
    coverage_disclaimer: str
    brands: tuple[BrandEntry, ...]
    official_domain_to_brands: dict[str, tuple[BrandEntry, ...]]
    brand_token_to_entry: dict[str, BrandEntry]


@dataclass
class DeceptiveSignal:
    """Structured explanation for one Layer 2 deceptive-domain finding."""

    code: str
    severity: str
    message: str
    location: str
    brand_id: str | None = None
    brand_name: str | None = None
    official_domains: list[str] = field(default_factory=list)
    observed_token: str | None = None
    skeleton_observed: str | None = None
    skeleton_brand: str | None = None
    levenshtein_distance: int | None = None
    damerau_levenshtein_distance: int | None = None
    decoded_host: str | None = None
    scripts_detected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeceptiveDomainResult:
    """Complete offline Layer 2 analysis result for a single URL."""

    url_normalized: str
    hostname_raw: str
    decoded_hostname: str
    registered_domain: str
    sld: str
    subdomain: str
    path: str
    has_userinfo_at: bool
    punycode_labels: list[str]
    scripts_detected: list[str]
    has_mixed_scripts: bool
    is_official_registry_match: bool
    official_match_note: str | None
    official_match_indicator_only: bool
    should_still_run_ml: bool
    matched_brand_ids: list[str]
    heuristic_flagged: bool
    max_severity: str
    risk_boost_suggested: float
    registry_coverage_disclaimer: str
    signals: list[DeceptiveSignal] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["signals"] = [s.to_dict() for s in self.signals]
        return data


def refang_url(raw_url: str) -> str:
    """Convert defanged notation (``hxxps://``, ``[.]``, ``[@]``) strictly in memory.

    Why this exists:
        Test fixtures and academic reports defang suspect strings so readers
        cannot accidentally click them. Refanging lets the offline lexical
        analyzer parse the hostname with ``urlsplit`` and ``tldextract`` without
        ever opening a network connection.
    """
    text = raw_url.strip()
    text = re.sub(r"^hxxps://", "https://", text, flags=re.IGNORECASE)
    text = re.sub(r"^hxxp://", "http://", text, flags=re.IGNORECASE)
    text = text.replace("[.]", ".").replace("(.)", ".")
    text = text.replace("[@]", "@").replace("[:]", ":")
    return text


def normalize_url_for_parsing(raw_url: str) -> str:
    """Strip whitespace and prepend a synthetic scheme if absent for ``urlsplit``."""
    text = refang_url(raw_url)
    if not text:
        return ""
    if "://" not in text:
        return f"http://{text}"
    return text


def load_brand_registry(path: Path | None = None) -> BrandRegistry:
    """Load and index ``brand_registry.json`` from disk."""
    registry_path = path or DEFAULT_REGISTRY_PATH
    with registry_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    brands: list[BrandEntry] = []
    domain_map: dict[str, list[BrandEntry]] = {}
    token_map: dict[str, BrandEntry] = {}

    for item in payload.get("brands", []):
        entry = BrandEntry(
            id=str(item["id"]).strip().lower(),
            display_name=str(item["display_name"]).strip(),
            region=str(item.get("region", "")).strip(),
            category=str(item.get("category", "")).strip(),
            official_domains=tuple(str(d).strip().lower() for d in item["official_domains"]),
            brand_tokens=tuple(str(t).strip().lower() for t in item["brand_tokens"]),
            allow_substring_in_sld=bool(item.get("allow_substring_in_sld", False)),
            source_note=str(item.get("source_note", "")).strip(),
            verified_date=str(item.get("verified_date", "")).strip(),
        )
        brands.append(entry)
        for dom in entry.official_domains:
            domain_map.setdefault(dom, []).append(entry)
        for tok in entry.brand_tokens:
            token_map[tok] = entry

    return BrandRegistry(
        schema_version=str(payload.get("schema_version", "1.0.0")),
        registry_type=str(payload.get("registry_type", "curated_non_exhaustive_offline_heuristic")),
        coverage_disclaimer=str(payload.get("coverage_disclaimer", "")),
        brands=tuple(brands),
        official_domain_to_brands={k: tuple(v) for k, v in domain_map.items()},
        brand_token_to_entry=token_map,
    )


def unicode_to_latin_skeleton(text: str) -> str:
    """Fold Cyrillic/Greek homoglyphs and combining marks into plain ASCII Latin.

    Why we use stdlib ``unicodedata`` instead of ``confusable-homoglyphs``:
        Avoiding extra third-party dependencies keeps the deployment footprint
        small for Render Free (512 MB RAM) and makes every mapping rule fully
        auditable during oral defense.
    """
    translated = text.translate(_UNICODE_CONFUSABLE_MAP)
    # NFKD separates accented characters (e.g. "é" -> "e" + combining acute)
    # so stripping combining marks (category "Mn") reveals the base Latin letter.
    decomposed = unicodedata.normalize("NFKD", translated)
    without_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFKC", without_marks).lower()


def ascii_confusable_skeleton(text: str) -> str:
    """Normalize visual ASCII lookalikes (``0->o``, ``1->l``, ``rn->m``, etc.).

    Both the candidate label and the official brand token pass through this same
    function before comparison so the transformation is symmetric.
    """
    lowered = unicode_to_latin_skeleton(text)
    for source_seq, target_seq in _ASCII_MULTI_CHAR_SUBS:
        lowered = lowered.replace(source_seq, target_seq)
    return lowered.translate(_ASCII_SINGLE_CHAR_MAP)


def _max_allowed_edit_distance(brand_token: str) -> int:
    """Scale maximum Levenshtein / Damerau-Levenshtein distance by token length.

    Why length scaling matters:
        A blanket distance <= 2 flags unrelated 3-letter words (e.g. ``api`` vs
        ``bpi``, ``sms`` vs ``sss``). Scaling keeps distance <= 2 for standard
        brand names (>= 6 chars) while reducing false positives on short names:
          - len <= 3: 0 (exact token or confusable-skeleton match only)
          - len 4–5:  1 (single typo/transposition or confusable-skeleton match)
          - len >= 6: 2 (up to 2 edits or confusable-skeleton match)
    """
    length = len(brand_token)
    if length <= 3:
        return 0
    if length <= 5:
        return 1
    return 2


def _classify_char_script(ch: str) -> str | None:
    """Return a coarse Unicode script name for a character using stdlib ``unicodedata``.

    Returns ``None`` for Common/inherited punctuation, digits, and combining marks
    so normal ASCII hostnames like ``bdo-123.com.ph`` report only ``["LATIN"]``.
    """
    category = unicodedata.category(ch)
    # Ignore ASCII digits, punctuation, separators, and combining marks.
    if not category.startswith("L"):
        return None

    name = unicodedata.name(ch, "")
    if not name:
        return "UNKNOWN"

    # Typical names look like "LATIN SMALL LETTER A", "CYRILLIC SMALL LETTER O",
    # "GREEK SMALL LETTER OMICRON", "CJK UNIFIED IDEOGRAPH-...".
    first_word = name.split(" ", 1)[0].upper()
    if first_word in {
        "LATIN",
        "CYRILLIC",
        "GREEK",
        "ARABIC",
        "HEBREW",
        "DEVANAGARI",
        "THAI",
        "HANGUL",
        "HIRAGANA",
        "KATAKANA",
        "CJK",
        "ARMENIAN",
        "GEORGIAN",
        "CHEROKEE",
        "BENGALI",
        "TAMIL",
        "TELUGU",
        "GURMUKHI",
        "GUJARATI",
        "KANNADA",
        "MALAYALAM",
        "LAO",
        "MYANMAR",
        "ETHIOPIC",
    }:
        return first_word
    # Fallback for rare scripts whose names start with "MODIFIER" or "SCRIPT".
    return first_word


def _analyze_unicode_and_punycode(hostname: str) -> tuple[str, list[str], list[str], list[str], list[str], bool]:
    """Decode ``xn--`` punycode labels offline and inspect Unicode script mixing.

    Returns:
        (decoded_hostname, punycode_labels, malformed_punycode_labels,
         all_scripts, invisible_chars_labels, has_mixed_scripts)
    """
    labels = hostname.split(".") if hostname else []
    decoded_labels: list[str] = []
    punycode_labels: list[str] = []
    malformed_labels: list[str] = []
    invisible_labels: list[str] = []
    scripts_overall: set[str] = set()
    has_mixed_scripts = False

    for label in labels:
        decoded_label = label
        if label.lower().startswith("xn--"):
            punycode_labels.append(label)
            try:
                decoded_label = label.encode("ascii").decode("idna")
            except (UnicodeError, ValueError):
                malformed_labels.append(label)
                decoded_label = label

        decoded_labels.append(decoded_label)

        label_scripts: set[str] = set()
        for ch in decoded_label:
            if unicodedata.category(ch) == "Cf":
                invisible_labels.append(decoded_label)
            script = _classify_char_script(ch)
            if script:
                label_scripts.add(script)
                scripts_overall.add(script)

        if len(label_scripts) > 1:
            has_mixed_scripts = True

    if len(scripts_overall) > 1:
        has_mixed_scripts = True

    return (
        ".".join(decoded_labels),
        punycode_labels,
        malformed_labels,
        sorted(scripts_overall),
        sorted(set(invisible_labels)),
        has_mixed_scripts,
    )


def _is_ip_literal(hostname: str) -> bool:
    """Return True if ``hostname`` is a valid IPv4 or IPv6 literal."""
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _extract_domain_parts_offline(hostname: str) -> tuple[str, str, str]:
    """Extract ``(registered_domain, sld, subdomain)`` strictly offline.

    Fallback for non-PSL suffixes:
        Because ``suffix_list_urls=()`` relies on a frozen bundled Public Suffix
        List, reserved TLDs (e.g. ``.example``, ``.test``) and newly launched
        real-world gTLDs return ``ext.suffix == ""`` in ``tldextract``, which
        shifts the real SLD into ``ext.subdomain``. For non-IP multi-label hosts
        with an empty suffix, fall back to splitting the last two labels so
        ``gacsh.example`` resolves to ``sld="gacsh"`` and ``subdomain=""``.
    """
    if not hostname:
        return "", "", ""
    ext = _OFFLINE_EXTRACTOR(hostname)
    if ext.suffix:
        registered = (ext.top_domain_under_public_suffix or hostname).lower()
        sld = (ext.domain or "").lower()
        subdomain = (ext.subdomain or "").lower()
        return registered, sld, subdomain

    if _is_ip_literal(hostname):
        return hostname.lower(), "", ""

    labels = hostname.lower().split(".")
    if len(labels) >= 2:
        registered = f"{labels[-2]}.{labels[-1]}"
        sld = labels[-2]
        subdomain = ".".join(labels[:-2])
        return registered, sld, subdomain

    return hostname.lower(), hostname.lower(), ""


def _tokenize_ascii_candidates(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens after folding homoglyphs."""
    folded = unicode_to_latin_skeleton(unquote(text))
    return [tok for tok in _TOKEN_SPLIT_RE.split(folded) if tok]


def _severity_rank(severity: str) -> int:
    order = {"info": 0, "low": 1, "medium": 2, "high": 3}
    return order.get(severity, 0)


def _compute_noisy_or_boost(signals: list[DeceptiveSignal]) -> tuple[str, float]:
    """Combine signal severities smoothly into a bounded ``[0.0, 0.95]`` boost."""
    if not signals:
        return "info", 0.0

    max_sev = "info"
    not_phish_prob = 1.0
    for sig in signals:
        if _severity_rank(sig.severity) > _severity_rank(max_sev):
            max_sev = sig.severity
        contrib = _SEVERITY_BOOST.get(sig.severity, 0.0)
        not_phish_prob *= 1.0 - contrib

    boost = round(min(0.95, 1.0 - not_phish_prob), 4)
    return max_sev, boost


def _check_domain_label_against_brands(
    sld: str,
    decoded_hostname: str,
    registered_domain: str,
    registry: BrandRegistry,
) -> list[DeceptiveSignal]:
    """Check the registered domain's SLD against brand tokens, skeletons, and edit distance."""
    signals: list[DeceptiveSignal] = []
    if not sld:
        return signals

    sld_folded = unicode_to_latin_skeleton(sld)
    sld_collapsed = re.sub(r"[^a-z0-9]", "", sld_folded)
    sld_tokens = [tok for tok in _TOKEN_SPLIT_RE.split(sld_folded) if tok]

    # Candidate strings from the registered SLD:
    # - hyphen/separator-free full SLD (catches "g-cash.example" -> "gcash")
    # - individual separated tokens (catches "bdo-login.example" -> "bdo")
    candidate_strings: list[tuple[str, bool]] = []
    if sld_collapsed:
        candidate_strings.append((sld_collapsed, True))
    for tok in sld_tokens:
        if tok != sld_collapsed:
            candidate_strings.append((tok, False))

    seen_brand_codes: set[tuple[str, str]] = set()

    def _add_once(sig: DeceptiveSignal) -> None:
        key = (sig.brand_id or "", sig.code)
        if key not in seen_brand_codes:
            seen_brand_codes.add(key)
            signals.append(sig)

    for cand_raw, is_full_sld in candidate_strings:
        cand_skel = ascii_confusable_skeleton(cand_raw)

        for brand_token, entry in registry.brand_token_to_entry.items():
            brand_skel = ascii_confusable_skeleton(brand_token)

            # A. Exact brand token in a non-official eTLD+1 (e.g., gcash.xyz, bdo-verify.example).
            if cand_raw == brand_token:
                # If raw Unicode had non-ASCII homoglyphs (e.g., Cyrillic "а"), label it as homoglyph.
                has_non_ascii = any(ord(ch) > 127 for ch in sld)
                code = "unicode_homoglyph_brand" if has_non_ascii else (
                    "brand_tld_mismatch" if is_full_sld else "brand_in_compound_sld"
                )
                msg = (
                    f"Hostname uses lookalike Unicode characters impersonating {entry.display_name} "
                    f"on unofficial domain '{registered_domain}'."
                    if has_non_ascii
                    else (
                        f"Registered domain '{registered_domain}' uses brand name '{brand_token}' "
                        f"with an unofficial domain/TLD (official: {', '.join(entry.official_domains)})."
                        if is_full_sld
                        else f"Registered domain '{registered_domain}' embeds brand name '{brand_token}' "
                        f"inside a compound domain label (official: {', '.join(entry.official_domains)})."
                    )
                )
                _add_once(
                    DeceptiveSignal(
                        code=code,
                        severity="high",
                        message=msg,
                        location="registered_domain",
                        brand_id=entry.id,
                        brand_name=entry.display_name,
                        official_domains=list(entry.official_domains),
                        observed_token=sld,
                        skeleton_observed=cand_skel,
                        skeleton_brand=brand_skel,
                        levenshtein_distance=0,
                        damerau_levenshtein_distance=0,
                        decoded_host=decoded_hostname,
                    )
                )
                continue

            # B. ASCII / Unicode confusable-skeleton exact match (e.g., g00gle, paypa1, rnicrosoft, bd0).
            if cand_skel == brand_skel:
                lev = int(Levenshtein.distance(cand_raw, brand_token))
                dl = int(DamerauLevenshtein.distance(cand_raw, brand_token))
                _add_once(
                    DeceptiveSignal(
                        code="confusable_skeleton_match",
                        severity="high",
                        message=(
                            f"Domain label '{cand_raw}' normalizes to the same visual skeleton "
                            f"('{cand_skel}') as {entry.display_name} "
                            f"(official: {', '.join(entry.official_domains)})."
                        ),
                        location="registered_domain",
                        brand_id=entry.id,
                        brand_name=entry.display_name,
                        official_domains=list(entry.official_domains),
                        observed_token=cand_raw,
                        skeleton_observed=cand_skel,
                        skeleton_brand=brand_skel,
                        levenshtein_distance=lev,
                        damerau_levenshtein_distance=dl,
                        decoded_host=decoded_hostname,
                    )
                )
                continue

            # C. Unseparated brand substring inside a longer SLD (only for brands explicitly
            #    flagged safe in brand_registry.json, avoiding "pineapple" -> "apple").
            if is_full_sld and entry.allow_substring_in_sld and len(cand_raw) > len(brand_token):
                if brand_token in cand_raw or brand_skel in cand_skel:
                    # Prefer explicit substring signal only when not already matched identically.
                    is_skel_sub = brand_token not in cand_raw
                    _add_once(
                        DeceptiveSignal(
                            code="brand_confusable_substring_in_sld" if is_skel_sub else "brand_substring_in_sld",
                            severity="high",
                            message=(
                                f"Registered domain '{registered_domain}' embeds "
                                f"{'a lookalike form of ' if is_skel_sub else ''}{entry.display_name} "
                                f"('{brand_token}') in an unofficial domain "
                                f"(official: {', '.join(entry.official_domains)})."
                            ),
                            location="registered_domain",
                            brand_id=entry.id,
                            brand_name=entry.display_name,
                            official_domains=list(entry.official_domains),
                            observed_token=sld,
                            skeleton_observed=cand_skel,
                            skeleton_brand=brand_skel,
                            decoded_host=decoded_hostname,
                        )
                    )
                    continue

            # D. Fuzzy typosquat check via rapidfuzz Levenshtein & Damerau-Levenshtein.
            max_dist = _max_allowed_edit_distance(brand_token)
            if max_dist == 0:
                continue

            # Quick length guard avoids comparing unrelated long strings to short brands.
            if abs(len(cand_raw) - len(brand_token)) > max_dist and abs(len(cand_skel) - len(brand_skel)) > max_dist:
                continue

            lev_raw = int(Levenshtein.distance(cand_raw, brand_token))
            dl_raw = int(DamerauLevenshtein.distance(cand_raw, brand_token))
            lev_skel = int(Levenshtein.distance(cand_skel, brand_skel))
            dl_skel = int(DamerauLevenshtein.distance(cand_skel, brand_skel))

            best_lev = min(lev_raw, lev_skel)
            best_dl = min(dl_raw, dl_skel)
            best_dist = min(best_lev, best_dl)

            if 0 < best_dist <= max_dist:
                _add_once(
                    DeceptiveSignal(
                        code="typosquat_edit_distance",
                        severity="high",
                        message=(
                            f"Domain label '{cand_raw}' is within edit distance {best_dist} "
                            f"(Levenshtein={best_lev}, Damerau-Levenshtein={best_dl}) of "
                            f"{entry.display_name} (official: {', '.join(entry.official_domains)})."
                        ),
                        location="registered_domain",
                        brand_id=entry.id,
                        brand_name=entry.display_name,
                        official_domains=list(entry.official_domains),
                        observed_token=cand_raw,
                        skeleton_observed=cand_skel,
                        skeleton_brand=brand_skel,
                        levenshtein_distance=best_lev,
                        damerau_levenshtein_distance=best_dl,
                        decoded_host=decoded_hostname,
                    )
                )

    return signals


def _check_non_domain_brand_mentions(
    subdomain: str,
    userinfo: str,
    path: str,
    registered_domain: str,
    decoded_hostname: str,
    registry: BrandRegistry,
) -> list[DeceptiveSignal]:
    """Detect official brand names/domains placed inside subdomain, userinfo, or path."""
    signals: list[DeceptiveSignal] = []
    seen_keys: set[tuple[str, str, str]] = set()

    locations: list[tuple[str, str, str]] = [
        ("subdomain", subdomain, "high"),
        ("userinfo", userinfo, "high"),
        ("path", path, "medium"),
    ]

    for location, raw_text, severity in locations:
        if not raw_text:
            continue
        decoded_text = unicode_to_latin_skeleton(unquote(raw_text))
        tokens = _tokenize_ascii_candidates(raw_text)

        # 1. Exact official domain embedded in subdomain/userinfo/path
        #    (e.g., https://gcash.com.verify.example/ or https://gcash.com@evil.example/).
        for official_domain, entries in registry.official_domain_to_brands.items():
            pattern = re.compile(rf"(?<![a-z0-9]){re.escape(official_domain)}(?![a-z0-9])")
            if pattern.search(decoded_text):
                for entry in entries:
                    key = (entry.id, f"brand_domain_in_{location}", location)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    signals.append(
                        DeceptiveSignal(
                            code=f"brand_domain_in_{location}",
                            severity="high",
                            message=(
                                f"Official domain '{official_domain}' ({entry.display_name}) appears "
                                f"inside the URL {location}, while the actual registered domain is "
                                f"'{registered_domain}'."
                            ),
                            location=location,
                            brand_id=entry.id,
                            brand_name=entry.display_name,
                            official_domains=list(entry.official_domains),
                            observed_token=official_domain,
                            decoded_host=decoded_hostname,
                        )
                    )

        # 2. Brand token or confusable skeleton inside subdomain/userinfo/path.
        for tok in tokens:
            tok_skel = ascii_confusable_skeleton(tok)
            for brand_token, entry in registry.brand_token_to_entry.items():
                if location == "path" and brand_token in _PATH_AMBIGUOUS_BRAND_TOKENS:
                    continue
                brand_skel = ascii_confusable_skeleton(brand_token)
                matched_exact = tok == brand_token
                matched_skel = (not matched_exact) and (len(tok) >= 3) and (tok_skel == brand_skel)
                if not (matched_exact or matched_skel):
                    continue

                code = f"brand_in_{location}"
                key = (entry.id, code, location)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                signals.append(
                    DeceptiveSignal(
                        code=code,
                        severity=severity,
                        message=(
                            f"Brand '{entry.display_name}' token '{tok}' appears in the URL {location} "
                            f"while registered domain is '{registered_domain}' "
                            f"(official: {', '.join(entry.official_domains)})."
                        ),
                        location=location,
                        brand_id=entry.id,
                        brand_name=entry.display_name,
                        official_domains=list(entry.official_domains),
                        observed_token=tok,
                        skeleton_observed=tok_skel,
                        skeleton_brand=brand_skel,
                        decoded_host=decoded_hostname,
                    )
                )

    return signals


def analyze_deceptive_domain(
    raw_url: str,
    registry: BrandRegistry | None = None,
) -> DeceptiveDomainResult:
    """Run all offline Layer 2 deceptive-domain checks on a single URL string.

    Always sets ``should_still_run_ml = True``: even when ``eTLD+1`` matches a
    registered official domain, LinkGuard PH still evaluates Layer 1 ML because
    compromised legitimate domains and malicious hosted paths can still occur.
    """
    active_registry = registry if registry is not None else load_brand_registry()
    normalized = normalize_url_for_parsing(raw_url)

    parsed = urlsplit(normalized)
    hostname_raw = (parsed.hostname or "").strip().lower().rstrip(".")
    userinfo_parts = [p for p in (parsed.username or "", parsed.password or "") if p]
    userinfo = ":".join(userinfo_parts)
    has_userinfo_at = bool(userinfo or "@" in (parsed.netloc or ""))
    path = parsed.path or ""

    (
        decoded_hostname,
        punycode_labels,
        malformed_punycode_labels,
        scripts_detected,
        invisible_labels,
        has_mixed_scripts,
    ) = _analyze_unicode_and_punycode(hostname_raw)

    # Extract eTLD+1 on the decoded hostname (so punycode is analyzed cleanly).
    registered_domain, sld, subdomain = _extract_domain_parts_offline(decoded_hostname)
    raw_registered_domain, _, _ = _extract_domain_parts_offline(hostname_raw)

    # Check exact eTLD+1 match ONLY when the raw hostname is clean ASCII
    # (no punycode, no mixed-script Unicode, no invisible chars, no userinfo "@").
    is_clean_host = not punycode_labels and not has_mixed_scripts and not invisible_labels
    official_entries = (
        active_registry.official_domain_to_brands.get(raw_registered_domain, ())
        if is_clean_host
        else ()
    )

    if official_entries:
        matched_ids = sorted({entry.id for entry in official_entries})
        return DeceptiveDomainResult(
            url_normalized=normalized,
            hostname_raw=hostname_raw,
            decoded_hostname=decoded_hostname,
            registered_domain=raw_registered_domain,
            sld=sld,
            subdomain=subdomain,
            path=path,
            has_userinfo_at=has_userinfo_at,
            punycode_labels=punycode_labels,
            scripts_detected=scripts_detected,
            has_mixed_scripts=has_mixed_scripts,
            is_official_registry_match=True,
            official_match_note=OFFICIAL_MATCH_NOTE,
            official_match_indicator_only=True,
            should_still_run_ml=True,
            matched_brand_ids=matched_ids,
            heuristic_flagged=False,
            max_severity="info",
            risk_boost_suggested=0.0,
            registry_coverage_disclaimer=active_registry.coverage_disclaimer,
            signals=[
                DeceptiveSignal(
                    code="official_registry_match",
                    severity="info",
                    message=(
                        f"{OFFICIAL_MATCH_NOTE} ('{raw_registered_domain}'). "
                        "Indicator only — Layer 1 ML still runs."
                    ),
                    location="registered_domain",
                    brand_id=official_entries[0].id,
                    brand_name=official_entries[0].display_name,
                    official_domains=list(official_entries[0].official_domains),
                    observed_token=raw_registered_domain,
                    decoded_host=decoded_hostname,
                    scripts_detected=scripts_detected,
                )
            ],
        )

    signals: list[DeceptiveSignal] = []

    # 4a. Punycode (xn--) detection.
    if punycode_labels:
        signals.append(
            DeceptiveSignal(
                code="malformed_punycode" if malformed_punycode_labels else "punycode_idn",
                severity="high" if (malformed_punycode_labels or has_mixed_scripts) else "medium",
                message=(
                    f"Hostname contains malformed punycode label(s): {', '.join(malformed_punycode_labels)}."
                    if malformed_punycode_labels
                    else (
                        f"Hostname uses punycode/IDN label(s) ({', '.join(punycode_labels)}) "
                        f"decoding to '{decoded_hostname}'."
                    )
                ),
                location="hostname",
                observed_token=",".join(punycode_labels),
                decoded_host=decoded_hostname,
                scripts_detected=scripts_detected,
            )
        )

    # 4b. Mixed-script Unicode detection (stdlib unicodedata).
    if has_mixed_scripts:
        signals.append(
            DeceptiveSignal(
                code="mixed_script_unicode",
                severity="high",
                message=(
                    f"Hostname '{decoded_hostname}' mixes multiple Unicode scripts "
                    f"({', '.join(scripts_detected)}), a classic homoglyph spoofing pattern."
                ),
                location="hostname",
                observed_token=hostname_raw,
                decoded_host=decoded_hostname,
                scripts_detected=scripts_detected,
            )
        )
    elif any(script not in {"LATIN"} for script in scripts_detected):
        # Single non-Latin script (e.g. all-Cyrillic lookalike targeting a Latin brand).
        signals.append(
            DeceptiveSignal(
                code="non_latin_unicode_script",
                severity="medium",
                message=(
                    f"Hostname '{decoded_hostname}' contains non-Latin Unicode script "
                    f"({', '.join(scripts_detected)})."
                ),
                location="hostname",
                observed_token=hostname_raw,
                decoded_host=decoded_hostname,
                scripts_detected=scripts_detected,
            )
        )

    # 4c. Invisible Unicode format characters (e.g. zero-width spaces, category Cf).
    if invisible_labels:
        signals.append(
            DeceptiveSignal(
                code="invisible_unicode_chars",
                severity="high",
                message="Hostname contains invisible Unicode format characters (category Cf).",
                location="hostname",
                observed_token=",".join(invisible_labels),
                decoded_host=decoded_hostname,
                scripts_detected=scripts_detected,
            )
        )

    # 2 & 3. Registered domain (SLD) vs. brand tokens, skeletons, and edit distances.
    signals.extend(
        _check_domain_label_against_brands(
            sld=sld,
            decoded_hostname=decoded_hostname,
            registered_domain=registered_domain,
            registry=active_registry,
        )
    )

    # 2b. Brand mentions inside subdomain, userinfo ("@"), or path.
    signals.extend(
        _check_non_domain_brand_mentions(
            subdomain=subdomain,
            userinfo=userinfo,
            path=path,
            registered_domain=registered_domain,
            decoded_hostname=decoded_hostname,
            registry=active_registry,
        )
    )

    max_sev, boost = _compute_noisy_or_boost(signals)
    matched_brand_ids = sorted({s.brand_id for s in signals if s.brand_id})

    return DeceptiveDomainResult(
        url_normalized=normalized,
        hostname_raw=hostname_raw,
        decoded_hostname=decoded_hostname,
        registered_domain=registered_domain,
        sld=sld,
        subdomain=subdomain,
        path=path,
        has_userinfo_at=has_userinfo_at,
        punycode_labels=punycode_labels,
        scripts_detected=scripts_detected,
        has_mixed_scripts=has_mixed_scripts,
        is_official_registry_match=False,
        official_match_note=None,
        official_match_indicator_only=False,
        should_still_run_ml=True,
        matched_brand_ids=matched_brand_ids,
        heuristic_flagged=bool(signals),
        max_severity=max_sev,
        risk_boost_suggested=boost,
        registry_coverage_disclaimer=active_registry.coverage_disclaimer,
        signals=signals,
    )


def combine_layer1_and_layer2(
    layer1_probability: float,
    layer2_result: DeceptiveDomainResult,
) -> float:
    """Combine Layer 1 ML phishing probability with Layer 2 heuristic boost via noisy-OR.

    Formula:
        ``combined = 1 - (1 - p_layer1) * (1 - boost_layer2)``

    Why noisy-OR:
        - Output stays smoothly bounded inside ``[0.0, 1.0]``.
        - Never *lowers* Layer 1 ML risk (an official-domain indicator contributes
          ``boost = 0.0`` so compromised official sites stay detectable by ML).
        - High-severity deceptive-domain findings (``boost >= 0.72``) reliably
          escalate otherwise innocent-looking lexical URLs.
    """
    p1 = min(1.0, max(0.0, float(layer1_probability)))
    boost = min(0.95, max(0.0, float(layer2_result.risk_boost_suggested)))
    return round(1.0 - (1.0 - p1) * (1.0 - boost), 6)
