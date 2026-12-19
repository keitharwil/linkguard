"""Offline Layer 1 lexical URL feature extraction for LinkGuard PH.

Strict Separation & Offline Safety Guarantees:
    - This module NEVER fetches, pings, resolves DNS for, curls, or opens any URL.
    - Public-suffix parsing uses ``tldextract.TLDExtract(suffix_list_urls=())`` so
      it relies solely on the bundled Public Suffix List snapshot.
    - Layer 1 MUST stay uncontaminated by Layer 2 brand heuristics: this file does
      NOT import ``ml.deceptive_domain`` or ``rapidfuzz``, and does NOT read
      ``backend/artifacts/brand_registry.json``.
    - This module does NOT refang defanged strings (``hxxps://``, ``[.]``, ``[@]``);
      any fixture refanging belongs strictly in evaluation harnesses.

Why Format-Invariant Canonicalization Matters:
    The PhiUSIIL audit (``backend/artifacts/audit_report.json``) showed that
    100.0% of legitimate rows start with ``https://www.`` and 0.0% end with ``/``.
    If those tokens stay inside ``url_length``, ``subdomain_count``, or
    ``dot_count``, ML models can reconstruct ``has_https`` and ``has_www``
    indirectly even when explicit flags are dropped. Therefore, when
    ``include_format_shortcuts=False`` (the deployed default), features are
    computed on a scheme-less, leading-``www.``-stripped (only when ``subdomain``
    is ``"www"`` or starts with ``"www."``), trailing-``/``-stripped view.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import tldextract

# Single module-level extractor using the bundled Public Suffix List only.
# suffix_list_urls=() guarantees zero HTTP requests even on a cold environment.
_OFFLINE_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

# Strict RFC-3986-style scheme detector (must begin with ASCII letter).
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")

# Percent-encoding sequence detector (e.g., %20, %2F, %3a).
_PERCENT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")

# Non-alphanumeric splitter used for token-boundary keyword matching so
# partial substrings like "auth" inside "author" never cause false hits.
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Control characters (including CR/LF/NUL/tabs) stripped before parsing.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

# Well-known URL shortener registered domains (eTLD+1 exact match only).
# Kept intentionally compact and documented; contains no consumer target brands.
URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "bitly.com",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "v.gd",
        "buff.ly",
        "cutt.ly",
        "rb.gy",
        "shorturl.at",
        "tiny.cc",
        "rebrand.ly",
        "s.id",
        "lnkd.in",
        "adf.ly",
        "bl.ink",
        "shorte.st",
        "t.ly",
        "u.to",
        "x.co",
        "trib.al",
        "mcaf.ee",
        "qr.ae",
    }
)

# Publicly documented low-cost / frequently abused TLDs (suffix match only).
# Presence is a weak lexical indicator, NOT proof of maliciousness.
HIGH_ABUSE_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "zip",
        "mov",
        "click",
        "link",
        "rest",
        "icu",
        "buzz",
        "cam",
        "work",
        "support",
        "monster",
        "shop",
        "site",
        "online",
        "live",
        "info",
        "cfd",
        "sbs",
    }
)

# Generic phishing action/credential keywords (NO brand names).
# Matched strictly on non-alphanumeric token boundaries.
SUSPICIOUS_KEYWORDS: frozenset[str] = frozenset(
    {
        "login",
        "signin",
        "logon",
        "verify",
        "verification",
        "update",
        "secure",
        "security",
        "account",
        "banking",
        "password",
        "passcode",
        "confirm",
        "wallet",
        "otp",
        "reset",
        "unlock",
        "billing",
        "invoice",
        "suspend",
        "suspended",
        "urgent",
        "claim",
        "reward",
        "voucher",
        "webscr",
        "auth",
        "authenticate",
        "recover",
        "recovery",
        "kyc",
    }
)

# Explicit ordered feature schemas so training and inference always align.
BASE_FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "subdomain_length",
    "tld_length",
    "subdomain_count",
    "path_depth",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "digit_count",
    "letter_count",
    "special_char_count",
    "query_param_count",
    "equals_count",
    "qmark_count",
    "ampersand_count",
    "percent_encoded_count",
    "longest_token_length",
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "host_digit_ratio",
    "host_hyphen_ratio",
    "url_entropy",
    "host_entropy",
    "has_path",
    "has_query",
    "is_ip_host",
    "has_punycode",
    "has_at_symbol",
    "has_double_slash_in_path",
    "has_non_default_port",
    "has_non_ascii_host",
    "is_url_shortener",
    "is_high_abuse_tld",
    "suspicious_keyword_count",
)

SHORTCUT_FEATURE_NAMES: tuple[str, ...] = (
    "has_https",
    "has_www",
)


@dataclass(frozen=True)
class _ParsedURLParts:
    """Normalized structural decomposition of a raw URL string."""

    raw_cleaned: str
    normalized_url: str
    scheme: str  # Lowercase explicit scheme, or "" when input was scheme-less.
    userinfo: str
    host: str  # Lowercase hostname without brackets or port.
    port: int | None
    path: str  # Trailing "/" stripped.
    query: str
    fragment: str
    subdomain: str
    domain: str
    suffix: str
    registered_domain: str
    is_ip: bool
    has_at_in_pre_fragment: bool
    host_is_bracketed_ipv6: bool


def _shannon_entropy(text: str) -> float:
    """Compute base-2 Shannon entropy of a string; returns 0.0 when empty."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = -sum((cnt / length) * math.log2(cnt / length) for cnt in counts.values())
    return float(entropy) if math.isfinite(entropy) else 0.0


def _try_parse_ip(host: str) -> bool:
    """Return True if ``host`` is a valid IPv4 or IPv6 literal."""
    if not host:
        return False
    candidate = host.strip("[]")
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def _split_domain_parts(host: str) -> tuple[str, str, str, str, bool]:
    """Extract ``(subdomain, domain, suffix, registered_domain, is_ip)`` offline.

    Why the empty-suffix fallback exists:
        ``tldextract.TLDExtract(suffix_list_urls=())`` recognizes real public
        suffixes such as ``.com.ph`` and ``.gov.ph``, but intentionally leaves
        ``suffix == ""`` for RFC 2606 reserved TLDs (``.example``, ``.test``,
        ``.invalid``). Falling back to the last two labels for non-IP hosts keeps
        both offline evaluation and domain-grouped splitting accurate.
    """
    if not host:
        return "", "", "", "", False

    is_ip = _try_parse_ip(host)
    if is_ip:
        ip_clean = host.strip("[]")
        return "", ip_clean, "", ip_clean, True

    extracted = _OFFLINE_EXTRACTOR(host)
    sub = (extracted.subdomain or "").lower()
    dom = (extracted.domain or "").lower()
    suf = (extracted.suffix or "").lower()

    if suf and dom:
        return sub, dom, suf, f"{dom}.{suf}", False

    labels = [lbl for lbl in host.strip(".").lower().split(".") if lbl]
    if len(labels) >= 2:
        suf = labels[-1]
        dom = labels[-2]
        sub = ".".join(labels[:-2])
        return sub, dom, suf, f"{dom}.{suf}", False

    single = labels[0] if labels else host.lower()
    return "", single, "", single, False


def _strip_leading_www(
    subdomain: str,
    domain: str,
    suffix: str,
    host: str,
    is_ip: bool,
) -> tuple[str, str]:
    """Strip a leading ``www`` label ONLY when it is truly a subdomain.

    Why this guard matters:
        - ``www.example.com`` -> ``subdomain="www"`` -> stripped to ``example.com``.
        - ``www.online.bpi.com.ph`` -> ``subdomain="www.online"`` -> ``online.bpi.com.ph``.
        - ``www2.example.com`` -> ``subdomain="www2"`` -> UNCHANGED.
        - ``www.com`` (2-label domain) -> ``subdomain=""`` -> UNCHANGED.
    """
    if is_ip or not host:
        return subdomain, host

    if subdomain == "www":
        new_sub = ""
    elif subdomain.startswith("www."):
        new_sub = subdomain[4:]
    else:
        return subdomain, host

    parts = [p for p in (new_sub, domain, suffix) if p]
    new_host = ".".join(parts)
    return new_sub, new_host


def _safe_split_url(raw_cleaned: str) -> tuple[str, str, str, str, str]:
    """Safely run ``urllib.parse.urlsplit`` even on malformed bracket/space strings.

    Returns ``(explicit_scheme_lower, netloc, path, query, fragment)``.
    """
    scheme_match = _SCHEME_RE.match(raw_cleaned)
    explicit_scheme = scheme_match.group(1).lower() if scheme_match else ""
    parse_target = raw_cleaned if explicit_scheme else f"http://{raw_cleaned}"

    try:
        split = urlsplit(parse_target)
        return (
            explicit_scheme,
            split.netloc,
            split.path,
            split.query,
            split.fragment,
        )
    except ValueError:
        # Malformed IPv6 brackets (e.g. "http://[invalid") trigger ValueError in urlsplit.
        # Fall back to a deterministic manual split so we never crash on untrusted strings.
        without_scheme = parse_target.split("://", 1)[1] if "://" in parse_target else parse_target
        before_frag, _, frag = without_scheme.partition("#")
        before_query, _, query = before_frag.partition("?")
        if "/" in before_query:
            netloc, rest = before_query.split("/", 1)
            path = f"/{rest}"
        else:
            netloc, path = before_query, ""
        return explicit_scheme, netloc, path, query, frag


def _split_authority(netloc: str) -> tuple[str, str, int | None, bool]:
    """Extract ``(userinfo, host_lower, port_or_none, is_bracketed_ipv6)`` safely."""
    if not netloc:
        return "", "", None, False

    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
    else:
        userinfo, hostport = "", netloc

    hostport = hostport.strip()
    if not hostport:
        return userinfo, "", None, False

    # Bracketed IPv6 literal, e.g. "[2001:db8::1]:8443"
    if hostport.startswith("["):
        closing = hostport.find("]")
        if closing != -1:
            host = hostport[1:closing].lower()
            remainder = hostport[closing + 1 :]
            port: int | None = None
            if remainder.startswith(":"):
                port_text = remainder[1:]
                if port_text.isdigit():
                    port_val = int(port_text)
                    if 0 <= port_val <= 65535:
                        port = port_val
            return userinfo, host, port, True
        # Unclosed bracket — preserve cleaned token without crashing.
        return userinfo, hostport.lstrip("[").lower(), None, False

    # Standard host or host:port (avoid misreading bare IPv6 colons as port).
    if hostport.count(":") == 1:
        host_part, port_part = hostport.rsplit(":", 1)
        if port_part.isdigit():
            port_val = int(port_part)
            port = port_val if 0 <= port_val <= 65535 else None
            return userinfo, host_part.lower().rstrip("."), port, False
        if port_part == "":
            return userinfo, host_part.lower().rstrip("."), None, False

    return userinfo, hostport.lower().rstrip("."), None, False


def _parse_url_parts(raw_url: str) -> _ParsedURLParts:
    """Clean, parse, and decompose a raw URL string strictly offline."""
    if not isinstance(raw_url, str):
        raw_url = "" if raw_url is None else str(raw_url)

    cleaned = _CONTROL_CHARS_RE.sub("", raw_url).strip()
    if not cleaned:
        return _ParsedURLParts(
            raw_cleaned="",
            normalized_url="",
            scheme="",
            userinfo="",
            host="",
            port=None,
            path="",
            query="",
            fragment="",
            subdomain="",
            domain="",
            suffix="",
            registered_domain="",
            is_ip=False,
            has_at_in_pre_fragment=False,
            host_is_bracketed_ipv6=False,
        )

    pre_fragment = cleaned.split("#", 1)[0]
    has_at_in_pre_fragment = "@" in pre_fragment

    scheme, netloc, raw_path, query, fragment = _safe_split_url(cleaned)

    # Whitespace inside the candidate authority usually indicates prose such as "not a url".
    if any(ch.isspace() for ch in netloc):
        # Preserve raw string safely with empty registered domain rather than crashing.
        return _ParsedURLParts(
            raw_cleaned=cleaned,
            normalized_url=cleaned.rstrip("/"),
            scheme=scheme,
            userinfo="",
            host=netloc.lower(),
            port=None,
            path=raw_path.rstrip("/"),
            query=query,
            fragment=fragment,
            subdomain="",
            domain="",
            suffix="",
            registered_domain="",
            is_ip=False,
            has_at_in_pre_fragment=has_at_in_pre_fragment,
            host_is_bracketed_ipv6=False,
        )

    userinfo, host, port, is_bracketed_ipv6 = _split_authority(netloc)
    path = raw_path.rstrip("/")

    # Rebuild canonical normalized URL (lowercased scheme + host, trailing "/" stripped).
    authority_parts = ""
    if userinfo:
        authority_parts += f"{userinfo}@"
    host_display = f"[{host}]" if is_bracketed_ipv6 else host
    authority_parts += host_display
    if port is not None:
        authority_parts += f":{port}"

    prefix = f"{scheme}://" if scheme else ""
    normalized_url = f"{prefix}{authority_parts}{path}"
    if query:
        normalized_url += f"?{query}"
    if fragment:
        normalized_url += f"#{fragment}"

    subdomain, domain, suffix, registered_domain, is_ip = _split_domain_parts(host)

    return _ParsedURLParts(
        raw_cleaned=cleaned,
        normalized_url=normalized_url,
        scheme=scheme,
        userinfo=userinfo,
        host=host,
        port=port,
        path=path,
        query=query,
        fragment=fragment,
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=registered_domain,
        is_ip=is_ip,
        has_at_in_pre_fragment=has_at_in_pre_fragment,
        host_is_bracketed_ipv6=is_bracketed_ipv6,
    )


def normalize_url(raw_url: str) -> str:
    """Canonicalize a URL string: strip whitespace, lowercase scheme/host, strip trailing ``/``.

    Never fetches any URL and never raises on empty or malformed input.
    """
    return _parse_url_parts(raw_url).normalized_url


def extract_registered_domain(raw_url: str) -> str:
    """Extract the offline registered domain (``eTLD+1``) or IP literal from ``raw_url``.

    Used for leakage-free domain-grouped splitting in ``ml/train.py``.
    """
    return _parse_url_parts(raw_url).registered_domain


def get_url_anatomy(raw_url: str) -> dict[str, str]:
    """Return structured URL anatomy for UI inspection cards."""
    parts = _parse_url_parts(raw_url)
    path_and_query = parts.path
    if parts.query:
        path_and_query = f"{path_and_query}?{parts.query}"
    return {
        "scheme": parts.scheme,
        "subdomain": parts.subdomain,
        "domain": parts.domain,
        "suffix": parts.suffix,
        "path_and_query": path_and_query,
    }


def get_feature_names(include_format_shortcuts: bool = False) -> list[str]:
    """Return the exact ordered feature list for Layer 1 training and inference."""
    if include_format_shortcuts:
        return list(BASE_FEATURE_NAMES + SHORTCUT_FEATURE_NAMES)
    return list(BASE_FEATURE_NAMES)


def _match_suspicious_keywords(text: str) -> list[str]:
    """Return sorted unique phishing keywords matching on non-alphanumeric boundaries."""
    if not text:
        return []
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(text.lower()) if tok}
    return sorted(tokens.intersection(SUSPICIOUS_KEYWORDS))


def extract_url_features(
    raw_url: str,
    include_format_shortcuts: bool = False,
) -> dict[str, float]:
    """Compute pure offline lexical URL features as finite floats.

    Args:
        raw_url: Untrusted URL string (analyzed strictly offline, never fetched).
        include_format_shortcuts:
            - ``False`` (default, deployed Layer 1): omits ``has_https`` and
              ``has_www``, and measures lengths/counts/entropy on a scheme-less,
              leading-``www.``-stripped, trailing-``/``-stripped view so models
              cannot learn PhiUSIIL's ``https://www.`` collection shortcut.
            - ``True`` (ablation experiment ONLY): keeps scheme and ``www.`` in
              the analyzed string and appends ``has_https`` and ``has_www``.
    """
    parts = _parse_url_parts(raw_url)

    if include_format_shortcuts:
        subdomain_view = parts.subdomain
        host_view = parts.host
        target_str = parts.normalized_url.split("#", 1)[0]
    else:
        subdomain_view, host_view = _strip_leading_www(
            subdomain=parts.subdomain,
            domain=parts.domain,
            suffix=parts.suffix,
            host=parts.host,
            is_ip=parts.is_ip,
        )
        # Reconstruct scheme-less, leading-www-stripped, trailing-/-stripped view.
        auth_view = f"{parts.userinfo}@" if parts.userinfo else ""
        host_disp = f"[{host_view}]" if parts.host_is_bracketed_ipv6 else host_view
        auth_view += host_disp
        if parts.port is not None:
            auth_view += f":{parts.port}"
        target_str = f"{auth_view}{parts.path}"
        if parts.query:
            target_str += f"?{parts.query}"

    url_len = len(target_str)
    host_len = len(host_view)
    path_len = len(parts.path)
    query_len = len(parts.query)
    sub_len = len(subdomain_view)
    tld_len = len(parts.suffix)

    subdomain_count = len([lbl for lbl in subdomain_view.split(".") if lbl]) if subdomain_view else 0
    path_segments = [seg for seg in parts.path.split("/") if seg]
    path_depth = len(path_segments)

    dot_count = target_str.count(".")
    hyphen_count = target_str.count("-")
    underscore_count = target_str.count("_")
    slash_count = target_str.count("/")
    equals_count = target_str.count("=")
    qmark_count = target_str.count("?")
    ampersand_count = target_str.count("&")
    percent_encoded_count = len(_PERCENT_ENCODED_RE.findall(target_str))

    digit_count = sum(1 for ch in target_str if ch.isdigit())
    letter_count = sum(1 for ch in target_str if ch.isalpha())
    special_char_count = sum(1 for ch in target_str if not ch.isalnum())

    query_param_count = (
        len([p for p in parts.query.split("&") if p]) if parts.query else 0
    )

    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(target_str.lower()) if tok]
    longest_token_length = max((len(tok) for tok in tokens), default=0)

    denom_url = float(url_len) if url_len > 0 else 1.0
    denom_host = float(host_len) if host_len > 0 else 1.0

    host_digit_count = sum(1 for ch in host_view if ch.isdigit())
    host_hyphen_count = host_view.count("-")

    has_punycode = any(lbl.startswith("xn--") for lbl in host_view.split(".") if lbl)
    has_non_ascii_host = any(ord(ch) > 127 for ch in host_view)
    has_double_slash_in_path = "//" in parts.path
    has_non_default_port = parts.port is not None and parts.port not in (80, 443)

    is_url_shortener = parts.registered_domain in URL_SHORTENERS
    is_high_abuse_tld = parts.suffix in HIGH_ABUSE_TLDS if parts.suffix else False
    matched_keywords = _match_suspicious_keywords(target_str)

    features: dict[str, float] = {
        "url_length": float(url_len),
        "host_length": float(host_len),
        "path_length": float(path_len),
        "query_length": float(query_len),
        "subdomain_length": float(sub_len),
        "tld_length": float(tld_len),
        "subdomain_count": float(subdomain_count),
        "path_depth": float(path_depth),
        "dot_count": float(dot_count),
        "hyphen_count": float(hyphen_count),
        "underscore_count": float(underscore_count),
        "slash_count": float(slash_count),
        "digit_count": float(digit_count),
        "letter_count": float(letter_count),
        "special_char_count": float(special_char_count),
        "query_param_count": float(query_param_count),
        "equals_count": float(equals_count),
        "qmark_count": float(qmark_count),
        "ampersand_count": float(ampersand_count),
        "percent_encoded_count": float(percent_encoded_count),
        "longest_token_length": float(longest_token_length),
        "digit_ratio": float(digit_count / denom_url),
        "letter_ratio": float(letter_count / denom_url),
        "special_char_ratio": float(special_char_count / denom_url),
        "host_digit_ratio": float(host_digit_count / denom_host),
        "host_hyphen_ratio": float(host_hyphen_count / denom_host),
        "url_entropy": _shannon_entropy(target_str),
        "host_entropy": _shannon_entropy(host_view),
        "has_path": 1.0 if path_len > 0 else 0.0,
        "has_query": 1.0 if query_len > 0 else 0.0,
        "is_ip_host": 1.0 if parts.is_ip else 0.0,
        "has_punycode": 1.0 if has_punycode else 0.0,
        "has_at_symbol": 1.0 if parts.has_at_in_pre_fragment else 0.0,
        "has_double_slash_in_path": 1.0 if has_double_slash_in_path else 0.0,
        "has_non_default_port": 1.0 if has_non_default_port else 0.0,
        "has_non_ascii_host": 1.0 if has_non_ascii_host else 0.0,
        "is_url_shortener": 1.0 if is_url_shortener else 0.0,
        "is_high_abuse_tld": 1.0 if is_high_abuse_tld else 0.0,
        "suspicious_keyword_count": float(len(matched_keywords)),
    }

    if include_format_shortcuts:
        has_https = parts.scheme == "https"
        has_www = parts.subdomain == "www" or parts.subdomain.startswith("www.")
        features["has_https"] = 1.0 if has_https else 0.0
        features["has_www"] = 1.0 if has_www else 0.0

    # Defensive check guaranteeing every emitted value is finite float.
    return {k: (float(v) if math.isfinite(float(v)) else 0.0) for k, v in features.items()}


def explain_url_signals(raw_url: str, features: dict[str, float]) -> list[dict[str, str]]:
    """Build deterministic plain-English signal chips grounded in extracted values."""
    signals: list[dict[str, str]] = []
    parts = _parse_url_parts(raw_url)

    if features.get("is_ip_host", 0.0) >= 1.0:
        signals.append(
            {
                "code": "ip_literal_host",
                "severity": "high",
                "label": "IP Address Host",
                "detail": f"Uses raw IP address '{parts.host}' instead of a registered domain name.",
                "value": parts.host,
            }
        )

    if features.get("has_at_symbol", 0.0) >= 1.0:
        signals.append(
            {
                "code": "at_symbol_trick",
                "severity": "high",
                "label": "'@' Authority Trick",
                "detail": "Contains '@' before any fragment, which browsers treat as userinfo separator.",
                "value": "present",
            }
        )

    if features.get("has_punycode", 0.0) >= 1.0:
        signals.append(
            {
                "code": "punycode_host",
                "severity": "high",
                "label": "Punycode (xn--) Host",
                "detail": "Hostname contains internationalized 'xn--' punycode encoding.",
                "value": parts.host,
            }
        )

    if features.get("has_non_ascii_host", 0.0) >= 1.0:
        signals.append(
            {
                "code": "non_ascii_host",
                "severity": "medium",
                "label": "Non-ASCII Hostname",
                "detail": "Hostname contains non-ASCII characters that may mask visual lookalikes.",
                "value": parts.host,
            }
        )

    if features.get("is_url_shortener", 0.0) >= 1.0:
        signals.append(
            {
                "code": "url_shortener",
                "severity": "medium",
                "label": "URL Shortener",
                "detail": f"Uses known shortener domain '{parts.registered_domain}', hiding the final destination.",
                "value": parts.registered_domain,
            }
        )

    if features.get("is_high_abuse_tld", 0.0) >= 1.0:
        signals.append(
            {
                "code": "high_abuse_tld",
                "severity": "medium",
                "label": f"Higher-Abuse TLD (.{parts.suffix})",
                "detail": f"Top-level domain '.{parts.suffix}' appears frequently in low-cost phishing campaigns.",
                "value": f".{parts.suffix}",
            }
        )

    if features.get("has_double_slash_in_path", 0.0) >= 1.0:
        signals.append(
            {
                "code": "double_slash_path",
                "severity": "medium",
                "label": "Extra '//' in Path",
                "detail": "Contains '//' inside the URL path, sometimes used in open-redirect lures.",
                "value": "present",
            }
        )

    if features.get("has_non_default_port", 0.0) >= 1.0 and parts.port is not None:
        signals.append(
            {
                "code": "non_default_port",
                "severity": "medium",
                "label": f"Non-Default Port ({parts.port})",
                "detail": f"Explicitly specifies port {parts.port} instead of standard web ports 80/443.",
                "value": str(parts.port),
            }
        )

    kw_count = int(features.get("suspicious_keyword_count", 0.0))
    if kw_count > 0:
        _, host_invar = _strip_leading_www(
            parts.subdomain, parts.domain, parts.suffix, parts.host, parts.is_ip
        )
        auth_prefix = f"{parts.userinfo}@" if parts.userinfo else ""
        kw_target = f"{auth_prefix}{host_invar}{parts.path}" + (f"?{parts.query}" if parts.query else "")
        matched = _match_suspicious_keywords(kw_target)
        signals.append(
            {
                "code": "suspicious_keywords",
                "severity": "medium" if kw_count >= 2 else "low",
                "label": f"{kw_count} Account/Action Keyword{'s' if kw_count != 1 else ''}",
                "detail": f"Matched lexical tokens: {', '.join(matched)}." if matched else "Matched lexical phishing tokens.",
                "value": str(kw_count),
            }
        )

    sub_count = int(features.get("subdomain_count", 0.0))
    if sub_count >= 3:
        signals.append(
            {
                "code": "deep_subdomains",
                "severity": "medium",
                "label": f"{sub_count} Subdomain Levels",
                "detail": "Deep subdomain nesting can obscure the true registered domain.",
                "value": str(sub_count),
            }
        )

    url_len = int(features.get("url_length", 0.0))
    if url_len >= 75:
        signals.append(
            {
                "code": "long_url",
                "severity": "low",
                "label": f"Long URL ({url_len} chars)",
                "detail": "Unusually long URLs (format-stripped) can hide misleading parameters.",
                "value": str(url_len),
            }
        )

    host_entropy = features.get("host_entropy", 0.0)
    if host_entropy >= 3.8:
        signals.append(
            {
                "code": "high_host_entropy",
                "severity": "low",
                "label": f"High Host Entropy ({host_entropy:.2f})",
                "detail": "Hostname characters look relatively random or algorithmically generated.",
                "value": f"{host_entropy:.2f}",
            }
        )

    return signals
