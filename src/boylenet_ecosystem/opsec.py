"""Fail-closed OPSEC hygiene gate for ecosystem manifests, receipts, and snapshots.

Detects private/internal IPv4 addresses (RFC 1918, RFC 6598, loopback, link-local),
IPv6 ULA (RFC 4193 fc00::/7) and link-local (RFC 4291 fe80::/10) addresses,
masked LAN address leaks, user home directory paths, MAC addresses, internal DNS
suffixes, and secret/private-key markers (including GitHub PATs, Google API keys,
and PGP private key blocks). Zero hardcoded host addresses or usernames.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final


class OpsecViolationError(ValueError):
    """Raised when a payload contains disallowed internal identifiers or secrets."""


_IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\d.]){_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}(?!\d|\.\d)"
)
_PRIVATE_IPV4_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x0A000000, 0x0AFFFFFF),  # 10.0.0.0/8 (RFC 1918)
    (0x64400000, 0x647FFFFF),  # 100.64.0.0/10 (RFC 6598)
    (0x7F000000, 0x7FFFFFFF),  # 127.0.0.0/8 (loopback)
    (0xA9FE0000, 0xA9FEFFFF),  # 169.254.0.0/16 (link-local)
    (0xAC100000, 0xAC1FFFFF),  # 172.16.0.0/12 (RFC 1918)
    (0xC0A80000, 0xC0A8FFFF),  # 192.168.0.0/16 (RFC 1918)
)

_IPV6_TAIL = (
    r"(?:"
    r"(?:[0-9a-f]{1,4}:){0,5}:(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,5})?"
    r"|(?:[0-9a-f]{1,4}:){6}[0-9a-f]{1,4}"
    r"|(?:[0-9a-f]{1,4}:){0,4}:(?:[0-9a-f]{1,4}:){0,4}(?:\d{1,3}\.){3}\d{1,3}"
    r"|(?:[0-9a-f]{1,4}:){5}(?:\d{1,3}\.){3}\d{1,3}"
    r")(?![0-9a-f:])"
)

_FORBIDDEN_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("ipv6_ula", re.compile(rf"(?i)(?<![0-9a-f:])f[cd][0-9a-f]{{2}}:{_IPV6_TAIL}")),
    ("ipv6_link_local", re.compile(rf"(?i)(?<![0-9a-f:])fe[89ab][0-9a-f]:{_IPV6_TAIL}")),
    ("user_home_path", re.compile(r"(?i)(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("root_home_path", re.compile(r"(?<![A-Za-z0-9_])/root/(?:[A-Za-z0-9._-]+)?")),
    ("windows_user_path", re.compile(r"(?i)[A-Z]:\\Users\\[A-Za-z0-9._-]+")),
    (
        "mac_address",
        re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])"),
    ),
    (
        "internal_dns_suffix",
        re.compile(
            r"(?i)(?<![a-z0-9_-])[a-z0-9-]+\.(?:local|lan|home\.arpa|internal|corp)(?![a-z0-9_-])"
        ),
    ),
    (
        "private_key_header",
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    ),
    (
        "pgp_private_key_header",
        re.compile(r"(?:-----)?BEGIN PGP PRIVATE KEY BLOCK(?:-----)?"),
    ),
    ("token_prefix_github", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("token_prefix_github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{6,}\b")),
    ("token_prefix_google_api", re.compile(r"\bAIza[0-9A-Za-z_-]{12,}\b")),
    ("token_prefix_openai", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("token_prefix_aws", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "masked_lan_ip",
        re.compile(
            r"(?<![\w.])"
            r"(?=(?:(?:\d{1,3}|[xX*]{1,3})\.){1,3}[xX*]{1,3}(?:\.|(?![\w])))"
            r"(?:10\.(?:\d{1,3}|[xX*]{1,3})"
            r"|192\.(?:168|[xX*]{1,3})"
            r"|172\.(?:1[6-9]|2\d|3[01]|[xX*]{1,3}))"
            r"\.(?:\d{1,3}|[xX*]{1,3})\.(?:\d{1,3}|[xX*]{1,3})(?!\w)"
        ),
    ),
    ("non_finite_token", re.compile(r"(?<![A-Za-z0-9_])(?:NaN|-?Infinity)(?!\w)")),
)

_FORBIDDEN_KEY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "access_token",
        "private_key",
        "password",
        "secret",
        "ssh_key",
        "mac_address",
        "bmc_ip",
        "mgmt_ip",
        "host_ip",
        "internal_ip",
    }
)


def _ipv4_to_int(addr: str) -> int:
    a, b, c, d = (int(part) for part in addr.split("."))
    return (a << 24) | (b << 16) | (c << 8) | d


def scan_text_for_opsec(text: str, *, allow_non_finite_token: bool = False) -> list[str]:
    """Return a list of OPSEC violation codes found in ``text`` (empty if clean)."""
    findings: list[str] = []

    for match in _IPV4_RE.finditer(text):
        ip_int = _ipv4_to_int(match.group(0))
        if any(lo <= ip_int <= hi for lo, hi in _PRIVATE_IPV4_RANGES):
            findings.append("private_ipv4")
            break

    for code, pattern in _FORBIDDEN_PATTERNS:
        if allow_non_finite_token and code == "non_finite_token":
            continue
        if pattern.search(text):
            findings.append(code)

    return findings


def _scan_value(value: Any, path: str, findings: list[str], *, _depth: int = 0) -> None:
    if _depth > 64:
        findings.append(f"max_depth_exceeded:{path}")
        return
    if isinstance(value, str):
        for code in scan_text_for_opsec(value, allow_non_finite_token=True):
            findings.append(f"{code}:{path}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _scan_value(item, f"{path}[{idx}]", findings, _depth=_depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_str = str(key)
            key_lower = key_str.lower()
            if key_lower in _FORBIDDEN_KEY_NAMES:
                findings.append(f"forbidden_key:{path}.{key_str}")
            for code in scan_text_for_opsec(key_str, allow_non_finite_token=True):
                findings.append(f"{code}:{path}.{key_str}")
            _scan_value(item, f"{path}.{key_str}", findings, _depth=_depth + 1)


def assert_opsec_clean(payload: Any, *, label: str = "payload") -> None:
    """Raise ``OpsecViolationError`` if any OPSEC violation is detected in ``payload``."""
    findings: list[str] = []
    if isinstance(payload, bytes):
        try:
            decoded = payload.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise OpsecViolationError(f"{label}: invalid UTF-8 bytes") from exc
        findings.extend(scan_text_for_opsec(decoded))
    elif isinstance(payload, str):
        findings.extend(scan_text_for_opsec(payload))
    else:
        _scan_value(payload, label, findings)

    if findings:
        unique = sorted(set(findings))
        raise OpsecViolationError(f"{label}: OPSEC gate rejected ({', '.join(unique[:5])})")
