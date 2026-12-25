"""Extract and normalise phone numbers, UPI IDs, URLs and brands from a message.

Normalised values are what the knowledge graph (Stage 2) matches on, so two
different spellings of the same entity must normalise to the same string.

Extraction order matters. Each pass blanks out what it found so that later
passes cannot find the same characters again:
    e-mail addresses -> URLs -> UPI IDs -> phone numbers
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #

# name@provider. E-mail addresses always have a dot in the part after '@'
# (gmail.com); UPI handles do not (okaxis, ybl, examplebank).
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_UPI_RE = re.compile(r"(?<![\w.@-])([a-z0-9][a-z0-9._-]{1,49})@([a-z][a-z0-9]{2,31})\b(?!\.[a-z0-9])", re.I)

_SCHEME_URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+", re.I)
_TLDS = (
    "com|in|net|org|co|info|xyz|top|link|online|site|club|app|io|me|cc|ly|gl|"
    "biz|live|shop|store|click|vip|work|support|help|cfd|icu|buzz|page"
)
_BARE_URL_RE = re.compile(
    rf"\b(?:[a-z0-9][a-z0-9-]*\.)+(?:{_TLDS})\b(?:/[^\s<>\"']*)?", re.I
)

# Indian mobile numbers: optional +91 / 91 / 0 prefix, then 10 digits starting
# 6-9, optionally split by one space or dash anywhere ("90000 00000").
_PHONE_RE = re.compile(
    r"(?<![\d])(?:(?:\+?91|0)[\s-]?)?([6-9](?:[\s-]?\d){9})(?![\d])"
)

_TRAILING_PUNCT = ".,;:!?)]}>\"'"

# --------------------------------------------------------------------------- #
# Brands: canonical name -> aliases (matched case-insensitively on word edges)
# --------------------------------------------------------------------------- #

BRANDS: dict[str, list[str]] = {
    "HDFC Bank": ["hdfc bank", "hdfc"],
    "SBI": ["state bank of india", "sbi"],
    "ICICI Bank": ["icici bank", "icici"],
    "Axis Bank": ["axis bank"],
    "Kotak": ["kotak mahindra", "kotak"],
    "Punjab National Bank": ["punjab national bank", "pnb"],
    "Bank of Baroda": ["bank of baroda"],
    "Paytm": ["paytm"],
    "PhonePe": ["phonepe", "phone pe"],
    "Google Pay": ["google pay", "gpay"],
    "BHIM": ["bhim"],
    "Amazon": ["amazon"],
    "Flipkart": ["flipkart"],
    "NPCI": ["npci"],
    "RBI": ["reserve bank of india", "rbi"],
    "Airtel": ["airtel"],
    "Jio": ["jio"],
    "Income Tax Department": ["income tax department", "income tax"],
    "Example Bank": ["example bank", "examplebank"],
}

_BRAND_PATTERNS = [
    (canon, re.compile(r"\b(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")\b", re.I))
    for canon, aliases in BRANDS.items()
]


# --------------------------------------------------------------------------- #
# Normalisers
# --------------------------------------------------------------------------- #

def normalise_phone(raw: str) -> str | None:
    """'+91 90000 00000' -> '9000000000'. Returns None if not a valid mobile."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10 and digits[0] in "6789":
        return digits
    return None


def normalise_upi(raw: str) -> str:
    """'Name@Bank' -> 'name@bank'."""
    return raw.strip().strip(_TRAILING_PUNCT).lower()


def normalise_url(raw: str) -> str:
    """'http://www.Example.com/a?x=1' -> 'example.com/a' (domain and path only)."""
    raw = raw.strip().rstrip(_TRAILING_PUNCT)
    parts = urlsplit(raw if "://" in raw else "//" + raw)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    return f"{host}{path}".lower() if host else ""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

@dataclass
class Entities:
    phones: list[str] = field(default_factory=list)
    upi_ids: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    brands: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "upi_ids": self.upi_ids,
            "phones": self.phones,
            "urls": self.urls,
            "brands": self.brands,
        }

    def is_empty(self) -> bool:
        return not (self.phones or self.upi_ids or self.urls or self.brands)


def _blank(text: str, span: tuple[int, int]) -> str:
    return text[: span[0]] + " " * (span[1] - span[0]) + text[span[1]:]


def _dedupe(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for item in items:
        if item and item not in seen:
            seen[item] = None
    return list(seen)


def extract_entities(text: str) -> Entities:
    """Return normalised, de-duplicated entities in order of first appearance."""
    work = text

    # 1. e-mail addresses are not entities here; blank them so they are not
    #    mistaken for URLs or UPI IDs.
    for m in list(_EMAIL_RE.finditer(work)):
        work = _blank(work, m.span())

    # 2. URLs (explicit scheme / www first, then bare domains).
    urls: list[str] = []
    for pattern in (_SCHEME_URL_RE, _BARE_URL_RE):
        for m in list(pattern.finditer(work)):
            urls.append(normalise_url(m.group(0)))
            work = _blank(work, m.span())

    # 3. UPI IDs.
    upis: list[str] = []
    for m in list(_UPI_RE.finditer(work)):
        upis.append(normalise_upi(m.group(0)))
        work = _blank(work, m.span())

    # 4. Phone numbers.
    phones: list[str] = []
    for m in list(_PHONE_RE.finditer(work)):
        number = normalise_phone(m.group(0))
        if number:
            phones.append(number)

    # 5. Brands, matched on the original text.
    brands = [canon for canon, pat in _BRAND_PATTERNS if pat.search(text)]

    return Entities(
        phones=_dedupe(phones),
        upi_ids=_dedupe(upis),
        urls=_dedupe(urls),
        brands=brands,
    )


def mask_entities(text: str) -> str:
    """Replace entities with placeholder tokens (used for near-duplicate
    detection and, later, for masked audit logs)."""
    out = text
    for pattern, token in (
        (_EMAIL_RE, "<EMAIL>"),
        (_SCHEME_URL_RE, "<URL>"),
        (_BARE_URL_RE, "<URL>"),
        (_UPI_RE, "<UPI>"),
        (_PHONE_RE, "<PHONE>"),
    ):
        out = pattern.sub(token, out)
    return out


def clean_text(text: str) -> str:
    """Light cleaning for model input: collapse whitespace, keep case and
    punctuation (they carry signal for scam messages)."""
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- #
# Masking for logs and evidence text
# --------------------------------------------------------------------------- #

def mask_value(kind: str, value: str) -> str:
    """Mask an entity for display / audit logs: keep just enough to recognise it.

    phone '9876543210' -> '98******10'; upi 'name@bank' -> 'n***@bank';
    url 'example.com/pay' -> 'example.com/***'."""
    if kind == "phone" and len(value) >= 6:
        return value[:2] + "*" * (len(value) - 4) + value[-2:]
    if kind == "upi" and "@" in value:
        name, _, provider = value.partition("@")
        return f"{name[:1]}***@{provider}"
    if kind == "url":
        host, _, path = value.partition("/")
        return f"{host}/***" if path else host
    return value
