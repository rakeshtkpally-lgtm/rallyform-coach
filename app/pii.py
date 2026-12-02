# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Active PII redaction and sensitive-data scrubbing engine.

Scrubs personally identifiable information (emails, phone numbers, SSNs,
Luhn-valid payment cards, IPv4 addresses) and secrets (API keys, bearer tokens,
inline passwords) across:
- Incoming user messages (before persistence to ADK session history or LLM calls)
- Outgoing model responses and tool payloads
- Structured JSON logs and OpenTelemetry span attributes
- Persisted SQLite practice notes and raw user entries
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from google.genai import types

SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "email",
        "email_address",
        "phone",
        "phone_number",
        "mobile",
        "ssn",
        "social_security",
        "password",
        "passwd",
        "secret",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "token",
        "authorization",
        "credit_card",
        "card_number",
        "street_address",
        "home_address",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{12,}=*\b", re.IGNORECASE),
    re.compile(
        r"\b(?:password|passwd|api[_-]?key|secret|access[_-]?token)\s*[:=]\s*['\"]?[^\s,'\"]{4,}['\"]?",
        re.IGNORECASE,
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


@dataclass
class RedactionReport:
    """Metadata describing what PII/secret categories were actively scrubbed."""

    redacted_count: int = 0
    categories: set[str] = field(default_factory=set)

    @property
    def has_redactions(self) -> bool:
        return self.redacted_count > 0

    def merge(self, other: RedactionReport) -> None:
        self.redacted_count += other.redacted_count
        self.categories.update(other.categories)

    def sorted_categories(self) -> list[str]:
        return sorted(self.categories)


def _passes_luhn(digits: str) -> bool:
    """Validate candidate payment card digits with Luhn checksum to avoid false positives."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_valid_ipv4(text: str) -> bool:
    parts = text.split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


def scrub_text(text: str) -> tuple[str, RedactionReport]:
    """Actively scrub PII and secrets from a string without disturbing badminton scores."""
    report = RedactionReport()
    if not text:
        return text, report

    scrubbed = text

    # 1. Secrets / API keys / tokens / inline passwords
    for pattern in _SECRET_PATTERNS:
        scrubbed, count = pattern.subn("[REDACTED_SECRET]", scrubbed)
        if count:
            report.redacted_count += count
            report.categories.add("secret")

    # 2. Email addresses
    scrubbed, count = _EMAIL_RE.subn("[REDACTED_EMAIL]", scrubbed)
    if count:
        report.redacted_count += count
        report.categories.add("email")

    # 3. Social Security Numbers
    scrubbed, count = _SSN_RE.subn("[REDACTED_SSN]", scrubbed)
    if count:
        report.redacted_count += count
        report.categories.add("ssn")

    # 4. Payment card numbers (Luhn-verified)
    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _passes_luhn(digits):
            report.redacted_count += 1
            report.categories.add("credit_card")
            return "[REDACTED_CARD]"
        return raw

    scrubbed = _CARD_CANDIDATE_RE.sub(_replace_card, scrubbed)

    # 5. Phone numbers
    scrubbed, count = _PHONE_RE.subn("[REDACTED_PHONE]", scrubbed)
    if count:
        report.redacted_count += count
        report.categories.add("phone")

    # 6. IPv4 addresses
    def _replace_ip(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _is_valid_ipv4(raw):
            report.redacted_count += 1
            report.categories.add("ip_address")
            return "[REDACTED_IP]"
        return raw

    scrubbed = _IPV4_RE.sub(_replace_ip, scrubbed)

    return scrubbed, report


def scrub_payload(value: Any) -> tuple[Any, RedactionReport]:
    """Recursively scrub strings, lists, tuples, and dicts (including sensitive keys)."""
    report = RedactionReport()

    if isinstance(value, str):
        return scrub_text(value)

    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for key, item in value.items():
            key_norm = str(key).strip().lower()
            if key_norm in SENSITIVE_FIELD_NAMES and item not in (None, ""):
                cleaned_dict[key] = "[REDACTED_FIELD]"
                report.redacted_count += 1
                report.categories.add(f"field:{key_norm}")
            else:
                cleaned_item, sub_report = scrub_payload(item)
                cleaned_dict[key] = cleaned_item
                report.merge(sub_report)
        return cleaned_dict, report

    if isinstance(value, list):
        cleaned_list = []
        for item in value:
            cleaned_item, sub_report = scrub_payload(item)
            cleaned_list.append(cleaned_item)
            report.merge(sub_report)
        return cleaned_list, report

    if isinstance(value, tuple):
        cleaned_items = []
        for item in value:
            cleaned_item, sub_report = scrub_payload(item)
            cleaned_items.append(cleaned_item)
            report.merge(sub_report)
        return tuple(cleaned_items), report

    return value, report


def scrub_content(
    content: types.Content | None,
) -> tuple[types.Content | None, RedactionReport]:
    """Scrub text parts inside a ``google.genai.types.Content`` message."""
    report = RedactionReport()
    if content is None or not content.parts:
        return content, report

    new_parts: list[types.Part] = []
    for part in content.parts:
        text = getattr(part, "text", None)
        if text:
            cleaned_text, sub_report = scrub_text(text)
            report.merge(sub_report)
            if sub_report.has_redactions:
                new_parts.append(types.Part.from_text(text=cleaned_text))
                continue
        new_parts.append(part)

    if not report.has_redactions:
        return content, report

    return types.Content(role=content.role, parts=new_parts), report
