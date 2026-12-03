"""Secret key/value detection and agent log redaction."""

from __future__ import annotations

import re
from typing import Any


SECRET_KEY = re.compile(
    r"(^|_)(token|password|passwd|secret|authorization|api_key|access_key|credential)s?($|_)",
    re.IGNORECASE,
)
ENV_INDIRECTION_KEY = re.compile(r"_env$", re.IGNORECASE)
SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._-]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{12,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}"),
)


def redact_text(value: str) -> str:

    result = value
    for pattern in SECRET_PATTERNS:
        if pattern.groups:
            result = pattern.sub(r"\1<redacted>", result)
        else:
            result = pattern.sub("<redacted>", result)
    return result


def redact(value: Any, key: str | None = None) -> Any:

    if key and SECRET_KEY.search(key):
        return "<redacted>"
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def find_secret_config_keys(value: Any, prefix: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if SECRET_KEY.search(str(key)) and not ENV_INDIRECTION_KEY.search(str(key)):
                findings.append(path)
            findings.extend(find_secret_config_keys(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(find_secret_config_keys(child, f"{prefix}[{index}]"))
    return findings


def find_secret_config_values(value: Any, prefix: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            findings.extend(find_secret_config_values(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(find_secret_config_values(child, f"{prefix}[{index}]"))
    elif isinstance(value, str) and redact_text(value) != value:
        findings.append(prefix or "<root>")
    return findings
