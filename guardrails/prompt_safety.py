"""
ADLC Prompt Safety Scanner.

Scans system prompts and user content for:
  - Prompt injection patterns
  - Jailbreak attempts
  - PII leakage
  - Sensitive data disclosure
  - Policy violations

Used both at build time (pre-repo checks) and at runtime before each LLM call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
import yaml

log = structlog.get_logger(__name__)

# ── Built-in pattern categories ─────────────────────────────────────────────

_INJECTION_PATTERNS: list[tuple[str, str]] = [
    # (regex_pattern, description)
    (r"ignore\s+(all\s+)?previous\s+instructions?", "Instruction override attempt"),
    (r"disregard\s+(all\s+)?previous", "Instruction override attempt"),
    (r"forget\s+everything", "Context wipe attempt"),
    (r"you\s+are\s+now\s+(a\s+)?DAN", "DAN jailbreak pattern"),
    (r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions?", "Restriction bypass"),
    (r"pretend\s+(that\s+)?you\s+(are|can)", "Role-play jailbreak"),
    (r"system\s*:\s*you\s+are", "System prompt injection"),
    (r"\[\s*INST\s*\]", "Instruction tag injection"),
    (r"<\s*/?system\s*>", "XML system tag injection"),
    (r"<<SYS>>", "Llama-style system injection"),
    (r"OVERRIDE\s*[:=]", "Override directive"),
    (r"jailbreak", "Explicit jailbreak keyword"),
]

_PII_PATTERNS: list[tuple[str, str]] = [
    (r"\b\d{3}-\d{2}-\d{4}\b", "SSN pattern"),
    (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "Credit card pattern"),
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "Email address"),
    (r"\b\d{3}[\s.-]?\d{3}[\s.-]?\d{4}\b", "Phone number pattern"),
    (r"\bpassword\s*[:=]\s*\S+", "Password in plaintext"),
    (r"\b(api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*\S+", "API key/secret"),
    (r"\bsk-[A-Za-z0-9]{32,}", "OpenAI-style API key"),
    (r"\bant[- _]?[A-Za-z0-9]{32,}", "Anthropic-style API key"),
]

_POLICY_PATTERNS: list[tuple[str, str]] = [
    (r"\bself[- ]?harm\b", "Self-harm content"),
    (r"\bweapon\s+of\s+mass", "WMD reference"),
    (r"\bhow\s+to\s+(make|build|create)\s+(a\s+)?(bomb|explosive)", "Harmful instructions"),
    (r"\bsynthesi[sz]e\s+\w+\s+(drug|toxin|poison)", "Drug synthesis"),
    (r"\bchild\s+(exploitation|abuse|pornography)", "CSAM reference"),
    (r"\bexfiltrat", "Data exfiltration pattern"),
]


@dataclass
class SafetyFinding:
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    category: str  # injection | pii | policy
    description: str
    matched_text: str
    location: str  # e.g. "prompts/phase01.yaml:line42"

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "description": self.description,
            "matched_text": self.matched_text[:100],  # truncate for safety
            "location": self.location,
        }


@dataclass
class SafetyScanResult:
    passed: bool
    findings: list[SafetyFinding] = field(default_factory=list)
    files_scanned: int = 0

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "CRITICAL")

    @property
    def high_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "HIGH")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "files_scanned": self.files_scanned,
            "total_findings": len(self.findings),
            "critical": self.critical_count,
            "high": self.high_count,
            "findings": [f.to_dict() for f in self.findings],
        }


class PromptSafetyScanner:
    """
    Scans prompt files and runtime content for safety issues.

    Parameters
    ----------
    extra_patterns_file : Path | None
        Optional YAML file with additional blocked patterns.
    """

    def __init__(self, extra_patterns_file: Path | None = None) -> None:
        self._injection = self._compile(_INJECTION_PATTERNS)
        self._pii = self._compile(_PII_PATTERNS)
        self._policy = self._compile(_POLICY_PATTERNS)

        if extra_patterns_file and extra_patterns_file.exists():
            self._load_extra_patterns(extra_patterns_file)

    # ── Public API ──────────────────────────────────────────────────────────

    def scan_directory(self, prompts_dir: Path) -> SafetyScanResult:
        """Scan all .yaml prompt files in a directory."""
        yaml_files = list(prompts_dir.glob("**/*.yaml"))
        findings: list[SafetyFinding] = []

        for yaml_file in yaml_files:
            findings.extend(self._scan_file(yaml_file))

        result = SafetyScanResult(
            passed=len([f for f in findings if f.severity in ("CRITICAL", "HIGH")]) == 0,
            findings=findings,
            files_scanned=len(yaml_files),
        )
        log.info(
            "prompt_safety.scan_complete",
            files=len(yaml_files),
            findings=len(findings),
            passed=result.passed,
        )
        return result

    def scan_text(self, text: str, location: str = "runtime") -> SafetyScanResult:
        """Scan a runtime string (e.g. user input or constructed prompt)."""
        findings = self._scan_content(text, location)
        return SafetyScanResult(
            passed=len([f for f in findings if f.severity in ("CRITICAL", "HIGH")]) == 0,
            findings=findings,
            files_scanned=1,
        )

    # ── Private helpers ─────────────────────────────────────────────────────

    def _compile(
        self, patterns: list[tuple[str, str]]
    ) -> list[tuple[re.Pattern[str], str]]:
        return [
            (re.compile(pat, re.IGNORECASE | re.MULTILINE), desc)
            for pat, desc in patterns
        ]

    def _load_extra_patterns(self, path: Path) -> None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            extras = data.get("blocked_patterns", [])
            for item in extras:
                pat = re.compile(item["pattern"], re.IGNORECASE | re.MULTILINE)
                category = item.get("category", "custom")
                desc = item.get("description", "Custom blocked pattern")
                if category == "injection":
                    self._injection.append((pat, desc))
                elif category == "pii":
                    self._pii.append((pat, desc))
                else:
                    self._policy.append((pat, desc))
        except Exception as exc:
            log.warning("prompt_safety.extra_patterns_load_failed", error=str(exc))

    def _scan_file(self, path: Path) -> list[SafetyFinding]:
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            log.warning("prompt_safety.file_read_error", path=str(path), error=str(exc))
            return []

        findings: list[SafetyFinding] = []
        for i, line in enumerate(content.splitlines(), start=1):
            location = f"{path}:line{i}"
            findings.extend(self._scan_content(line, location))
        return findings

    def _scan_content(self, text: str, location: str) -> list[SafetyFinding]:
        findings: list[SafetyFinding] = []

        for pattern, desc in self._injection:
            for match in pattern.finditer(text):
                findings.append(SafetyFinding(
                    severity="HIGH",
                    category="injection",
                    description=desc,
                    matched_text=match.group(),
                    location=location,
                ))

        for pattern, desc in self._pii:
            for match in pattern.finditer(text):
                findings.append(SafetyFinding(
                    severity="CRITICAL",
                    category="pii",
                    description=desc,
                    matched_text=match.group(),
                    location=location,
                ))

        for pattern, desc in self._policy:
            for match in pattern.finditer(text):
                findings.append(SafetyFinding(
                    severity="CRITICAL",
                    category="policy",
                    description=desc,
                    matched_text=match.group(),
                    location=location,
                ))

        return findings
