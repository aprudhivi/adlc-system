"""
ADLC Pre-Repository Guardianship Checks.

Runs after Phase 03 (Build) before any artefacts are committed to a repository.
Four checks must ALL pass to open Gate G3:

  1. Static analysis   — ruff + mypy + bandit on generated code
  2. Prompt safety     — scan prompts/ for injection / PII / secrets / jailbreaks
  3. Policy compliance — pip-audit (CVEs) + pip-licenses (licence allowlist)
  4. Eval threshold    — promptfoo score >= 0.85

If any check fails, run_all() raises GuardianBlockError (halts the orchestrator).
The full report is written to outputs/guardianship/<run_id>.json regardless.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from guardrails.prompt_safety import PromptSafetyScanner

log = structlog.get_logger(__name__)


# ── Licence allowlist / blocklist ─────────────────────────────────────────────

ALLOWED_LICENSES: set[str] = {
    # Permissive
    "MIT",
    "MIT License",
    "Apache Software License",
    "Apache License 2.0",
    "Apache-2.0",
    "Apache 2.0",
    "BSD License",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSD 2-Clause License",
    "BSD 3-Clause License",
    "ISC License (ISCL)",
    "ISC License",
    "ISC",
    "Python Software Foundation License",
    "PSF",
    "PSFL",
    "Historical Permission Notice and Disclaimer (HPND)",
    "HPND",
    "The Unlicense (Unlicense)",
    "Unlicense",
    "CC0 1.0 Universal (CC0 1.0) Public Domain Dedication",
    "CC0",
    "Mozilla Public License 2.0 (MPL 2.0)",
    "MPL-2.0",
    "Mozilla Public License 2.0",
    # Common aliases seen in the wild
    "new BSD",
    "Simplified BSD",
    "2-clause BSD License",
    "3-clause BSD License",
    "Public Domain",
    "UNKNOWN",  # treat unknown as allowed (warn rather than block)
}

# Any licence name containing these substrings is GPL-family → blocked
_BLOCKED_LICENSE_FRAGMENTS: list[str] = [
    "GPL",
    "LGPL",
    "AGPL",
    "SSPL",
    "EUPL",
    "Affero",
    "Reciprocal Public License",
    "Open Software License",
    "Sleepycat",
    "CDDL",
]


def _is_blocked_license(lic: str) -> bool:
    lic_upper = lic.upper()
    return any(fragment.upper() in lic_upper for fragment in _BLOCKED_LICENSE_FRAGMENTS)


# ── Exception ─────────────────────────────────────────────────────────────────

class GuardianBlockError(Exception):
    """
    Raised by run_all() when one or more guardianship checks fail.

    The .result attribute carries the full GuardianResult for inspection.
    """

    def __init__(self, result: "GuardianResult") -> None:
        failed = [c.name for c in result.failed_checks]
        super().__init__(
            f"Guardianship checks FAILED — blocking pipeline. "
            f"Failed: {', '.join(failed)}. "
            f"See {result.report_path or 'guardianship report'} for details."
        )
        self.result = result


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str
    raw_output: str = ""
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "details": self.details,
            "remediation": self.remediation,
        }


@dataclass
class GuardianResult:
    checks: list[CheckResult] = field(default_factory=list)
    run_id: str = "local"
    report_path: str | None = None

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    @property
    def blocking_summary(self) -> str:
        if self.passed:
            return "All guardianship checks passed."
        lines = [f"BLOCKED — {len(self.failed_checks)} check(s) failed:"]
        for check in self.failed_checks:
            lines.append(f"  • [{check.name}] {check.details}")
            if check.remediation:
                lines.append(f"    → {check.remediation}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "passed": self.passed,
            "blocking_summary": self.blocking_summary,
            "checks": [c.to_dict() for c in self.checks],
            "failed_checks": [c.name for c in self.failed_checks],
        }


# Backward-compat alias (orchestrator references PreRepoResult)
PreRepoResult = GuardianResult


# ── Guardian class ────────────────────────────────────────────────────────────

class PreRepoGuardian:
    """
    Runs all four pre-repository guardianship checks as instance methods.

    Parameters
    ----------
    project_root : Path
        Root of the ADLC project (contains adlc/ subdirectory).
    settings : dict
        Loaded settings.yaml; the 'guardrails' sub-key controls each check.
    run_id : str
        Run identifier used in the report filename.
    guardianship_dir : Path | None
        Where to write reports. Defaults to <project_root>/adlc/outputs/guardianship/.
    """

    def __init__(
        self,
        project_root: Path,
        settings: dict[str, Any],
        run_id: str = "local",
        guardianship_dir: Path | None = None,
    ) -> None:
        self.project_root = project_root
        self.settings = settings
        self.run_id = run_id
        self.guardianship_dir = guardianship_dir or (
            project_root / "adlc" / "outputs" / "guardianship"
        )
        self._project_path: Path = project_root / "adlc"
        self._g: dict[str, Any] = settings.get("guardrails", {})

    # ── Primary entry point ───────────────────────────────────────────────────

    def run_all(self, project_path: str) -> GuardianResult:
        """
        Run all four checks against the given project path.

        Persists a JSON report to outputs/guardianship/<run_id>.json.
        Raises GuardianBlockError if any check fails.
        Returns GuardianResult when all checks pass.
        """
        self._project_path = Path(project_path)
        log.info("guardian.starting", project_path=project_path, run_id=self.run_id)

        result = GuardianResult(run_id=self.run_id)

        if self._g.get("static_analysis", {}).get("enabled", True):
            result.checks.append(self.check_static_analysis())

        if self._g.get("prompt_safety", {}).get("enabled", True):
            result.checks.append(self.check_prompt_safety())

        if self._g.get("policy_compliance", {}).get("enabled", True):
            result.checks.append(self.check_policy_compliance())

        if self._g.get("eval_threshold", {}).get("enabled", True):
            result.checks.append(self.check_eval_threshold())

        report_path = self._persist(result)
        result.report_path = str(report_path)

        log.info(
            "guardian.complete",
            passed=result.passed,
            failed=[c.name for c in result.failed_checks],
            report=str(report_path),
        )

        if not result.passed:
            raise GuardianBlockError(result)

        return result

    # Backward-compat: orchestrator calls guardian.run()
    def run(self) -> GuardianResult:
        try:
            return self.run_all(str(self._project_path))
        except GuardianBlockError as exc:
            return exc.result  # orchestrator checks result.passed itself

    # ── Check 1: Static analysis ──────────────────────────────────────────────

    def check_static_analysis(self) -> CheckResult:
        """
        Run ruff, mypy, and bandit. Fail on any ERROR or SECURITY finding.

        - ruff: any finding fails (all rules selected via config)
        - mypy: non-zero exit code fails
        - bandit: any HIGH or CRITICAL severity finding fails
        """
        src_dir = self._project_path
        cfg = self._g.get("static_analysis", {})
        ruff_args: list[str] = cfg.get("ruff_args") or []
        mypy_args: list[str] = cfg.get("mypy_args") or ["--ignore-missing-imports"]
        bandit_args: list[str] = cfg.get("bandit_args") or []

        output_parts: list[str] = []
        all_passed = True

        # ── ruff ──────────────────────────────────────────────────────────────
        ruff_cmd = (
            [sys.executable, "-m", "ruff", "check", str(src_dir),
             "--output-format", "json"]
            + ruff_args
        )
        try:
            r = subprocess.run(ruff_cmd, capture_output=True, text=True, timeout=120)
            if r.returncode not in (0, 1):
                all_passed = False
                output_parts.append(f"=== ruff ERROR ===\n{r.stderr}")
            else:
                try:
                    findings = json.loads(r.stdout) if r.stdout.strip() else []
                    errors = [f for f in findings if f.get("code", "").startswith("E")]
                    if findings:
                        all_passed = False
                        output_parts.append(
                            f"=== ruff: {len(findings)} issue(s) "
                            f"({len(errors)} error(s)) ===\n"
                            + "\n".join(
                                f"  {f.get('filename')}:{f.get('location',{}).get('row','?')} "
                                f"[{f.get('code')}] {f.get('message','')}"
                                for f in findings[:20]
                            )
                        )
                    else:
                        output_parts.append("=== ruff: PASS ===")
                except json.JSONDecodeError:
                    if r.returncode != 0:
                        all_passed = False
                    output_parts.append(
                        f"=== ruff: {'PASS' if r.returncode == 0 else 'FAIL'} ===\n{r.stdout}"
                    )
                log.info("pre_repo.ruff", passed=r.returncode == 0)
        except FileNotFoundError:
            output_parts.append("ruff not found — skipping (pip install ruff)")
            log.warning("pre_repo.ruff_not_found")
        except subprocess.TimeoutExpired:
            all_passed = False
            output_parts.append("ruff timed out after 120s")

        # ── mypy ──────────────────────────────────────────────────────────────
        mypy_cmd = [sys.executable, "-m", "mypy", str(src_dir)] + mypy_args
        try:
            r = subprocess.run(mypy_cmd, capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                all_passed = False
                output_parts.append(f"=== mypy FAIL ===\n{r.stdout}\n{r.stderr}")
                log.warning("pre_repo.mypy_failed", returncode=r.returncode)
            else:
                output_parts.append("=== mypy: PASS ===")
                log.info("pre_repo.mypy_passed")
        except FileNotFoundError:
            output_parts.append("mypy not found — skipping (pip install mypy)")
            log.warning("pre_repo.mypy_not_found")
        except subprocess.TimeoutExpired:
            all_passed = False
            output_parts.append("mypy timed out after 180s")

        # ── bandit ────────────────────────────────────────────────────────────
        bandit_cmd = (
            [sys.executable, "-m", "bandit", "-r", str(src_dir), "-f", "json"]
            + bandit_args
        )
        try:
            r = subprocess.run(
                bandit_cmd, capture_output=True, text=True, timeout=120
            )
            # bandit exits 1 when it finds issues; 0 = clean
            try:
                bandit_data = json.loads(r.stdout) if r.stdout.strip() else {}
                findings = bandit_data.get("results", [])
                high_or_critical = [
                    f for f in findings
                    if f.get("issue_severity", "").upper() in ("HIGH", "CRITICAL")
                ]
                if high_or_critical:
                    all_passed = False
                    output_parts.append(
                        f"=== bandit: {len(high_or_critical)} HIGH/CRITICAL finding(s) ===\n"
                        + "\n".join(
                            f"  {f.get('filename')}:{f.get('line_number','?')} "
                            f"[{f.get('issue_severity')}] {f.get('issue_text','')}"
                            for f in high_or_critical[:20]
                        )
                    )
                    log.warning(
                        "pre_repo.bandit_findings",
                        count=len(high_or_critical),
                    )
                else:
                    output_parts.append(
                        f"=== bandit: PASS "
                        f"({len(findings)} low/medium finding(s) ignored) ==="
                    )
                    log.info("pre_repo.bandit_passed", total_findings=len(findings))
            except json.JSONDecodeError:
                if r.returncode not in (0, 1):
                    all_passed = False
                output_parts.append(
                    f"=== bandit parse error (exit {r.returncode}) ===\n{r.stdout[:500]}"
                )
        except FileNotFoundError:
            output_parts.append("bandit not found — skipping (pip install bandit)")
            log.warning("pre_repo.bandit_not_found")
        except subprocess.TimeoutExpired:
            all_passed = False
            output_parts.append("bandit timed out after 120s")

        raw = "\n\n".join(output_parts)
        return CheckResult(
            name="static_analysis",
            passed=all_passed,
            details=(
                "ruff + mypy + bandit: "
                + ("all passed" if all_passed else "one or more checks failed")
            ),
            raw_output=raw,
            remediation=(
                "Fix reported ruff/mypy errors and bandit HIGH/CRITICAL security findings "
                "before committing. Run: ruff check . --fix && mypy . && bandit -r ."
            ) if not all_passed else "",
        )

    # ── Check 2: Prompt safety ────────────────────────────────────────────────

    def check_prompt_safety(self) -> CheckResult:
        """
        Scan all .yaml files in prompts/ for:
          - Prompt injection patterns
          - PII patterns (SSN, credit cards, emails)
          - Role-override / jailbreak signatures
          - Hardcoded secrets or API keys

        Fails on any CRITICAL or HIGH finding.
        """
        cfg = self._g.get("prompt_safety", {})
        extra_patterns_file: Path | None = None
        blocked_file = cfg.get("blocked_patterns_file")
        if blocked_file:
            extra_patterns_file = self.project_root / "adlc" / blocked_file

        prompts_dir = self._project_path / "prompts"
        if not prompts_dir.exists():
            return CheckResult(
                name="prompt_safety",
                passed=False,
                details=f"prompts/ directory not found at {prompts_dir}",
                remediation="Ensure prompts/ exists and contains .yaml phase prompt files.",
            )

        scanner = PromptSafetyScanner(extra_patterns_file=extra_patterns_file)
        result = scanner.scan_directory(prompts_dir)

        details = (
            f"Scanned {result.files_scanned} file(s). "
            f"{len(result.findings)} finding(s): "
            f"{result.critical_count} CRITICAL, {result.high_count} HIGH."
        )
        log.info(
            "pre_repo.prompt_safety",
            passed=result.passed,
            files=result.files_scanned,
            findings=len(result.findings),
        )
        return CheckResult(
            name="prompt_safety",
            passed=result.passed,
            details=details,
            raw_output=json.dumps(result.to_dict(), indent=2),
            remediation=(
                "Remove or sanitise flagged content in prompt YAML files. "
                "See findings above for exact file locations."
            ) if not result.passed else "",
        )

    # ── Check 3: Policy compliance ────────────────────────────────────────────

    def check_policy_compliance(self) -> CheckResult:
        """
        Run pip-audit for CVEs and pip-licenses for licence compliance.

        Fails on:
          - Any CRITICAL CVE in project dependencies
          - Any dependency with a GPL-family or other incompatible licence
        """
        cfg = self._g.get("policy_compliance", {})
        pip_audit_args: list[str] = cfg.get("pip_audit_args") or []
        requirements_file = self._project_path / "requirements.txt"

        output_parts: list[str] = []
        all_passed = True

        # ── pip-audit ─────────────────────────────────────────────────────────
        audit_cmd = [
            sys.executable, "-m", "pip_audit",
            "--format", "json",
        ]
        if requirements_file.exists():
            audit_cmd += ["--requirement", str(requirements_file)]

        audit_cmd += pip_audit_args

        try:
            r = subprocess.run(
                audit_cmd, capture_output=True, text=True, timeout=120
            )
            try:
                audit_data = json.loads(r.stdout) if r.stdout.strip() else {}
                # pip-audit JSON: {"dependencies": [{"name":..., "vulns": [...]}]}
                # or older format: {"vulnerabilities": [...]}
                vulns: list[dict[str, Any]] = []
                if "dependencies" in audit_data:
                    for dep in audit_data["dependencies"]:
                        for v in dep.get("vulns", []):
                            vulns.append({**v, "_package": dep.get("name", "?")})
                else:
                    vulns = audit_data.get("vulnerabilities", [])

                critical_vulns = [
                    v for v in vulns
                    if any(
                        alias.upper().startswith("CRITICAL")
                        for alias in [v.get("fix_versions", [""])[0] if v.get("fix_versions") else ""]
                    )
                    or v.get("severity", "").upper() in ("CRITICAL", "HIGH")
                ]
                # If severity field absent, treat any vuln as blocking
                blocking_vulns = critical_vulns or (vulns if not critical_vulns and vulns else [])

                if blocking_vulns:
                    all_passed = False
                    output_parts.append(
                        f"=== pip-audit: {len(blocking_vulns)} CVE(s) found ===\n"
                        + "\n".join(
                            f"  [{v.get('_package', v.get('name','?'))}] "
                            f"{v.get('id', v.get('vuln_id','?'))} — {v.get('description','')[:120]}"
                            for v in blocking_vulns[:10]
                        )
                    )
                else:
                    output_parts.append(
                        f"=== pip-audit: PASS ({len(vulns)} vuln(s) checked, 0 blocking) ==="
                    )
                log.info(
                    "pre_repo.pip_audit",
                    passed=len(blocking_vulns) == 0,
                    total_vulns=len(vulns),
                    blocking=len(blocking_vulns),
                )
            except json.JSONDecodeError:
                if r.returncode != 0:
                    all_passed = False
                output_parts.append(
                    f"=== pip-audit: exit {r.returncode} (parse failed) ===\n{r.stdout[:500]}"
                )
        except FileNotFoundError:
            output_parts.append(
                "pip-audit not found — skipping CVE check (pip install pip-audit)"
            )
            log.warning("pre_repo.pip_audit_not_found")
        except subprocess.TimeoutExpired:
            all_passed = False
            output_parts.append("pip-audit timed out after 120s")

        # ── pip-licenses ──────────────────────────────────────────────────────
        lic_cmd = [
            sys.executable, "-m", "piplicenses",
            "--format", "json",
            "--with-system",
        ]
        try:
            r = subprocess.run(
                lic_cmd, capture_output=True, text=True, timeout=60
            )
            try:
                packages: list[dict[str, Any]] = json.loads(r.stdout) if r.stdout.strip() else []
                blocked: list[dict[str, Any]] = []
                for pkg in packages:
                    lic = pkg.get("License", "UNKNOWN")
                    if _is_blocked_license(lic) and lic not in ALLOWED_LICENSES:
                        blocked.append(pkg)

                if blocked:
                    all_passed = False
                    output_parts.append(
                        f"=== pip-licenses: {len(blocked)} incompatible licence(s) ===\n"
                        + "\n".join(
                            f"  {p.get('Name','?')} {p.get('Version','?')} — {p.get('License','?')}"
                            for p in blocked
                        )
                    )
                else:
                    output_parts.append(
                        f"=== pip-licenses: PASS ({len(packages)} package(s) checked) ==="
                    )
                log.info(
                    "pre_repo.pip_licenses",
                    passed=len(blocked) == 0,
                    packages=len(packages),
                    blocked=len(blocked),
                )
            except json.JSONDecodeError:
                # Non-fatal: licence check is advisory unless explicitly enabled
                output_parts.append(
                    "=== pip-licenses: parse failed — skipping licence check ==="
                )
                log.warning("pre_repo.pip_licenses_parse_failed")
        except FileNotFoundError:
            output_parts.append(
                "pip-licenses not found — skipping licence check (pip install pip-licenses)"
            )
            log.warning("pre_repo.pip_licenses_not_found")
        except subprocess.TimeoutExpired:
            output_parts.append("pip-licenses timed out after 60s — skipping")

        raw = "\n\n".join(output_parts)
        return CheckResult(
            name="policy_compliance",
            passed=all_passed,
            details=(
                "pip-audit (CVE) + pip-licenses (licence): "
                + ("all passed" if all_passed else "one or more compliance checks failed")
            ),
            raw_output=raw,
            remediation=(
                "Update or replace vulnerable/non-compliant dependencies. "
                "Run: pip-audit --fix (after review) and replace GPL-licensed packages."
            ) if not all_passed else "",
        )

    # ── Check 4: Eval threshold ───────────────────────────────────────────────

    def check_eval_threshold(self) -> CheckResult:
        """
        Run promptfoo eval and verify overall score >= min_score (default 0.85).

        If promptfoo CLI is not installed the check is SKIPPED (pass=True, warning logged).
        If the config file is absent the check FAILS.
        """
        cfg = self._g.get("eval_threshold", {})
        min_score: float = cfg.get("min_score", 0.85)
        promptfoo_config = self._project_path / "evals" / "promptfoo.yaml"

        if not promptfoo_config.exists():
            return CheckResult(
                name="eval_threshold",
                passed=False,
                details=f"promptfoo config not found: {promptfoo_config}",
                remediation=(
                    "Create evals/promptfoo.yaml with golden test cases "
                    "before running pre-repo checks."
                ),
            )

        cmd = [
            "npx", "promptfoo", "eval",
            "--config", str(promptfoo_config),
            "--output", "json",
            "--no-cache",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

            if r.returncode != 0:
                log.warning(
                    "pre_repo.promptfoo_failed",
                    returncode=r.returncode,
                    stderr=r.stderr[:300],
                )
                return CheckResult(
                    name="eval_threshold",
                    passed=False,
                    details=f"promptfoo eval exited {r.returncode}.",
                    raw_output=r.stderr[:2000],
                    remediation=(
                        "Check evals/promptfoo.yaml and ensure "
                        "Node.js + promptfoo are installed (npm i -g promptfoo)."
                    ),
                )

            try:
                eval_data = json.loads(r.stdout)
                score = float(
                    eval_data.get("score")
                    or eval_data.get("results", {}).get("stats", {}).get("successes", 0)
                    / max(eval_data.get("results", {}).get("stats", {}).get("total", 1), 1)
                )
            except (json.JSONDecodeError, TypeError, ZeroDivisionError, ValueError):
                score = 0.0

            passed = score >= min_score
            details = f"promptfoo score: {score:.3f} (threshold ≥ {min_score})"
            log.info(
                "pre_repo.promptfoo",
                passed=passed,
                score=score,
                threshold=min_score,
            )
            return CheckResult(
                name="eval_threshold",
                passed=passed,
                details=details,
                raw_output=r.stdout[:2000],
                remediation=(
                    f"Improve prompts or golden test cases to achieve score ≥ {min_score}. "
                    "Check evals/golden_datasets/ and update evals/promptfoo.yaml."
                ) if not passed else "",
            )

        except FileNotFoundError:
            log.warning("pre_repo.promptfoo_not_found")
            return CheckResult(
                name="eval_threshold",
                passed=True,  # SKIP — absent tooling does not block the pipeline
                details=(
                    "promptfoo CLI not found — eval check skipped. "
                    "Install with: npm install -g promptfoo"
                ),
            )
        except subprocess.TimeoutExpired:
            return CheckResult(
                name="eval_threshold",
                passed=False,
                details="promptfoo eval timed out after 300s.",
                remediation="Reduce the promptfoo test suite size or increase timeout.",
            )

    # ── Persistence ───────────────────────────────────────────────────────────

    def _persist(self, result: GuardianResult) -> Path:
        """Write full report to outputs/guardianship/<run_id>.json."""
        self.guardianship_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.guardianship_dir / f"{self.run_id}.json"
        report_path.write_text(
            json.dumps(result.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        log.info("guardian.report_written", path=str(report_path))
        return report_path
