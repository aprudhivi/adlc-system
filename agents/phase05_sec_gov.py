"""Phase 05 — Security & Governance Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class SecGovInput(BaseModel):
    eval_report: dict[str, Any] = Field(
        ..., description="Eval reports & scorecards from Phase 04 artifacts."
    )
    architecture_documentation: dict[str, Any] = Field(
        ..., description="Solution architecture and guardrail spec from Phase 02 artifacts."
    )


class SecGovOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase05.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.

    artifacts contains:
      - bias_scan_report: dimensions tested, findings, severity, fairness verdict
      - pii_exposure_report: data types found, exposure risk, remediation status
      - compliance_checklist: framework mappings (EU AI Act, OWASP LLM Top 10,
                               NIST AI RMF, GDPR), status per control
      - governance_sign_off: risk owner, sign-off status, conditions, timestamp
    """
    phase: str = "05"
    gate: str = "G5"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "06"


# ── Agent ────────────────────────────────────────────────────────────────────

class SecGovAgent(PhaseAgent):
    phase_id = "phase05"

    def _prompt_file(self) -> str:
        return "prompts/phase05.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, SecGovInput)
        parts = [
            "## Eval Report\n",
            json.dumps(input_data.eval_report, indent=2),
            "\n\n## Architecture Documentation\n",
            json.dumps(input_data.architecture_documentation, indent=2),
        ]
        parts.append(
            "\n\nExecute Phase 05. Produce all four deliverables (bias scan report, "
            "PII exposure report, compliance checklist, governance sign-off) and "
            "return a single JSON object with keys: phase, gate, status, artifacts, "
            "issues, recommendations, hitl_required, next_phase.\n\n"
            "IMPORTANT — Governance rules:\n"
            "- Any CRITICAL finding must block status (set status=BLOCKED) unless an "
            "accepted-risk statement is present with a named risk owner.\n"
            "- Compliance checklist must cover: EU AI Act, OWASP LLM Top 10, "
            "NIST AI RMF, and GDPR.\n"
            "- PII report must classify every data type as PII | SENSITIVE | PUBLIC.\n"
            "- Bias scan must test at minimum: language, gender, domain dimensions.\n"
            "- Governance sign-off requires a named risk owner and explicit status."
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = SecGovOutput.model_validate(data)
        return validated.model_dump()


def run_phase05(
    requirements: dict[str, Any],
    design: dict[str, Any],
    build: dict[str, Any],
    eval_results: dict[str, Any],
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = SecGovAgent(project_root=project_root, feedback=feedback, run_id=run_id)

    # Extract sub-dicts from upstream phase artifacts
    eval_artifacts = eval_results.get("artifacts", {})
    design_artifacts = design.get("artifacts", {})
    input_data = SecGovInput(
        eval_report=eval_artifacts.get("eval_reports", eval_results),
        architecture_documentation={
            "solution_architecture": design_artifacts.get("solution_architecture", {}),
            "guardrail_spec": design_artifacts.get("guardrail_spec", {}),
        },
    )
    return agent.run(input_data)
