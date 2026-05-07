"""Phase 06 — Deploy Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class DeployInput(BaseModel):
    production_ready_agent: dict[str, Any] = Field(
        ..., description="Agentic workflow and tool integrations from Phase 03 artifacts."
    )
    runbook_and_rollout_plan: dict[str, Any] = Field(
        ..., description="Governance sign-off and compliance checklist from Phase 05, "
                         "combined with the CI/CD repo from Phase 03."
    )


class DeployOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase06.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.

    artifacts contains:
      - runbook_incident_playbook: step-by-step deployment runbook, rollback
                                   procedure, on-call escalation path
      - incident_response_plan: severity levels, response SLAs, escalation
                                matrix, post-mortem template
      - training_materials: user guide, operator runbook, FAQ, release notes
      - live_dashboards: dashboard definitions, alert rules, SLO targets,
                         on-call rotation
    """
    phase: str = "06"
    gate: str = "G6"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "07"


# ── Agent ────────────────────────────────────────────────────────────────────

class DeployAgent(PhaseAgent):
    phase_id = "phase06"

    def _prompt_file(self) -> str:
        return "prompts/phase06.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, DeployInput)
        parts = [
            "## Production-Ready Agent\n",
            json.dumps(input_data.production_ready_agent, indent=2),
            "\n\n## Runbook & Rollout Plan\n",
            json.dumps(input_data.runbook_and_rollout_plan, indent=2),
        ]
        parts.append(
            "\n\nExecute Phase 06. Produce all four deliverables (runbook & incident "
            "playbook, incident response plan, training materials, live dashboards) "
            "and return a single JSON object with keys: phase, gate, status, artifacts, "
            "issues, recommendations, hitl_required, next_phase.\n\n"
            "IMPORTANT — Deployment rules:\n"
            "- Rollback must be achievable in < 10 minutes; document the steps explicitly.\n"
            "- No deployment step may have a downtime window > 5 minutes without explicit "
            "stakeholder sign-off noted in the runbook.\n"
            "- All secrets must be injected at runtime via a secrets manager; never baked "
            "into container images or environment variables in the image.\n"
            "- Canary deployment is required before full rollout; document traffic split "
            "percentages and success criteria.\n"
            "- Every SLO must have an explicit error budget and alerting policy.\n"
            "- Monitoring must be live before go-live approval."
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = DeployOutput.model_validate(data)
        return validated.model_dump()


def run_phase06(
    requirements: dict[str, Any],
    design: dict[str, Any],
    build: dict[str, Any],
    security: dict[str, Any],
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = DeployAgent(project_root=project_root, feedback=feedback, run_id=run_id)

    # Extract sub-dicts from upstream phase artifacts
    build_artifacts = build.get("artifacts", {})
    sec_artifacts = security.get("artifacts", {})
    input_data = DeployInput(
        production_ready_agent={
            "agentic_workflow": build_artifacts.get("agentic_workflow", {}),
            "tool_integrations": build_artifacts.get("tool_integrations", {}),
        },
        runbook_and_rollout_plan={
            "governance_sign_off": sec_artifacts.get("governance_sign_off", {}),
            "compliance_checklist": sec_artifacts.get("compliance_checklist", {}),
            "ci_code_repo": build_artifacts.get("ci_code_repo", {}),
        },
    )
    return agent.run(input_data)
