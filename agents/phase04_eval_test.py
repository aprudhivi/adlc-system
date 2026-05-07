"""Phase 04 — Eval & Test Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class EvalInput(BaseModel):
    agent_code: dict[str, Any] = Field(
        ..., description="Code scaffolds and agentic workflow from Phase 03 artifacts."
    )
    prompt_library: list[dict[str, Any]] = Field(
        ..., description="Versioned prompt files from Phase 03 ci_code_repo."
    )
    uat_test_plan: str = Field(
        default="", description="User acceptance test plan (markdown or plain text)."
    )
    test_data: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Sample input records for evaluation runs.",
    )


class EvalOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase04.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.

    artifacts contains:
      - eval_datasets: golden pairs per agent, adversarial inputs
      - eval_reports: scorecard per metric, overall pass/fail, promptfoo config
      - red_team_report: attack categories, findings, severity, mitigations
      - hallucination_bias_analysis: hallucination rate, bias findings, fairness metrics
    """
    phase: str = "04"
    gate: str = "G4"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "05"


# ── Agent ────────────────────────────────────────────────────────────────────

class EvalTestAgent(PhaseAgent):
    phase_id = "phase04"

    def _prompt_file(self) -> str:
        return "prompts/phase04.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, EvalInput)
        parts = [
            "## Agent Code\n",
            json.dumps(input_data.agent_code, indent=2),
            "\n\n## Prompt Library\n",
            json.dumps(input_data.prompt_library, indent=2),
        ]
        if input_data.uat_test_plan:
            parts.extend(["\n\n## UAT Test Plan\n", input_data.uat_test_plan])
        if input_data.test_data:
            parts.extend([
                "\n\n## Test Data\n",
                json.dumps(input_data.test_data, indent=2),
            ])
        parts.append(
            "\n\nExecute Phase 04. Produce all four deliverables (eval datasets, "
            "eval reports & scorecards, red-team report, hallucination & bias analysis) "
            "and return a single JSON object with keys: phase, gate, status, artifacts, "
            "issues, recommendations, hitl_required, next_phase.\n\n"
            "IMPORTANT — Eval rules:\n"
            "- Eval datasets must NOT contain PII.\n"
            "- Red-team must cover all OWASP LLM Top 10 categories.\n"
            "- Overall quality score must meet threshold >= 0.85 to set status PASS.\n"
            "- Fix random seeds and pin model versions to ensure reproducibility.\n"
            "- If score < 0.85 produce a remediation plan alongside results."
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = EvalOutput.model_validate(data)
        return validated.model_dump()


def run_phase04(
    requirements: dict[str, Any],
    design: dict[str, Any],
    build: dict[str, Any],
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
    uat_test_plan: str = "",
    test_data: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = EvalTestAgent(project_root=project_root, feedback=feedback, run_id=run_id)

    # Extract sub-dicts from Phase 03 artifacts
    artifacts = build.get("artifacts", {})
    ci_repo = artifacts.get("ci_code_repo", {})
    input_data = EvalInput(
        agent_code=artifacts.get("agentic_workflow", build),
        prompt_library=ci_repo.get("versioned_prompts", []),
        uat_test_plan=uat_test_plan,
        test_data=test_data or [],
    )
    return agent.run(input_data)
