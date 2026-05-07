"""Phase 01 — Discovery & Ideate Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class DiscoveryInput(BaseModel):
    use_case_brief: str = Field(
        ..., description="Raw use-case description provided by the operator."
    )
    business_context: str = Field(
        default="", description="Business context and landscape."
    )
    additional_context: str = Field(
        default="", description="Optional supplementary context."
    )


class DiscoveryOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase01.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.
    """
    phase: str = "01"
    gate: str = "G1"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]  # brd, use_case_canvas, risk_tier, agent_charter
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "02"


# ── Agent ────────────────────────────────────────────────────────────────────

class DiscoveryAgent(PhaseAgent):
    phase_id = "phase01"

    def _prompt_file(self) -> str:
        return "prompts/phase01.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, DiscoveryInput)
        parts = ["## Use Cases & Requirements\n", input_data.use_case_brief]
        if input_data.business_context:
            parts.extend(["\n\n## Business Context\n", input_data.business_context])
        if input_data.additional_context:
            parts.extend(["\n\n## Additional Context\n", input_data.additional_context])
        parts.append(
            "\n\nExecute Phase 01. Produce all four deliverables (BRD, use-case canvas, "
            "risk-tier classification, agent charter) and return a single JSON object "
            "with keys: phase, gate, status, artifacts, issues, recommendations, "
            "hitl_required, next_phase."
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = DiscoveryOutput.model_validate(data)
        return validated.model_dump()


def run_phase01(
    use_case_brief: str,
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
    business_context: str = "",
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = DiscoveryAgent(project_root=project_root, feedback=feedback, run_id=run_id)
    input_data = DiscoveryInput(
        use_case_brief=use_case_brief,
        business_context=business_context,
    )
    return agent.run(input_data)
