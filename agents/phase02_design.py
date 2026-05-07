"""Phase 02 — Design Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class DesignInput(BaseModel):
    approved_brd: dict[str, Any] = Field(
        ..., description="Approved BRD from Phase 01 artifacts."
    )
    system_landscape: str = Field(
        default="", description="Description of existing systems and integrations."
    )
    integration_list: list[str] = Field(
        default_factory=list, description="External systems to integrate with."
    )


class DesignOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase02.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.

    artifacts contains:
      - solution_architecture: agent topology, tech stack, ADRs
      - guardrail_spec: input/output guardrails, blocked patterns, HITL triggers
      - data_flow_diagram: Mermaid or textual DFD
      - prompt_specifications: per-agent prompt strategy and templates
    """
    phase: str = "02"
    gate: str = "G2"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "03"


# ── Agent ────────────────────────────────────────────────────────────────────

class DesignAgent(PhaseAgent):
    phase_id = "phase02"

    def _prompt_file(self) -> str:
        return "prompts/phase02.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, DesignInput)
        parts = [
            "## Approved BRD\n",
            json.dumps(input_data.approved_brd, indent=2),
        ]
        if input_data.system_landscape:
            parts.extend(["\n\n## System Landscape\n", input_data.system_landscape])
        if input_data.integration_list:
            parts.extend([
                "\n\n## Integration List\n",
                "\n".join(f"- {s}" for s in input_data.integration_list),
            ])
        parts.append(
            "\n\nExecute Phase 02. Produce all four deliverables (solution architecture, "
            "guardrail spec, data flow diagram, prompt specifications) and return a "
            "single JSON object with keys: phase, gate, status, artifacts, issues, "
            "recommendations, hitl_required, next_phase."
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = DesignOutput.model_validate(data)
        return validated.model_dump()


def run_phase02(
    requirements: dict[str, Any],
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
    system_landscape: str = "",
    integration_list: list[str] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = DesignAgent(project_root=project_root, feedback=feedback, run_id=run_id)
    # Extract the BRD from the phase01 output artifacts; fall back to full dict
    approved_brd = requirements.get("artifacts", {}).get("brd", requirements)
    input_data = DesignInput(
        approved_brd=approved_brd,
        system_landscape=system_landscape,
        integration_list=integration_list or [],
    )
    return agent.run(input_data)
