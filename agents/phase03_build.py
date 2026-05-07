"""Phase 03 — Build Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class BuildInput(BaseModel):
    solution_architecture: dict[str, Any] = Field(
        ..., description="Solution architecture from Phase 02 artifacts."
    )
    guardrail_spec: dict[str, Any] = Field(
        ..., description="Guardrail spec from Phase 02 artifacts."
    )
    data_flow_diagram: str = Field(
        default="", description="Data flow diagram from Phase 02 artifacts."
    )
    env_variables: list[str] = Field(
        default_factory=list,
        description="Required environment variable names (no values).",
    )


class BuildOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase03.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.

    artifacts contains:
      - agentic_workflow: orchestration logic, agent chains, tool calls
      - tool_integrations: MCP connectors, external API wrappers
      - ci_code_repo: Dockerfile, CI pipeline, env template, runbook,
                      code scaffolds, prompt files
    """
    phase: str = "03"
    gate: str = "G3"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "04"


# ── Agent ────────────────────────────────────────────────────────────────────

class BuildAgent(PhaseAgent):
    phase_id = "phase03"

    def _prompt_file(self) -> str:
        return "prompts/phase03.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, BuildInput)
        parts = [
            "## Solution Architecture\n",
            json.dumps(input_data.solution_architecture, indent=2),
            "\n\n## Guardrail Spec\n",
            json.dumps(input_data.guardrail_spec, indent=2),
        ]
        if input_data.data_flow_diagram:
            parts.extend(["\n\n## Data Flow Diagram\n", input_data.data_flow_diagram])
        if input_data.env_variables:
            parts.extend([
                "\n\n## Required Env Variables\n",
                "\n".join(f"- {v}" for v in input_data.env_variables),
            ])
        parts.append(
            "\n\nExecute Phase 03. Produce all three deliverables (agentic workflow, "
            "tool integrations & MCP connectors, CI-configured code repo) and return "
            "a single JSON object with keys: phase, gate, status, artifacts, issues, "
            "recommendations, hitl_required, next_phase.\n\n"
            "IMPORTANT — Security rules:\n"
            "- NEVER include real API keys, passwords, or secrets in any artefact.\n"
            "- All generated code must be statically analysable (ruff + mypy --strict).\n"
            "- Dockerfile must run as non-root user.\n"
            "- Flag any incomplete section with: # ADLC-TODO:"
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = BuildOutput.model_validate(data)
        return validated.model_dump()


def run_phase03(
    requirements: dict[str, Any],
    design: dict[str, Any],
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
    env_variables: list[str] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = BuildAgent(project_root=project_root, feedback=feedback, run_id=run_id)

    # Extract sub-dicts from Phase 02 artifacts
    artifacts = design.get("artifacts", {})
    input_data = BuildInput(
        solution_architecture=artifacts.get("solution_architecture", design),
        guardrail_spec=artifacts.get("guardrail_spec", {}),
        data_flow_diagram=artifacts.get("data_flow_diagram", ""),
        env_variables=env_variables or [],
    )
    return agent.run(input_data)
