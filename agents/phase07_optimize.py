"""Phase 07 — Optimization & Improvement Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agents.base import PhaseAgent


# ── Contracts ────────────────────────────────────────────────────────────────

class OptimizeInput(BaseModel):
    live_production_agent: dict[str, Any] = Field(
        ..., description="Agentic workflow and deployment config from Phases 03 & 06."
    )
    slas_and_drift_thresholds: dict[str, Any] = Field(
        ..., description="SLO definitions and drift tolerance thresholds from Phase 06."
    )
    telemetry: dict[str, Any] = Field(
        ..., description="Production telemetry: token counts, latencies, error rates, "
                         "cost, gate decisions, and guardrail outcomes.",
    )


class OptimizeOutput(BaseModel):
    """
    Matches the output schema defined in prompts/phase07.yaml.

    Keys: phase, gate, status, artifacts, issues, recommendations,
          hitl_required, next_phase.

    artifacts contains:
      - drift_quality_reports: SLA compliance, model drift, output quality
                               trends, hallucination / bias re-scan
      - cost_optimization_reports: token spend analysis, model-tier
                                   recommendations, caching & batching opportunities
      - improvement_triggers: prioritised backlog items that should feed back
                              into Phase 01 of the next ADLC cycle
      - retirement_plan: criteria for deprecating or replacing the current agent,
                         migration path, sunset timeline
    """
    phase: str = "07"
    gate: str = "G7"
    status: str  # PASS | PARTIAL | BLOCKED
    artifacts: dict[str, Any]
    issues: list[str]
    recommendations: list[str]
    hitl_required: bool
    next_phase: str = "01"   # loops back to Discovery for next cycle


# ── Agent ────────────────────────────────────────────────────────────────────

class OptimizeAgent(PhaseAgent):
    phase_id = "phase07"

    def _prompt_file(self) -> str:
        return "prompts/phase07.yaml"

    def _build_user_content(self, input_data: BaseModel) -> str:
        assert isinstance(input_data, OptimizeInput)
        parts = [
            "## Live Production Agent\n",
            json.dumps(input_data.live_production_agent, indent=2),
            "\n\n## SLAs & Drift Thresholds\n",
            json.dumps(input_data.slas_and_drift_thresholds, indent=2),
            "\n\n## Telemetry\n",
            json.dumps(input_data.telemetry, indent=2),
        ]
        parts.append(
            "\n\nExecute Phase 07. Produce all four deliverables (drift & quality "
            "reports, cost optimization reports, improvement triggers, retirement plan) "
            "and return a single JSON object with keys: phase, gate, status, artifacts, "
            "issues, recommendations, hitl_required, next_phase.\n\n"
            "IMPORTANT — Optimization rules:\n"
            "- Drift detection threshold: flag any metric that deviates > 15% from the "
            "Phase 04 eval baseline.\n"
            "- Do NOT recommend a model downgrade if the resulting quality drop would "
            "breach any SLO defined in Phase 06.\n"
            "- All cost estimates must reference current published pricing; flag if data "
            "may be stale (> 90 days).\n"
            "- The improvement_triggers list must be a standalone, self-contained "
            "backlog — no references to internal run IDs without explanation.\n"
            "- The retirement_plan must specify measurable criteria (not vague "
            "conditions) that would trigger agent retirement or replacement.\n"
            "- ROI must be tracked: include cost-per-unit-of-value metric."
        )
        return "".join(parts)

    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        data = self._extract_json(raw_text)
        validated = OptimizeOutput.model_validate(data)
        return validated.model_dump()


def run_phase07(
    all_phase_outputs: dict[str, Any],
    run_metadata: dict[str, Any],
    project_root: Path,
    feedback: str = "",
    run_id: str = "local",
) -> dict[str, Any]:
    """Convenience wrapper called by the orchestrator."""
    agent = OptimizeAgent(project_root=project_root, feedback=feedback, run_id=run_id)

    # Extract sub-dicts from upstream phase artifacts
    phase03 = all_phase_outputs.get("phase03", {})
    phase06 = all_phase_outputs.get("phase06", {})
    p03_artifacts = phase03.get("artifacts", {})
    p06_artifacts = phase06.get("artifacts", {})

    input_data = OptimizeInput(
        live_production_agent={
            "agentic_workflow": p03_artifacts.get("agentic_workflow", {}),
            "tool_integrations": p03_artifacts.get("tool_integrations", {}),
            "deployment": p06_artifacts.get("runbook_incident_playbook", {}),
        },
        slas_and_drift_thresholds={
            "slos": p06_artifacts.get("live_dashboards", {}).get("slos", []),
            "alert_rules": p06_artifacts.get("live_dashboards", {}).get("alert_rules", []),
            "drift_threshold_pct": 15,
        },
        telemetry=run_metadata,
    )
    return agent.run(input_data)
