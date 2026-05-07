"""Tests for Phase 07 — Optimization & Improvement Agent."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agents.phase07_optimize import OptimizeAgent, OptimizeInput, OptimizeOutput, run_phase07


VALID_OUTPUT = {
    "phase": "07",
    "gate": "G7",
    "status": "PASS",
    "artifacts": {
        "drift_quality_reports": {
            "sla_compliance": {
                "availability_pct": 99.95,
                "error_rate_pct": 0.3,
                "p99_latency_ms": 420,
                "slo_breaches": [],
                "month_on_month_trend": "stable",
            },
            "model_drift": {
                "baseline_phase": "04",
                "metrics_compared": ["accuracy", "hallucination_rate", "bias_score"],
                "drift_detected": False,
                "flagged_metrics": [],
                "drift_threshold_pct": 15,
            },
            "output_quality_trends": {
                "weekly_scores": [0.91, 0.92, 0.90, 0.93],
                "trend": "improving",
                "anomalies": [],
            },
            "hallucination_bias_rescan": {
                "hallucination_rate_pct": 1.2,
                "bias_detected": False,
                "rescan_date": "2026-04-01",
            },
        },
        "cost_optimization_reports": {
            "token_spend_analysis": {
                "total_tokens_30d": 4500000,
                "total_cost_usd_30d": 67.50,
                "cost_per_unit_of_value": 0.045,
                "top_cost_phases": ["phase03", "phase04"],
                "pricing_data_age_days": 30,
                "pricing_stale": False,
            },
            "model_tier_recommendations": [
                {
                    "phase": "phase01",
                    "current_model": "claude-sonnet-4-20250514",
                    "recommended_model": "claude-haiku-4-5-20251001",
                    "estimated_saving_pct": 25,
                    "slo_impact": "none",
                    "slo_breach_risk": False,
                }
            ],
            "caching_opportunities": [
                {
                    "target": "phase02_architecture_prompt",
                    "strategy": "prompt_caching",
                    "estimated_saving_pct": 40,
                }
            ],
            "batching_opportunities": [
                {
                    "target": "eval_dataset_generation",
                    "strategy": "batch_api",
                    "estimated_saving_pct": 50,
                }
            ],
        },
        "improvement_triggers": [
            {
                "id": "IT-001",
                "priority": "HIGH",
                "title": "Add multi-language support to discovery phase",
                "description": "Current BRD generation is English-only; non-English briefs produce degraded output.",
                "affected_phase": "01",
                "success_criteria": "BRD quality score >= 0.85 for Spanish and French briefs",
                "estimated_effort": "M",
                "feed_into_phase": "01",
            },
            {
                "id": "IT-002",
                "priority": "MEDIUM",
                "title": "Improve JSON parse reliability in phase02",
                "description": "Phase 02 occasionally produces malformed JSON responses (~2% of runs).",
                "affected_phase": "02",
                "success_criteria": "JSON parse error rate < 0.1%",
                "estimated_effort": "S",
                "feed_into_phase": "01",
            },
        ],
        "retirement_plan": {
            "current_agent_version": "1.0.0",
            "retirement_criteria": [
                {
                    "criterion": "SLO breach sustained for 3 consecutive months",
                    "measurement": "availability_pct < 99% for 3 months",
                    "threshold": "availability_pct < 99.0",
                },
                {
                    "criterion": "Model drift exceeds 30% from Phase 04 baseline",
                    "measurement": "drift_pct > 30 on accuracy metric",
                    "threshold": "drift_pct > 30",
                },
                {
                    "criterion": "Successor agent passes G4 with score >= 0.90",
                    "measurement": "eval_score >= 0.90 in Phase 04",
                    "threshold": "eval_score >= 0.90",
                },
            ],
            "migration_path": {
                "steps": [
                    "Run parallel traffic split (5% to successor) for 30 days",
                    "Promote successor to 100% traffic on retirement trigger",
                    "Archive current agent outputs and prompts",
                ],
                "rollback_available": True,
                "rollback_window_days": 14,
            },
            "sunset_timeline": {
                "review_date": "2027-01-01",
                "hard_sunset_date": "2027-04-01",
            },
        },
    },
    "issues": [],
    "recommendations": [
        "Consider enabling prompt caching for phase02 to reduce cost by ~40%",
        "Schedule next drift rescan in 90 days",
    ],
    "hitl_required": False,
    "next_phase": "01",
}


class TestOptimizeOutput:
    def test_valid_output_parses(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert out.phase == "07"

    def test_gate_is_g7(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert out.gate == "G7"

    def test_next_phase_loops_to_01(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert out.next_phase == "01"

    def test_status_valid_values(self) -> None:
        valid = {"PASS", "PARTIAL", "BLOCKED"}
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert out.status in valid

    def test_all_four_deliverables_present(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        for key in (
            "drift_quality_reports",
            "cost_optimization_reports",
            "improvement_triggers",
            "retirement_plan",
        ):
            assert key in out.artifacts, f"Missing artifact: {key}"

    def test_drift_report_has_15pct_threshold(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        drift = out.artifacts["drift_quality_reports"]["model_drift"]
        assert drift["drift_threshold_pct"] == 15

    def test_cost_report_has_roi_metric(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        token_spend = out.artifacts["cost_optimization_reports"]["token_spend_analysis"]
        assert "cost_per_unit_of_value" in token_spend

    def test_model_tier_recommendation_no_slo_breach(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        recs = out.artifacts["cost_optimization_reports"]["model_tier_recommendations"]
        for rec in recs:
            assert rec["slo_breach_risk"] is False

    def test_improvement_triggers_are_self_contained(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        triggers = out.artifacts["improvement_triggers"]
        assert len(triggers) > 0
        for trigger in triggers:
            assert "id" in trigger
            assert "title" in trigger
            assert "description" in trigger
            assert "success_criteria" in trigger

    def test_retirement_criteria_are_measurable(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        criteria = out.artifacts["retirement_plan"]["retirement_criteria"]
        assert len(criteria) > 0
        for criterion in criteria:
            assert "threshold" in criterion, "Retirement criterion must have measurable threshold"
            assert "measurement" in criterion

    def test_retirement_plan_has_migration_path(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        plan = out.artifacts["retirement_plan"]
        assert "migration_path" in plan
        assert len(plan["migration_path"]["steps"]) > 0

    def test_pricing_staleness_flag_present(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        token_spend = out.artifacts["cost_optimization_reports"]["token_spend_analysis"]
        assert "pricing_stale" in token_spend

    def test_hitl_required_is_bool(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.hitl_required, bool)

    def test_issues_is_list(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.issues, list)

    def test_recommendations_is_list(self) -> None:
        out = OptimizeOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.recommendations, list)


class TestOptimizeInput:
    def test_valid_input_parses(self) -> None:
        inp = OptimizeInput(
            live_production_agent={"agentic_workflow": {}, "deployment": {}},
            slas_and_drift_thresholds={"slos": [], "drift_threshold_pct": 15},
            telemetry={"total_tokens": 4500000, "run_id": "test-run"},
        )
        assert inp.slas_and_drift_thresholds["drift_threshold_pct"] == 15

    def test_telemetry_accepts_arbitrary_keys(self) -> None:
        inp = OptimizeInput(
            live_production_agent={},
            slas_and_drift_thresholds={},
            telemetry={"latency_ms": 250, "error_rate": 0.01, "cost_usd": 12.5},
        )
        assert inp.telemetry["latency_ms"] == 250


class TestOptimizeAgent:
    def test_agent_phase_id(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        assert agent.phase_id == "phase07"

    def test_prompt_file_path(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        assert agent._prompt_file() == "prompts/phase07.yaml"

    def test_parse_response_valid(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        result = agent._parse_response(json.dumps(VALID_OUTPUT))
        assert result["phase"] == "07"
        assert result["gate"] == "G7"
        assert result["next_phase"] == "01"

    def test_parse_response_strips_markdown_fence(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        fenced = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
        result = agent._parse_response(fenced)
        assert result["phase"] == "07"

    def test_prompt_contains_four_sub_agents(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        prompt_text = agent.system_prompt
        sub_agents = [
            "Drift Monitor",
            "Cost Optimizer",
            "Feedback Aggregator",
            "Improvement Trigger",
        ]
        for sub in sub_agents:
            assert sub in prompt_text, f"Sub-agent '{sub}' missing from prompt"

    def test_prompt_contains_four_deliverables(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        prompt_text = agent.system_prompt
        deliverables = [
            "Drift",
            "Cost optimization",
            "Improvement triggers",
            "Retirement plan",
        ]
        for d in deliverables:
            assert d in prompt_text, f"Deliverable '{d}' missing from prompt"

    def test_prompt_contains_g7_exit_criteria(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        prompt_text = agent.system_prompt
        assert "G7" in prompt_text
        assert "ROI" in prompt_text

    def test_build_user_content_includes_drift_threshold(self, project_root: Path) -> None:
        agent = OptimizeAgent(project_root=project_root)
        inp = OptimizeInput(
            live_production_agent={"agentic_workflow": {}},
            slas_and_drift_thresholds={"drift_threshold_pct": 15},
            telemetry={"run_id": "test"},
        )
        content = agent._build_user_content(inp)
        assert "15%" in content or "drift_threshold_pct" in content

    def test_run_end_to_end(
        self,
        project_root: Path,
        phase03_output: dict,
        phase06_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps(VALID_OUTPUT))]
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=200)
        mock_client.messages.create.return_value = mock_response
        monkeypatch.setattr("anthropic.Anthropic", lambda: mock_client)

        all_outputs = {"phase03": phase03_output, "phase06": phase06_output}
        run_metadata = {"run_id": "test-run", "total_tokens": 4500000}

        result = run_phase07(
            all_phase_outputs=all_outputs,
            run_metadata=run_metadata,
            project_root=project_root,
        )
        assert result["phase"] == "07"
        assert result["gate"] == "G7"
        assert result["next_phase"] == "01"
        assert "_meta" in result

    def test_run_extracts_from_phase03_and_phase06(
        self,
        project_root: Path,
        phase03_output: dict,
        phase06_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured_input: list[OptimizeInput] = []
        original_run = OptimizeAgent.run

        def capturing_run(self: OptimizeAgent, input_data: OptimizeInput) -> dict:
            captured_input.append(input_data)
            return {**VALID_OUTPUT, "_meta": {}}

        monkeypatch.setattr(OptimizeAgent, "run", capturing_run)

        run_phase07(
            all_phase_outputs={"phase03": phase03_output, "phase06": phase06_output},
            run_metadata={"run_id": "x"},
            project_root=project_root,
        )
        assert len(captured_input) == 1
        inp = captured_input[0]
        assert "agentic_workflow" in inp.live_production_agent
        assert "drift_threshold_pct" in inp.slas_and_drift_thresholds
        assert inp.slas_and_drift_thresholds["drift_threshold_pct"] == 15
