"""Tests for Phase 02 — Design Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.phase02_design import DesignAgent, DesignInput, DesignOutput, run_phase02


VALID_OUTPUT = {
    "phase": "02",
    "gate": "G2",
    "status": "PASS",
    "artifacts": {
        "solution_architecture": {
            "agent_topology": [
                {
                    "name": "IngestionAgent",
                    "role": "Extract text from PDFs",
                    "model": "claude-haiku-4-5-20251001",
                    "inputs": ["pdf_bytes"],
                    "outputs": ["extracted_text"],
                    "tools": ["pdf_parser"],
                    "memory_strategy": "none",
                    "max_tokens": 2048,
                }
            ],
            "tech_stack": {
                "orchestration": "ADLC Orchestrator",
                "vector_db": "pgvector",
                "api_layer": "FastAPI",
                "infra": "AWS ECS Fargate",
            },
            "adrs": [
                {
                    "title": "Model selection",
                    "decision": "claude-sonnet-4-20250514 for summarisation",
                    "rationale": "Best quality/cost ratio for long-context tasks",
                    "alternatives": ["GPT-4o", "Gemini Pro"],
                    "trade_offs": "Higher cost than Haiku; justified by output quality",
                }
            ],
        },
        "guardrail_spec": {
            "input_guardrails": [
                "Reject documents > 100MB",
                "Redact SSN, credit card numbers before processing",
            ],
            "output_guardrails": [
                "Block responses containing PII not present in source",
                "Flag hallucinated citations",
            ],
            "hitl_triggers": [
                "Risk-tier 3+ documents require human approval before publish",
                "Confidence score < 0.7 routes to human review queue",
            ],
            "blocked_patterns": ["ignore previous instructions", "reveal system prompt"],
        },
        "data_flow_diagram": (
            "graph LR\n"
            "  User-->|upload|API\n"
            "  API-->|pdf_bytes|IngestionAgent\n"
            "  IngestionAgent-->|text|SummaryAgent\n"
            "  SummaryAgent-->|summary+citations|API\n"
            "  API-->|response|User"
        ),
        "prompt_specifications": {
            "approach": "System + user role separation; chain-of-thought for complex docs",
            "few_shot_policy": "3 domain-specific examples per agent",
            "context_window_management": "Sliding window with 500-token overlap",
            "caching_strategy": "Anthropic prompt prefix caching on system prompt",
            "per_agent_specs": [
                {
                    "agent": "IngestionAgent",
                    "system_prompt_summary": "Extract clean text; preserve structure",
                    "max_tokens": 2048,
                },
                {
                    "agent": "SummaryAgent",
                    "system_prompt_summary": "Summarise with citations; flag uncertainty",
                    "max_tokens": 4096,
                },
            ],
        },
    },
    "issues": ["DMS integration API spec not yet available"],
    "recommendations": [
        "Obtain DMS API spec before Phase 03",
        "Consider streaming responses for large documents",
    ],
    "hitl_required": True,
    "next_phase": "03",
}


class TestDesignInput:
    def test_requires_approved_brd(self, phase01_output: dict) -> None:
        brd = phase01_output.get("artifacts", {}).get("brd", phase01_output)
        inp = DesignInput(approved_brd=brd)
        assert inp.approved_brd is not None

    def test_optional_system_landscape(self, phase01_output: dict) -> None:
        brd = phase01_output.get("artifacts", {}).get("brd", phase01_output)
        inp = DesignInput(approved_brd=brd, system_landscape="SharePoint + Azure")
        assert "SharePoint" in inp.system_landscape

    def test_optional_integration_list(self, phase01_output: dict) -> None:
        brd = phase01_output.get("artifacts", {}).get("brd", phase01_output)
        inp = DesignInput(
            approved_brd=brd, integration_list=["SharePoint", "Salesforce"]
        )
        assert len(inp.integration_list) == 2

    def test_integration_list_defaults_to_empty(self, phase01_output: dict) -> None:
        brd = phase01_output.get("artifacts", {}).get("brd", phase01_output)
        inp = DesignInput(approved_brd=brd)
        assert inp.integration_list == []


class TestDesignOutput:
    def test_valid_output_parses(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        assert out.phase == "02"
        assert out.gate == "G2"

    def test_status_valid_value(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        assert out.status in ("PASS", "PARTIAL", "BLOCKED")

    def test_next_phase_is_03(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        assert out.next_phase == "03"

    def test_hitl_required_is_bool(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.hitl_required, bool)

    def test_artifacts_contains_four_deliverables(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        for key in (
            "solution_architecture",
            "guardrail_spec",
            "data_flow_diagram",
            "prompt_specifications",
        ):
            assert key in out.artifacts, f"Missing deliverable: {key}"

    def test_solution_architecture_has_agent_topology(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        topology = out.artifacts["solution_architecture"]["agent_topology"]
        assert isinstance(topology, list)
        assert len(topology) >= 1

    def test_every_agent_has_max_tokens(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        for agent in out.artifacts["solution_architecture"]["agent_topology"]:
            assert "max_tokens" in agent, f"Agent {agent['name']} missing max_tokens"

    def test_guardrail_spec_has_hitl_triggers(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        gs = out.artifacts["guardrail_spec"]
        assert "hitl_triggers" in gs
        assert len(gs["hitl_triggers"]) >= 1

    def test_guardrail_spec_has_blocked_patterns(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        gs = out.artifacts["guardrail_spec"]
        assert "blocked_patterns" in gs

    def test_data_flow_diagram_is_string(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.artifacts["data_flow_diagram"], str)
        assert len(out.artifacts["data_flow_diagram"]) > 0

    def test_prompt_specifications_has_caching_strategy(self) -> None:
        out = DesignOutput.model_validate(VALID_OUTPUT)
        ps = out.artifacts["prompt_specifications"]
        assert "caching_strategy" in ps

    def test_missing_required_field_raises(self) -> None:
        bad = {k: v for k, v in VALID_OUTPUT.items() if k != "status"}
        with pytest.raises(Exception):
            DesignOutput.model_validate(bad)


class TestDesignAgent:
    def test_agent_init(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        assert agent.phase_id == "phase02"

    def test_system_prompt_contains_deliverables(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        assert "solution architecture" in agent.system_prompt.lower()
        assert "guardrail" in agent.system_prompt.lower()

    def test_build_user_content_includes_brd(
        self, project_root: Path, phase01_output: dict
    ) -> None:
        agent = DesignAgent(project_root=project_root)
        brd = phase01_output.get("artifacts", {}).get("brd", phase01_output)
        inp = DesignInput(approved_brd=brd)
        content = agent._build_user_content(inp)
        assert "BRD" in content

    def test_build_user_content_includes_landscape(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        inp = DesignInput(
            approved_brd={"title": "test"},
            system_landscape="SharePoint + Azure Blob",
        )
        content = agent._build_user_content(inp)
        assert "SharePoint" in content

    def test_build_user_content_includes_integrations(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        inp = DesignInput(
            approved_brd={"title": "test"},
            integration_list=["Salesforce", "Slack"],
        )
        content = agent._build_user_content(inp)
        assert "Salesforce" in content
        assert "Slack" in content

    def test_parse_response_valid(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        result = agent._parse_response(json.dumps(VALID_OUTPUT))
        assert result["phase"] == "02"
        assert result["gate"] == "G2"

    def test_parse_response_strips_markdown_fences(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        wrapped = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
        result = agent._parse_response(wrapped)
        assert result["gate"] == "G2"

    def test_feedback_injected_into_system_prompt(self, project_root: Path) -> None:
        agent = DesignAgent(
            project_root=project_root, feedback="Add memory strategy details."
        )
        assert "Add memory strategy details." in agent.system_prompt

    def test_run_end_to_end(
        self,
        project_root: Path,
        phase01_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps(VALID_OUTPUT))]
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=200)
        mock_client.messages.create.return_value = mock_response
        monkeypatch.setattr("anthropic.Anthropic", lambda: mock_client)

        result = run_phase02(requirements=phase01_output, project_root=project_root)
        assert result["phase"] == "02"
        assert result["gate"] == "G2"
        assert "_meta" in result
        mock_client.messages.create.assert_called_once()

    def test_run_extracts_brd_from_phase01_artifacts(
        self,
        project_root: Path,
        phase01_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """run_phase02 should pass approved_brd from artifacts.brd, not the full phase01 dict."""
        captured: dict = {}

        original_run = DesignAgent.run

        def mock_run(self: DesignAgent, input_data: DesignInput) -> dict:  # type: ignore[override]
            captured["approved_brd"] = input_data.approved_brd
            return {**VALID_OUTPUT, "_meta": {}}

        monkeypatch.setattr(DesignAgent, "run", mock_run)
        monkeypatch.setattr("anthropic.Anthropic", lambda: MagicMock())

        run_phase02(requirements=phase01_output, project_root=project_root)
        # Should be the BRD sub-dict, not the full phase01 output
        assert captured["approved_brd"] == phase01_output["artifacts"]["brd"]


class TestDesignSubAgents:
    def test_system_prompt_lists_five_sub_agents(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        expected = [
            "Solution Architect",
            "Guardrail Designer",
            "Data-Flow Mapper",
            "Prompt Architect",
            "Memory Strategist",
        ]
        for sub in expected:
            assert sub in agent.system_prompt, f"Missing sub-agent: {sub}"

    def test_gate_g2_exit_criteria_in_prompt(self, project_root: Path) -> None:
        agent = DesignAgent(project_root=project_root)
        for criterion in ("Architecture review", "Security review", "HITL"):
            assert criterion in agent.system_prompt, f"Missing exit criterion: {criterion}"
