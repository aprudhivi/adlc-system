"""Tests for Phase 01 — Discovery & Ideate Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.phase01_discovery import DiscoveryAgent, DiscoveryInput, DiscoveryOutput, run_phase01


VALID_OUTPUT = {
    "phase": "01",
    "gate": "G1",
    "status": "PASS",
    "artifacts": {
        "brd": {
            "title": "AI Document Summarisation Agent BRD",
            "objective": "Speed up document review by 10x",
            "functional_requirements": [
                {"id": "FR-01", "description": "Ingest PDFs", "pillars": ["OBS"]},
                {"id": "FR-02", "description": "Summarise text", "pillars": ["RA"]},
                {"id": "FR-03", "description": "REST API integration", "pillars": ["SEC"]},
            ],
            "non_functional_requirements": [
                {"id": "NFR-01", "description": "< 60s latency", "pillars": ["COST"]}
            ],
            "stakeholders": [
                {"role": "Product Owner", "interest": "Delivery", "influence": "H"}
            ],
        },
        "use_case_canvas": {
            "primary_use_case": "Document summarisation for legal review",
            "actors": ["Legal analyst", "Document management system"],
            "triggers": ["New document uploaded"],
            "outcomes": ["Summary generated with citations"],
        },
        "risk_tier": {
            "tier": 2,
            "rationale": "Handles sensitive legal documents; no autonomous decisions",
            "hitl_checkpoints": ["Summary review before publishing"],
        },
        "agent_charter": {
            "name": "DocSumAgent",
            "purpose": "Summarise legal documents with citations",
            "constraints": ["No autonomous publishing", "PII must be redacted"],
            "success_metrics": ["Accuracy > 90%", "Latency < 60s"],
        },
    },
    "issues": ["Document volume per day not specified"],
    "recommendations": ["Clarify DMS integration API before Phase 02"],
    "hitl_required": True,
    "next_phase": "02",
}


class TestDiscoveryInput:
    def test_requires_use_case_brief(self) -> None:
        with pytest.raises(Exception):
            DiscoveryInput()  # type: ignore[call-arg]

    def test_accepts_valid_brief(self, sample_brief: str) -> None:
        inp = DiscoveryInput(use_case_brief=sample_brief)
        assert inp.use_case_brief == sample_brief

    def test_optional_business_context(self, sample_brief: str) -> None:
        inp = DiscoveryInput(
            use_case_brief=sample_brief, business_context="Legal tech startup"
        )
        assert inp.business_context == "Legal tech startup"

    def test_optional_additional_context(self, sample_brief: str) -> None:
        inp = DiscoveryInput(use_case_brief=sample_brief, additional_context="Extra info")
        assert inp.additional_context == "Extra info"


class TestDiscoveryOutput:
    def test_valid_output_parses(self) -> None:
        out = DiscoveryOutput.model_validate(VALID_OUTPUT)
        assert out.phase == "01"
        assert out.gate == "G1"

    def test_status_is_string(self) -> None:
        out = DiscoveryOutput.model_validate(VALID_OUTPUT)
        assert out.status in ("PASS", "PARTIAL", "BLOCKED")

    def test_hitl_required_is_bool(self) -> None:
        out = DiscoveryOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.hitl_required, bool)

    def test_artifacts_contains_four_deliverables(self) -> None:
        out = DiscoveryOutput.model_validate(VALID_OUTPUT)
        for key in ("brd", "use_case_canvas", "risk_tier", "agent_charter"):
            assert key in out.artifacts

    def test_next_phase_is_02(self) -> None:
        out = DiscoveryOutput.model_validate(VALID_OUTPUT)
        assert out.next_phase == "02"

    def test_missing_required_field_raises(self) -> None:
        bad = {k: v for k, v in VALID_OUTPUT.items() if k != "status"}
        with pytest.raises(Exception):
            DiscoveryOutput.model_validate(bad)


class TestDiscoveryAgent:
    def test_agent_init(self, project_root: Path) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        assert agent.phase_id == "phase01"
        assert len(agent.system_prompt) > 10

    def test_system_prompt_contains_deliverables(self, project_root: Path) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        assert "BRD" in agent.system_prompt

    def test_build_user_content_includes_brief(
        self, project_root: Path, sample_brief: str
    ) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        inp = DiscoveryInput(use_case_brief=sample_brief)
        content = agent._build_user_content(inp)
        assert sample_brief in content

    def test_build_user_content_includes_business_context(
        self, project_root: Path
    ) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        inp = DiscoveryInput(
            use_case_brief="Brief text", business_context="Legal tech"
        )
        content = agent._build_user_content(inp)
        assert "Legal tech" in content

    def test_build_user_content_includes_additional_context(
        self, project_root: Path
    ) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        inp = DiscoveryInput(
            use_case_brief="Brief text", additional_context="Some context"
        )
        content = agent._build_user_content(inp)
        assert "Some context" in content

    def test_parse_response_valid_json(self, project_root: Path) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        result = agent._parse_response(json.dumps(VALID_OUTPUT))
        assert result["phase"] == "01"
        assert result["gate"] == "G1"

    def test_parse_response_strips_markdown_fences(self, project_root: Path) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        wrapped = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
        result = agent._parse_response(wrapped)
        assert result["gate"] == "G1"

    def test_parse_response_invalid_raises(self, project_root: Path) -> None:
        agent = DiscoveryAgent(project_root=project_root)
        with pytest.raises(Exception):
            agent._parse_response("{not valid json}")

    def test_feedback_appended_to_system_prompt(self, project_root: Path) -> None:
        agent = DiscoveryAgent(
            project_root=project_root, feedback="Add more risk detail."
        )
        assert "Add more risk detail." in agent.system_prompt

    def test_run_calls_llm_and_returns_output(
        self,
        project_root: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps(VALID_OUTPUT))]
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=200)
        mock_client.messages.create.return_value = mock_response
        monkeypatch.setattr("anthropic.Anthropic", lambda: mock_client)

        result = run_phase01(
            use_case_brief=sample_brief,
            project_root=project_root,
        )
        assert result["phase"] == "01"
        assert result["gate"] == "G1"
        assert "_meta" in result
        mock_client.messages.create.assert_called_once()


class TestDiscoveryHITL:
    def test_hitl_required_flagged_when_true(self) -> None:
        out = DiscoveryOutput.model_validate(VALID_OUTPUT)
        assert out.hitl_required is True

    def test_hitl_false_variant_parses(self) -> None:
        variant = {**VALID_OUTPUT, "hitl_required": False}
        out = DiscoveryOutput.model_validate(variant)
        assert out.hitl_required is False
