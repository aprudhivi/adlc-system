"""Tests for Phase 03 — Build Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.phase03_build import BuildAgent, BuildInput, BuildOutput, run_phase03


VALID_OUTPUT = {
    "phase": "03",
    "gate": "G3",
    "status": "PASS",
    "artifacts": {
        "agentic_workflow": {
            "orchestration": "ADLC Orchestrator chains agents sequentially",
            "agent_chain": [
                {
                    "step": 1,
                    "agent": "IngestionAgent",
                    "input": "pdf_bytes",
                    "output": "extracted_text",
                    "on_failure": "retry x3 then HITL",
                },
                {
                    "step": 2,
                    "agent": "SummaryAgent",
                    "input": "extracted_text",
                    "output": "summary_with_citations",
                    "on_failure": "retry x3 then HITL",
                },
            ],
            "tool_calls": [
                {"tool": "pdf_parser", "agent": "IngestionAgent", "purpose": "Extract text from PDF bytes"},
                {"tool": "citation_extractor", "agent": "SummaryAgent", "purpose": "Locate source passages"},
            ],
            "hitl_checkpoints": ["Risk-tier 3+ documents routed to human review queue"],
        },
        "tool_integrations": {
            "mcp_connectors": [
                {
                    "name": "SharePoint MCP",
                    "protocol": "MCP",
                    "endpoint": "${SHAREPOINT_MCP_ENDPOINT}",
                    "auth": "OAuth2 via env var SHAREPOINT_CLIENT_SECRET",
                    "operations": ["list_documents", "get_document", "upload_summary"],
                }
            ],
            "external_apis": [
                {
                    "name": "Anthropic API",
                    "base_url": "${ANTHROPIC_API_BASE}",
                    "auth": "Bearer ${ANTHROPIC_API_KEY}",
                    "retry_policy": "exponential backoff, max 5 attempts",
                }
            ],
        },
        "ci_code_repo": {
            "code_scaffolds": [
                {
                    "filename": "agents/ingestion_agent.py",
                    "language": "python",
                    "content": (
                        "# ADLC-generated scaffold\n"
                        "import anthropic\n"
                        "import structlog\n\n"
                        "log = structlog.get_logger()\n\n"
                        "class IngestionAgent:\n"
                        "    def run(self, pdf_bytes: bytes) -> str:\n"
                        "        # ADLC-TODO: implement PDF extraction\n"
                        "        raise NotImplementedError\n"
                    ),
                }
            ],
            "dockerfile": (
                "FROM python:3.12-slim\n"
                "RUN useradd -m -u 1000 app\n"
                "WORKDIR /app\n"
                "COPY requirements.txt .\n"
                "RUN pip install --no-cache-dir -r requirements.txt\n"
                "COPY . .\n"
                "USER app\n"
                'CMD ["python", "orchestrator.py"]\n'
            ),
            "ci_pipeline": (
                "name: CI\n"
                "on: [push, pull_request]\n"
                "jobs:\n"
                "  lint-and-test:\n"
                "    runs-on: ubuntu-latest\n"
                "    steps:\n"
                "      - uses: actions/checkout@v4\n"
                "      - uses: actions/setup-python@v5\n"
                "        with: {python-version: '3.12'}\n"
                "      - run: pip install -r requirements.txt\n"
                "      - run: ruff check .\n"
                "      - run: mypy .\n"
                "      - run: pytest --cov=. --cov-report=term-missing\n"
                "      - run: pip-audit\n"
            ),
            "env_template": (
                "# ADLC Environment Variables — copy to .env and fill in values\n"
                "ANTHROPIC_API_KEY=<your-anthropic-api-key>\n"
                "SHAREPOINT_MCP_ENDPOINT=<mcp-endpoint-url>\n"
                "SHAREPOINT_CLIENT_SECRET=<oauth2-client-secret>\n"
            ),
            "developer_runbook": (
                "## Local Setup\n"
                "1. `python -m venv .venv && source .venv/bin/activate`\n"
                "2. `pip install -r requirements.txt`\n"
                "3. Copy `.env.example` to `.env` and fill in secrets\n"
                "4. `python orchestrator.py run --brief brief.txt --skip-gates`\n"
            ),
            "versioned_prompts": [
                {"file": "prompts/phase01.yaml", "version": "1.0"},
                {"file": "prompts/phase02.yaml", "version": "1.0"},
            ],
        },
    },
    "issues": [
        "SharePoint MCP connector endpoint URL not yet confirmed",
        "PDF parsing for scanned docs (image-only) requires OCR — out of scope v1",
    ],
    "recommendations": [
        "Add OCR support in v2 for image-only PDFs",
        "Consider streaming responses for documents > 50 pages",
    ],
    "hitl_required": True,
    "next_phase": "04",
}


class TestBuildInput:
    def test_requires_solution_architecture(self, phase02_output: dict) -> None:
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        inp = BuildInput(solution_architecture=arch, guardrail_spec=gs)
        assert inp.solution_architecture is not None

    def test_requires_guardrail_spec(self, phase02_output: dict) -> None:
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        inp = BuildInput(solution_architecture=arch, guardrail_spec=gs)
        assert inp.guardrail_spec is not None

    def test_optional_data_flow_diagram(self, phase02_output: dict) -> None:
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        dfd = phase02_output["artifacts"]["data_flow_diagram"]
        inp = BuildInput(solution_architecture=arch, guardrail_spec=gs, data_flow_diagram=dfd)
        assert "graph" in inp.data_flow_diagram

    def test_optional_env_variables(self, phase02_output: dict) -> None:
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        inp = BuildInput(
            solution_architecture=arch,
            guardrail_spec=gs,
            env_variables=["ANTHROPIC_API_KEY", "SHAREPOINT_MCP_ENDPOINT"],
        )
        assert len(inp.env_variables) == 2

    def test_env_variables_defaults_to_empty(self, phase02_output: dict) -> None:
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        inp = BuildInput(solution_architecture=arch, guardrail_spec=gs)
        assert inp.env_variables == []


class TestBuildOutput:
    def test_valid_output_parses(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        assert out.phase == "03"
        assert out.gate == "G3"

    def test_status_valid_value(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        assert out.status in ("PASS", "PARTIAL", "BLOCKED")

    def test_next_phase_is_04(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        assert out.next_phase == "04"

    def test_hitl_required_is_bool(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.hitl_required, bool)

    def test_artifacts_contains_three_deliverables(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        for key in ("agentic_workflow", "tool_integrations", "ci_code_repo"):
            assert key in out.artifacts, f"Missing deliverable: {key}"

    def test_agentic_workflow_has_agent_chain(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        chain = out.artifacts["agentic_workflow"]["agent_chain"]
        assert isinstance(chain, list) and len(chain) >= 1

    def test_agentic_workflow_has_hitl_checkpoints(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        assert "hitl_checkpoints" in out.artifacts["agentic_workflow"]
        assert len(out.artifacts["agentic_workflow"]["hitl_checkpoints"]) >= 1

    def test_tool_integrations_has_mcp_connectors(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        mcp = out.artifacts["tool_integrations"]["mcp_connectors"]
        assert isinstance(mcp, list) and len(mcp) >= 1

    def test_mcp_connector_no_hardcoded_secrets(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        for conn in out.artifacts["tool_integrations"]["mcp_connectors"]:
            auth = conn.get("auth", "")
            # Auth should reference env vars, not contain literal secrets
            assert "${" in auth or "env" in auth.lower(), (
                f"MCP connector auth may contain hardcoded secret: {auth}"
            )

    def test_ci_code_repo_has_dockerfile(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        assert "dockerfile" in out.artifacts["ci_code_repo"]
        assert "FROM" in out.artifacts["ci_code_repo"]["dockerfile"]

    def test_dockerfile_runs_as_non_root(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        dockerfile = out.artifacts["ci_code_repo"]["dockerfile"]
        assert "USER" in dockerfile, "Dockerfile must set a non-root USER"
        # USER line must not be 'root'
        for line in dockerfile.splitlines():
            if line.strip().startswith("USER"):
                assert "root" not in line.lower(), "Dockerfile must not run as root"

    def test_env_template_uses_placeholders_not_real_values(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        env_template = out.artifacts["ci_code_repo"]["env_template"]
        # Real keys like sk- or specific secrets should not appear
        import re
        assert not re.search(r"sk-[A-Za-z0-9]{20,}", env_template), (
            "env_template contains what looks like a real API key"
        )

    def test_ci_pipeline_includes_required_steps(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        ci = out.artifacts["ci_code_repo"]["ci_pipeline"]
        for step in ("ruff", "mypy", "pytest"):
            assert step in ci, f"CI pipeline missing step: {step}"

    def test_versioned_prompts_listed(self) -> None:
        out = BuildOutput.model_validate(VALID_OUTPUT)
        prompts = out.artifacts["ci_code_repo"].get("versioned_prompts", [])
        assert isinstance(prompts, list) and len(prompts) >= 1

    def test_missing_required_field_raises(self) -> None:
        bad = {k: v for k, v in VALID_OUTPUT.items() if k != "status"}
        with pytest.raises(Exception):
            BuildOutput.model_validate(bad)


class TestBuildAgent:
    def test_agent_init(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        assert agent.phase_id == "phase03"

    def test_system_prompt_lists_four_sub_agents(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        for sub in ("Code Generator", "MCP Connector Builder", "Prompt Implementer", "CI Configurator"):
            assert sub in agent.system_prompt, f"Missing sub-agent: {sub}"

    def test_system_prompt_lists_three_deliverables(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        for deliverable in ("Agentic workflow", "Tool integrations", "CI-configured code repo"):
            assert deliverable in agent.system_prompt, f"Missing deliverable: {deliverable}"

    def test_gate_g3_exit_criteria_in_prompt(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        for criterion in ("Code review", "Prompts versioned", "Pre-repo guardrails"):
            assert criterion in agent.system_prompt, f"Missing G3 criterion: {criterion}"

    def test_build_user_content_includes_architecture(
        self, project_root: Path, phase02_output: dict
    ) -> None:
        agent = BuildAgent(project_root=project_root)
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        inp = BuildInput(solution_architecture=arch, guardrail_spec=gs)
        content = agent._build_user_content(inp)
        assert "Solution Architecture" in content

    def test_build_user_content_includes_guardrail_spec(
        self, project_root: Path, phase02_output: dict
    ) -> None:
        agent = BuildAgent(project_root=project_root)
        arch = phase02_output["artifacts"]["solution_architecture"]
        gs = phase02_output["artifacts"]["guardrail_spec"]
        inp = BuildInput(solution_architecture=arch, guardrail_spec=gs)
        content = agent._build_user_content(inp)
        assert "Guardrail Spec" in content

    def test_build_user_content_includes_env_vars(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        inp = BuildInput(
            solution_architecture={"agents": []},
            guardrail_spec={},
            env_variables=["ANTHROPIC_API_KEY", "SHAREPOINT_CLIENT_SECRET"],
        )
        content = agent._build_user_content(inp)
        assert "ANTHROPIC_API_KEY" in content
        assert "SHAREPOINT_CLIENT_SECRET" in content

    def test_user_content_reminds_no_secrets(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        inp = BuildInput(solution_architecture={}, guardrail_spec={})
        content = agent._build_user_content(inp)
        assert "Security rules" in content or "secrets" in content.lower()

    def test_parse_response_valid(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        result = agent._parse_response(json.dumps(VALID_OUTPUT))
        assert result["phase"] == "03"
        assert result["gate"] == "G3"

    def test_parse_response_strips_markdown_fences(self, project_root: Path) -> None:
        agent = BuildAgent(project_root=project_root)
        wrapped = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
        result = agent._parse_response(wrapped)
        assert result["gate"] == "G3"

    def test_feedback_injected_into_system_prompt(self, project_root: Path) -> None:
        agent = BuildAgent(
            project_root=project_root, feedback="Add streaming support."
        )
        assert "Add streaming support." in agent.system_prompt

    def test_run_end_to_end(
        self,
        project_root: Path,
        phase02_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps(VALID_OUTPUT))]
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=200)
        mock_client.messages.create.return_value = mock_response
        monkeypatch.setattr("anthropic.Anthropic", lambda: mock_client)

        result = run_phase03(
            requirements={},
            design=phase02_output,
            project_root=project_root,
        )
        assert result["phase"] == "03"
        assert result["gate"] == "G3"
        assert "_meta" in result
        mock_client.messages.create.assert_called_once()

    def test_run_extracts_sub_dicts_from_phase02_artifacts(
        self,
        project_root: Path,
        phase02_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """run_phase03 must pass solution_architecture and guardrail_spec, not the full phase02 dict."""
        captured: dict = {}

        def mock_run(self: BuildAgent, input_data: BuildInput) -> dict:  # type: ignore[override]
            captured["solution_architecture"] = input_data.solution_architecture
            captured["guardrail_spec"] = input_data.guardrail_spec
            return {**VALID_OUTPUT, "_meta": {}}

        monkeypatch.setattr(BuildAgent, "run", mock_run)
        monkeypatch.setattr("anthropic.Anthropic", lambda: MagicMock())

        run_phase03(requirements={}, design=phase02_output, project_root=project_root)
        assert captured["solution_architecture"] == phase02_output["artifacts"]["solution_architecture"]
        assert captured["guardrail_spec"] == phase02_output["artifacts"]["guardrail_spec"]
