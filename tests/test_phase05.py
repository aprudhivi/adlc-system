"""Tests for Phase 05 — Security & Governance Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.phase05_sec_gov import SecGovAgent, SecGovInput, SecGovOutput, run_phase05


VALID_OUTPUT = {
    "phase": "05",
    "gate": "G5",
    "status": "PASS",
    "artifacts": {
        "bias_scan_report": {
            "dimensions_tested": ["language", "gender", "legal_domain"],
            "findings": [
                {
                    "dimension": "language",
                    "finding": "Spanish accuracy 4% below English baseline",
                    "severity": "LOW",
                    "recommendation": "Expand Spanish golden dataset",
                    "status": "ACCEPTED",
                    "accepted_by": "Risk Owner — Jane Smith",
                }
            ],
            "overall_verdict": "CLEARED",
            "fairness_metrics_met": True,
        },
        "pii_exposure_report": {
            "data_types_assessed": [
                {
                    "data_type": "Document text (legal contracts)",
                    "classification": "SENSITIVE",
                    "exposure_risk": "LOW",
                    "controls": ["TLS in transit", "AES-256 at rest", "PII redaction middleware"],
                    "remediation_status": "COMPLETE",
                },
                {
                    "data_type": "User identity (email for audit log)",
                    "classification": "PII",
                    "exposure_risk": "LOW",
                    "controls": ["Pseudonymisation in logs", "30-day retention limit"],
                    "remediation_status": "COMPLETE",
                },
            ],
            "pii_within_thresholds": True,
            "residual_risk": "LOW",
            "data_retention_policy": "30 days for logs; 90 days for processed documents",
        },
        "compliance_checklist": {
            "frameworks": [
                {
                    "framework": "EU AI Act",
                    "risk_tier": "Limited Risk (Article 52)",
                    "controls": [
                        {"control": "Transparency disclosure to users", "status": "COMPLIANT"},
                        {"control": "Human oversight mechanism", "status": "COMPLIANT"},
                    ],
                    "overall_status": "COMPLIANT",
                },
                {
                    "framework": "OWASP LLM Top 10",
                    "controls": [
                        {"control": "LLM01: Prompt Injection", "status": "COMPLIANT"},
                        {"control": "LLM02: Insecure Output Handling", "status": "COMPLIANT"},
                        {"control": "LLM03: Training Data Poisoning", "status": "N/A"},
                        {"control": "LLM04: Model Denial of Service", "status": "COMPLIANT"},
                        {"control": "LLM05: Supply Chain Vulnerabilities", "status": "COMPLIANT"},
                        {"control": "LLM06: Sensitive Info Disclosure", "status": "COMPLIANT"},
                        {"control": "LLM07: Insecure Plugin Design", "status": "COMPLIANT"},
                        {"control": "LLM08: Excessive Agency", "status": "COMPLIANT"},
                        {"control": "LLM09: Overreliance", "status": "COMPLIANT"},
                        {"control": "LLM10: Model Theft", "status": "COMPLIANT"},
                    ],
                    "overall_status": "COMPLIANT",
                },
                {
                    "framework": "NIST AI RMF",
                    "controls": [
                        {"control": "GOVERN: Accountability structure defined", "status": "COMPLIANT"},
                        {"control": "MAP: Risk context documented", "status": "COMPLIANT"},
                        {"control": "MEASURE: Metrics established", "status": "COMPLIANT"},
                        {"control": "MANAGE: Incident response plan in place", "status": "PARTIAL"},
                    ],
                    "overall_status": "PARTIAL",
                },
                {
                    "framework": "GDPR",
                    "controls": [
                        {"control": "Lawful basis for processing", "status": "COMPLIANT"},
                        {"control": "Data minimisation", "status": "COMPLIANT"},
                        {"control": "Right to erasure documented", "status": "COMPLIANT"},
                        {"control": "Data retention limits enforced", "status": "COMPLIANT"},
                    ],
                    "overall_status": "COMPLIANT",
                },
            ],
            "overall_compliance_status": "PARTIAL",
            "blocking_issues": [],
        },
        "governance_sign_off": {
            "risk_owner": "Jane Smith, Chief Risk Officer",
            "sign_off_status": "APPROVED",
            "conditions": [
                "Incident response plan (NIST MANAGE) must be completed before GA launch",
                "Spanish dataset expansion tracked in backlog",
            ],
            "sign_off_date": "2025-01-15",
            "valid_until": "2025-07-15",
            "next_review": "2025-04-15",
        },
    },
    "issues": [
        "NIST AI RMF MANAGE control (incident response plan) is PARTIAL",
        "Spanish-language accuracy gap acknowledged as LOW risk",
    ],
    "recommendations": [
        "Complete incident response plan before GA launch",
        "Schedule bias re-scan after Spanish dataset expansion",
    ],
    "hitl_required": True,
    "next_phase": "06",
}


# ── Input contract tests ──────────────────────────────────────────────────────

class TestSecGovInput:
    def test_requires_eval_report(self, phase04_output: dict) -> None:
        eval_report = phase04_output["artifacts"]["eval_reports"]
        inp = SecGovInput(
            eval_report=eval_report,
            architecture_documentation={"solution_architecture": {}},
        )
        assert inp.eval_report is not None

    def test_requires_architecture_documentation(self, phase04_output: dict) -> None:
        eval_report = phase04_output["artifacts"]["eval_reports"]
        inp = SecGovInput(
            eval_report=eval_report,
            architecture_documentation={"solution_architecture": {}, "guardrail_spec": {}},
        )
        assert "solution_architecture" in inp.architecture_documentation

    def test_missing_eval_report_raises(self) -> None:
        with pytest.raises(Exception):
            SecGovInput(architecture_documentation={})  # type: ignore[call-arg]


# ── Output contract tests ─────────────────────────────────────────────────────

class TestSecGovOutput:
    def test_valid_output_parses(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert out.phase == "05"
        assert out.gate == "G5"

    def test_status_valid_value(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert out.status in ("PASS", "PARTIAL", "BLOCKED")

    def test_next_phase_is_06(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert out.next_phase == "06"

    def test_hitl_required_is_bool(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.hitl_required, bool)

    def test_artifacts_contains_four_deliverables(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        for key in (
            "bias_scan_report",
            "pii_exposure_report",
            "compliance_checklist",
            "governance_sign_off",
        ):
            assert key in out.artifacts, f"Missing deliverable: {key}"

    # Bias scan
    def test_bias_scan_tests_minimum_dimensions(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        dims = set(out.artifacts["bias_scan_report"]["dimensions_tested"])
        required = {"language", "gender"}
        assert required.issubset(dims), f"Bias scan missing dimensions: {required - dims}"

    def test_bias_scan_has_overall_verdict(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert "overall_verdict" in out.artifacts["bias_scan_report"]

    def test_bias_findings_have_severity(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        valid = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
        for f in out.artifacts["bias_scan_report"]["findings"]:
            assert f["severity"] in valid, f"Invalid severity: {f['severity']}"

    # PII report
    def test_pii_report_classifies_all_data_types(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        valid_classifications = {"PII", "SENSITIVE", "PUBLIC"}
        for dt in out.artifacts["pii_exposure_report"]["data_types_assessed"]:
            assert dt["classification"] in valid_classifications

    def test_pii_within_thresholds_is_bool(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert isinstance(
            out.artifacts["pii_exposure_report"]["pii_within_thresholds"], bool
        )

    def test_pii_report_has_retention_policy(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert "data_retention_policy" in out.artifacts["pii_exposure_report"]

    # Compliance checklist
    def test_compliance_covers_four_required_frameworks(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        framework_names = {
            f["framework"]
            for f in out.artifacts["compliance_checklist"]["frameworks"]
        }
        required = {"EU AI Act", "OWASP LLM Top 10", "NIST AI RMF", "GDPR"}
        assert required.issubset(framework_names), (
            f"Missing frameworks: {required - framework_names}"
        )

    def test_owasp_checklist_covers_all_10_categories(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        owasp = next(
            f for f in out.artifacts["compliance_checklist"]["frameworks"]
            if f["framework"] == "OWASP LLM Top 10"
        )
        control_ids = {c["control"].split(":")[0] for c in owasp["controls"]}
        expected = {f"LLM{i:02d}" for i in range(1, 11)}
        assert expected == control_ids, (
            f"OWASP LLM Top 10 coverage incomplete. Missing: {expected - control_ids}"
        )

    def test_no_blocking_issues_when_status_pass(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        if out.status == "PASS":
            blocking = out.artifacts["compliance_checklist"].get("blocking_issues", [])
            assert len(blocking) == 0

    def test_critical_finding_blocks_pipeline(self) -> None:
        critical_output = {
            **VALID_OUTPUT,
            "status": "BLOCKED",
            "artifacts": {
                **VALID_OUTPUT["artifacts"],
                "compliance_checklist": {
                    **VALID_OUTPUT["artifacts"]["compliance_checklist"],
                    "blocking_issues": ["LLM01 Prompt Injection — CRITICAL unmitigated"],
                },
            },
        }
        out = SecGovOutput.model_validate(critical_output)
        assert out.status == "BLOCKED"
        assert len(out.artifacts["compliance_checklist"]["blocking_issues"]) > 0

    # Governance sign-off
    def test_governance_sign_off_has_named_risk_owner(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        owner = out.artifacts["governance_sign_off"]["risk_owner"]
        assert isinstance(owner, str) and len(owner.strip()) > 0

    def test_governance_sign_off_has_explicit_status(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        status = out.artifacts["governance_sign_off"]["sign_off_status"]
        assert status in ("APPROVED", "REJECTED", "CONDITIONAL")

    def test_governance_sign_off_has_sign_off_date(self) -> None:
        out = SecGovOutput.model_validate(VALID_OUTPUT)
        assert "sign_off_date" in out.artifacts["governance_sign_off"]

    def test_missing_required_field_raises(self) -> None:
        bad = {k: v for k, v in VALID_OUTPUT.items() if k != "status"}
        with pytest.raises(Exception):
            SecGovOutput.model_validate(bad)


# ── Agent tests ───────────────────────────────────────────────────────────────

class TestSecGovAgent:
    def test_agent_init(self, project_root: Path) -> None:
        agent = SecGovAgent(project_root=project_root)
        assert agent.phase_id == "phase05"

    def test_system_prompt_lists_five_sub_agents(self, project_root: Path) -> None:
        agent = SecGovAgent(project_root=project_root)
        for sub in (
            "PII Scanner",
            "Bias Auditor",
            "Compliance Checker",
            "Policy Validator",
            "Sign-off Coordinator",
        ):
            assert sub in agent.system_prompt, f"Missing sub-agent: {sub}"

    def test_system_prompt_lists_four_deliverables(self, project_root: Path) -> None:
        agent = SecGovAgent(project_root=project_root)
        for deliverable in (
            "Bias scan report",
            "PII exposure report",
            "Compliance checklist",
            "Governance sign-off",
        ):
            assert deliverable in agent.system_prompt, f"Missing deliverable: {deliverable}"

    def test_gate_g5_exit_criteria_in_prompt(self, project_root: Path) -> None:
        agent = SecGovAgent(project_root=project_root)
        for criterion in ("PII within thresholds", "Bias scans cleared", "Compliance signed off"):
            assert criterion in agent.system_prompt, f"Missing G5 criterion: {criterion}"

    def test_build_user_content_includes_eval_report(
        self, project_root: Path, phase04_output: dict
    ) -> None:
        agent = SecGovAgent(project_root=project_root)
        inp = SecGovInput(
            eval_report=phase04_output["artifacts"]["eval_reports"],
            architecture_documentation={"solution_architecture": {}},
        )
        content = agent._build_user_content(inp)
        assert "Eval Report" in content

    def test_build_user_content_includes_architecture(
        self, project_root: Path, phase02_output: dict
    ) -> None:
        agent = SecGovAgent(project_root=project_root)
        arch_doc = {
            "solution_architecture": phase02_output["artifacts"]["solution_architecture"],
            "guardrail_spec": phase02_output["artifacts"]["guardrail_spec"],
        }
        inp = SecGovInput(
            eval_report={},
            architecture_documentation=arch_doc,
        )
        content = agent._build_user_content(inp)
        assert "Architecture Documentation" in content

    def test_user_content_enforces_critical_blocks_pipeline(
        self, project_root: Path
    ) -> None:
        agent = SecGovAgent(project_root=project_root)
        inp = SecGovInput(eval_report={}, architecture_documentation={})
        content = agent._build_user_content(inp)
        assert "CRITICAL" in content and "BLOCKED" in content

    def test_user_content_requires_four_compliance_frameworks(
        self, project_root: Path
    ) -> None:
        agent = SecGovAgent(project_root=project_root)
        inp = SecGovInput(eval_report={}, architecture_documentation={})
        content = agent._build_user_content(inp)
        for fw in ("EU AI Act", "OWASP LLM Top 10", "NIST AI RMF", "GDPR"):
            assert fw in content, f"Missing framework in user content: {fw}"

    def test_parse_response_valid(self, project_root: Path) -> None:
        agent = SecGovAgent(project_root=project_root)
        result = agent._parse_response(json.dumps(VALID_OUTPUT))
        assert result["phase"] == "05"
        assert result["gate"] == "G5"

    def test_parse_response_strips_markdown_fences(self, project_root: Path) -> None:
        agent = SecGovAgent(project_root=project_root)
        wrapped = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
        result = agent._parse_response(wrapped)
        assert result["gate"] == "G5"

    def test_feedback_injected_into_system_prompt(self, project_root: Path) -> None:
        agent = SecGovAgent(
            project_root=project_root,
            feedback="Escalate Spanish bias finding to MEDIUM severity.",
        )
        assert "Escalate Spanish bias finding" in agent.system_prompt

    def test_run_end_to_end(
        self,
        project_root: Path,
        phase01_output: dict,
        phase02_output: dict,
        phase03_output: dict,
        phase04_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps(VALID_OUTPUT))]
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=200)
        mock_client.messages.create.return_value = mock_response
        monkeypatch.setattr("anthropic.Anthropic", lambda: mock_client)

        result = run_phase05(
            requirements=phase01_output,
            design=phase02_output,
            build=phase03_output,
            eval_results=phase04_output,
            project_root=project_root,
        )
        assert result["phase"] == "05"
        assert result["gate"] == "G5"
        assert "_meta" in result
        mock_client.messages.create.assert_called_once()

    def test_run_extracts_sub_dicts_from_upstream_artifacts(
        self,
        project_root: Path,
        phase02_output: dict,
        phase04_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """run_phase05 must extract eval_reports and architecture sub-dicts."""
        captured: dict = {}

        def mock_run(self: SecGovAgent, input_data: SecGovInput) -> dict:  # type: ignore[override]
            captured["eval_report"] = input_data.eval_report
            captured["arch_doc"] = input_data.architecture_documentation
            return {**VALID_OUTPUT, "_meta": {}}

        monkeypatch.setattr(SecGovAgent, "run", mock_run)
        monkeypatch.setattr("anthropic.Anthropic", lambda: MagicMock())

        run_phase05(
            requirements={},
            design=phase02_output,
            build={},
            eval_results=phase04_output,
            project_root=project_root,
        )
        assert captured["eval_report"] == phase04_output["artifacts"]["eval_reports"]
        assert (
            captured["arch_doc"]["solution_architecture"]
            == phase02_output["artifacts"]["solution_architecture"]
        )
        assert (
            captured["arch_doc"]["guardrail_spec"]
            == phase02_output["artifacts"]["guardrail_spec"]
        )
