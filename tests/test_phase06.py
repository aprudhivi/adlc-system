"""Tests for Phase 06 — Deploy Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.phase06_deploy import DeployAgent, DeployInput, DeployOutput, run_phase06


VALID_OUTPUT = {
    "phase": "06",
    "gate": "G6",
    "status": "PASS",
    "artifacts": {
        "runbook_incident_playbook": {
            "pre_deployment_checklist": [
                "All CI checks green on main branch",
                "Governance sign-off dated within 90 days",
                "Secrets rotated and validated in secrets manager",
                "Canary environment provisioned and smoke-tested",
            ],
            "canary_deployment": {
                "traffic_split": "5% canary / 95% stable",
                "success_criteria": [
                    "Error rate < 1% over 30 minutes",
                    "P95 latency < 3000ms",
                    "No CRITICAL alerts fired",
                ],
                "observation_window_minutes": 30,
                "promotion_steps": ["5% → 25% → 50% → 100%"],
            },
            "deployment_steps": [
                "Push Docker image to ECR (tag: release-<version>)",
                "Update ECS task definition with new image",
                "Deploy canary (5% traffic) via blue/green switch",
                "Monitor for 30 minutes against success criteria",
                "Promote to 100% if criteria met; else rollback",
            ],
            "rollback_procedure": {
                "trigger_conditions": [
                    "Error rate > 5% for 5 consecutive minutes",
                    "P99 latency > 5000ms for 5 consecutive minutes",
                    "CRITICAL alert fired",
                ],
                "rollback_steps": [
                    "Switch ECS service back to previous task definition revision",
                    "Verify traffic returns to stable (< 1% error rate)",
                    "Notify on-call Slack channel #incidents",
                    "Open post-mortem ticket",
                ],
                "max_rollback_time_minutes": 5,
                "data_migration_reversal": "Apply reverse migration script v<prev>",
            },
            "post_deployment_verification": [
                "Smoke test /health and /v1/summarise endpoints",
                "Verify structured logs flowing to log aggregator",
                "Confirm SLO dashboards show green",
                "Confirm no PII in log output (automated check)",
            ],
            "on_call_escalation": {
                "primary": "On-call engineer (PagerDuty rotation)",
                "secondary": "Engineering lead",
                "tertiary": "CTO for SEV1",
            },
        },
        "incident_response_plan": {
            "severity_levels": [
                {
                    "level": "SEV1",
                    "description": "Complete service outage or data breach",
                    "response_sla_minutes": 15,
                    "escalation": "CTO + Legal notified immediately",
                },
                {
                    "level": "SEV2",
                    "description": "Significant degradation affecting > 20% of users",
                    "response_sla_minutes": 30,
                    "escalation": "Engineering lead notified",
                },
                {
                    "level": "SEV3",
                    "description": "Minor degradation, workaround available",
                    "response_sla_minutes": 120,
                    "escalation": "On-call engineer handles",
                },
            ],
            "escalation_matrix": {
                "SEV1": ["On-call", "Eng Lead", "CTO", "Legal"],
                "SEV2": ["On-call", "Eng Lead"],
                "SEV3": ["On-call"],
            },
            "communication_channels": {
                "internal": "#incidents Slack channel",
                "external": "Status page at status.example.com",
                "regulatory": "DPO notified within 72h for data breaches (GDPR Art. 33)",
            },
            "post_mortem_template": {
                "sections": [
                    "Incident timeline",
                    "Root cause analysis",
                    "Impact assessment",
                    "Immediate remediation steps",
                    "Long-term prevention measures",
                    "Action items with owners and due dates",
                ],
                "sla_to_publish_hours": 48,
            },
        },
        "training_materials": {
            "user_guide": {
                "title": "DocSumAgent User Guide v1.0",
                "sections": [
                    "Getting started: uploading a document",
                    "Understanding the summary output",
                    "Reviewing citations",
                    "Requesting human review for flagged documents",
                    "FAQ",
                ],
                "format": "Confluence page + PDF export",
            },
            "operator_runbook": {
                "title": "DocSumAgent Operator Runbook v1.0",
                "sections": [
                    "System architecture overview",
                    "Starting and stopping the service",
                    "Monitoring and alerting reference",
                    "Common operational tasks",
                    "Escalation contacts",
                ],
                "format": "Confluence page",
            },
            "release_notes": {
                "version": "1.0.0",
                "highlights": [
                    "Initial release: PDF summarisation with citations",
                    "English language support",
                    "SharePoint MCP integration",
                ],
                "known_limitations": [
                    "Spanish accuracy 4% below English baseline — v2 planned",
                    "Image-only PDFs not supported",
                ],
            },
        },
        "live_dashboards": {
            "dashboards": [
                {
                    "name": "ADLC Service Overview",
                    "tool": "Datadog",
                    "panels": [
                        "Request rate (req/min)",
                        "Error rate (%)",
                        "P50 / P95 / P99 latency (ms)",
                        "Token usage per request",
                        "Active model version",
                    ],
                },
                {
                    "name": "Cost & Token Budget",
                    "tool": "Datadog",
                    "panels": [
                        "Daily token spend vs budget",
                        "Cost per summarisation ($)",
                        "Token budget utilisation (%)",
                    ],
                },
            ],
            "slos": [
                {
                    "service": "Summarisation API",
                    "availability_pct": 99.9,
                    "latency_p95_ms": 3000,
                    "error_budget_pct": 0.1,
                    "burn_rate_alert": "Page if error budget consumed > 50% in 1h",
                },
            ],
            "alert_rules": [
                {
                    "name": "High error rate",
                    "condition": "error_rate > 5% for 5m",
                    "severity": "SEV2",
                    "channel": "#incidents",
                },
                {
                    "name": "Token budget overrun",
                    "condition": "daily_token_spend > 80% of budget",
                    "severity": "SEV3",
                    "channel": "#cost-alerts",
                },
                {
                    "name": "P99 latency breach",
                    "condition": "p99_latency > 5000ms for 5m",
                    "severity": "SEV2",
                    "channel": "#incidents",
                },
            ],
            "on_call_rotation": {
                "tool": "PagerDuty",
                "schedule": "Weekly rotation, Mon 09:00 UTC handoff",
                "primary_contact": "On-call engineer",
                "escalation_timeout_minutes": 15,
            },
        },
    },
    "issues": [
        "Status page (status.example.com) not yet provisioned",
        "Confluence space for training materials pending IT approval",
    ],
    "recommendations": [
        "Provision status page before go-live",
        "Obtain Confluence space approval this sprint",
    ],
    "hitl_required": True,
    "next_phase": "07",
}


# ── Input contract tests ──────────────────────────────────────────────────────

class TestDeployInput:
    def test_requires_production_ready_agent(self, phase03_output: dict) -> None:
        agent_payload = {
            "agentic_workflow": phase03_output["artifacts"]["agentic_workflow"],
            "tool_integrations": phase03_output["artifacts"]["tool_integrations"],
        }
        inp = DeployInput(
            production_ready_agent=agent_payload,
            runbook_and_rollout_plan={},
        )
        assert inp.production_ready_agent is not None

    def test_requires_runbook_and_rollout_plan(self, phase05_output: dict) -> None:
        plan = {
            "governance_sign_off": phase05_output["artifacts"]["governance_sign_off"],
        }
        inp = DeployInput(production_ready_agent={}, runbook_and_rollout_plan=plan)
        assert "governance_sign_off" in inp.runbook_and_rollout_plan

    def test_missing_production_ready_agent_raises(self) -> None:
        with pytest.raises(Exception):
            DeployInput(runbook_and_rollout_plan={})  # type: ignore[call-arg]


# ── Output contract tests ─────────────────────────────────────────────────────

class TestDeployOutput:
    def test_valid_output_parses(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert out.phase == "06"
        assert out.gate == "G6"

    def test_status_valid_value(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert out.status in ("PASS", "PARTIAL", "BLOCKED")

    def test_next_phase_is_07(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert out.next_phase == "07"

    def test_hitl_required_is_bool(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert isinstance(out.hitl_required, bool)

    def test_artifacts_contains_four_deliverables(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        for key in (
            "runbook_incident_playbook",
            "incident_response_plan",
            "training_materials",
            "live_dashboards",
        ):
            assert key in out.artifacts, f"Missing deliverable: {key}"

    # Runbook & incident playbook
    def test_runbook_has_canary_deployment(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert "canary_deployment" in out.artifacts["runbook_incident_playbook"]

    def test_canary_has_success_criteria(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        canary = out.artifacts["runbook_incident_playbook"]["canary_deployment"]
        assert "success_criteria" in canary and len(canary["success_criteria"]) >= 1

    def test_rollback_achievable_under_10_minutes(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        rollback = out.artifacts["runbook_incident_playbook"]["rollback_procedure"]
        max_time = int(rollback["max_rollback_time_minutes"])
        assert max_time <= 10, f"Rollback time {max_time}m exceeds 10-minute policy"

    def test_rollback_has_trigger_conditions(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        rollback = out.artifacts["runbook_incident_playbook"]["rollback_procedure"]
        assert len(rollback["trigger_conditions"]) >= 1

    def test_post_deployment_verification_listed(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        pdv = out.artifacts["runbook_incident_playbook"]["post_deployment_verification"]
        assert isinstance(pdv, list) and len(pdv) >= 1

    def test_on_call_escalation_has_three_tiers(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        esc = out.artifacts["runbook_incident_playbook"]["on_call_escalation"]
        assert all(k in esc for k in ("primary", "secondary", "tertiary"))

    # Incident response plan
    def test_incident_response_defines_severity_levels(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        levels = out.artifacts["incident_response_plan"]["severity_levels"]
        assert isinstance(levels, list) and len(levels) >= 1

    def test_sev1_has_15_minute_response_sla(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        levels = out.artifacts["incident_response_plan"]["severity_levels"]
        sev1 = next((l for l in levels if l["level"] == "SEV1"), None)
        assert sev1 is not None, "SEV1 not defined in severity_levels"
        assert int(sev1["response_sla_minutes"]) <= 15

    def test_gdpr_breach_notification_mentioned(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        comms = out.artifacts["incident_response_plan"]["communication_channels"]
        # GDPR Art. 33 requires 72h notification — should appear somewhere
        all_text = json.dumps(comms).lower()
        assert "gdpr" in all_text or "72" in all_text

    def test_post_mortem_template_defined(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        pm = out.artifacts["incident_response_plan"]["post_mortem_template"]
        assert "sections" in pm and len(pm["sections"]) >= 1

    # Training materials
    def test_training_materials_has_user_guide(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert "user_guide" in out.artifacts["training_materials"]

    def test_training_materials_has_operator_runbook(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        assert "operator_runbook" in out.artifacts["training_materials"]

    def test_release_notes_has_known_limitations(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        rn = out.artifacts["training_materials"]["release_notes"]
        assert "known_limitations" in rn

    # Live dashboards
    def test_live_dashboards_has_at_least_one_dashboard(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        dashboards = out.artifacts["live_dashboards"]["dashboards"]
        assert isinstance(dashboards, list) and len(dashboards) >= 1

    def test_slo_has_availability_and_error_budget(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        for slo in out.artifacts["live_dashboards"]["slos"]:
            assert "availability_pct" in slo
            assert "error_budget_pct" in slo
            assert float(slo["availability_pct"]) >= 99.0

    def test_alert_rules_defined(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        alerts = out.artifacts["live_dashboards"]["alert_rules"]
        assert isinstance(alerts, list) and len(alerts) >= 1

    def test_alert_rules_have_severity(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        valid = {"SEV1", "SEV2", "SEV3"}
        for rule in out.artifacts["live_dashboards"]["alert_rules"]:
            assert rule["severity"] in valid, f"Invalid alert severity: {rule['severity']}"

    def test_on_call_rotation_defined(self) -> None:
        out = DeployOutput.model_validate(VALID_OUTPUT)
        rotation = out.artifacts["live_dashboards"]["on_call_rotation"]
        assert "tool" in rotation and "schedule" in rotation

    def test_missing_required_field_raises(self) -> None:
        bad = {k: v for k, v in VALID_OUTPUT.items() if k != "status"}
        with pytest.raises(Exception):
            DeployOutput.model_validate(bad)


# ── Agent tests ───────────────────────────────────────────────────────────────

class TestDeployAgent:
    def test_agent_init(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        assert agent.phase_id == "phase06"

    def test_system_prompt_lists_four_sub_agents(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        for sub in (
            "Rollout Orchestrator",
            "Runbook Generator",
            "Dashboard Provisioner",
            "Training Material Writer",
        ):
            assert sub in agent.system_prompt, f"Missing sub-agent: {sub}"

    def test_system_prompt_lists_four_deliverables(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        for deliverable in (
            "Runbook",
            "Incident response plan",
            "Training materials",
            "Live dashboards",
        ):
            assert deliverable in agent.system_prompt, f"Missing deliverable: {deliverable}"

    def test_gate_g6_exit_criteria_in_prompt(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        for criterion in ("Canary completed", "Monitoring live", "Runbook approved"):
            assert criterion in agent.system_prompt, f"Missing G6 criterion: {criterion}"

    def test_build_user_content_includes_production_agent(
        self, project_root: Path, phase03_output: dict
    ) -> None:
        agent = DeployAgent(project_root=project_root)
        inp = DeployInput(
            production_ready_agent=phase03_output["artifacts"]["agentic_workflow"],
            runbook_and_rollout_plan={},
        )
        content = agent._build_user_content(inp)
        assert "Production-Ready Agent" in content

    def test_build_user_content_includes_rollout_plan(
        self, project_root: Path, phase05_output: dict
    ) -> None:
        agent = DeployAgent(project_root=project_root)
        inp = DeployInput(
            production_ready_agent={},
            runbook_and_rollout_plan={
                "governance_sign_off": phase05_output["artifacts"]["governance_sign_off"]
            },
        )
        content = agent._build_user_content(inp)
        assert "Runbook & Rollout Plan" in content

    def test_user_content_enforces_rollback_under_10_minutes(
        self, project_root: Path
    ) -> None:
        agent = DeployAgent(project_root=project_root)
        inp = DeployInput(production_ready_agent={}, runbook_and_rollout_plan={})
        content = agent._build_user_content(inp)
        assert "10 minutes" in content

    def test_user_content_enforces_canary_requirement(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        inp = DeployInput(production_ready_agent={}, runbook_and_rollout_plan={})
        content = agent._build_user_content(inp)
        assert "anary" in content  # Canary / canary

    def test_user_content_enforces_secrets_at_runtime(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        inp = DeployInput(production_ready_agent={}, runbook_and_rollout_plan={})
        content = agent._build_user_content(inp)
        assert "secrets manager" in content.lower()

    def test_parse_response_valid(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        result = agent._parse_response(json.dumps(VALID_OUTPUT))
        assert result["phase"] == "06"
        assert result["gate"] == "G6"

    def test_parse_response_strips_markdown_fences(self, project_root: Path) -> None:
        agent = DeployAgent(project_root=project_root)
        wrapped = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
        result = agent._parse_response(wrapped)
        assert result["gate"] == "G6"

    def test_feedback_injected_into_system_prompt(self, project_root: Path) -> None:
        agent = DeployAgent(
            project_root=project_root,
            feedback="Add blue/green deployment strategy details.",
        )
        assert "blue/green deployment strategy" in agent.system_prompt

    def test_run_end_to_end(
        self,
        project_root: Path,
        phase01_output: dict,
        phase02_output: dict,
        phase03_output: dict,
        phase05_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps(VALID_OUTPUT))]
        mock_response.usage = MagicMock(input_tokens=100, output_tokens=200)
        mock_client.messages.create.return_value = mock_response
        monkeypatch.setattr("anthropic.Anthropic", lambda: mock_client)

        result = run_phase06(
            requirements=phase01_output,
            design=phase02_output,
            build=phase03_output,
            security=phase05_output,
            project_root=project_root,
        )
        assert result["phase"] == "06"
        assert result["gate"] == "G6"
        assert "_meta" in result
        mock_client.messages.create.assert_called_once()

    def test_run_extracts_sub_dicts_from_upstream_artifacts(
        self,
        project_root: Path,
        phase03_output: dict,
        phase05_output: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """run_phase06 must extract correct sub-dicts from phase03 and phase05 artifacts."""
        captured: dict = {}

        def mock_run(self: DeployAgent, input_data: DeployInput) -> dict:  # type: ignore[override]
            captured["production_ready_agent"] = input_data.production_ready_agent
            captured["runbook_and_rollout_plan"] = input_data.runbook_and_rollout_plan
            return {**VALID_OUTPUT, "_meta": {}}

        monkeypatch.setattr(DeployAgent, "run", mock_run)
        monkeypatch.setattr("anthropic.Anthropic", lambda: MagicMock())

        run_phase06(
            requirements={},
            design={},
            build=phase03_output,
            security=phase05_output,
            project_root=project_root,
        )
        assert (
            captured["production_ready_agent"]["agentic_workflow"]
            == phase03_output["artifacts"]["agentic_workflow"]
        )
        assert (
            captured["runbook_and_rollout_plan"]["governance_sign_off"]
            == phase05_output["artifacts"]["governance_sign_off"]
        )
