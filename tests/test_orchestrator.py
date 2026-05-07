"""Unit tests for the ADLC Orchestrator class."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from gates.gate_engine import GATE_MAP, GateEngine, GateResult
from guardrails.pre_repo_checks import GuardianResult
from orchestrator import Orchestrator, _load_settings, _normalise_phase, _write_run_report


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_phase_mock(phase_id: str) -> dict[str, Any]:
    """Minimal valid phase output the orchestrator can process."""
    phase_num = phase_id.replace("phase", "")
    return {
        "phase": phase_num,
        "gate": GATE_MAP.get(phase_id, "G?"),
        "status": "PASS",
        "artifacts": {"mock": True},
        "issues": [],
        "recommendations": [],
        "hitl_required": False,
        "next_phase": f"{int(phase_num) + 1:02d}" if int(phase_num) < 7 else "01",
        "_meta": {
            "phase": phase_id,
            "run_id": "test",
            "model": "claude-sonnet-4-20250514",
            "input_tokens": 100,
            "output_tokens": 200,
            "total_tokens": 300,
        },
    }


def _patch_all_phases(monkeypatch: pytest.MonkeyPatch) -> None:
    for n in range(1, 8):
        phase_id = f"phase{n:02d}"
        monkeypatch.setattr(
            f"orchestrator.run_phase{n:02d}",
            lambda *a, _pid=phase_id, **kw: _make_phase_mock(_pid),
        )
    monkeypatch.setattr(
        "orchestrator.PreRepoGuardian.run_all",
        lambda self, project_path: GuardianResult(checks=[], run_id=getattr(self, "run_id", "test")),
    )


# ── Settings ──────────────────────────────────────────────────────────────────

class TestLoadSettings:
    def test_loads_settings(self) -> None:
        settings = _load_settings()
        assert "phases" in settings
        assert len(settings["phases"]) == 7

    def test_all_seven_phases_configured(self) -> None:
        settings = _load_settings()
        ids = [p["id"] for p in settings["phases"]]
        assert ids == [
            "phase01", "phase02", "phase03",
            "phase04", "phase05", "phase06", "phase07",
        ]

    def test_phase03_has_guardrails_required(self) -> None:
        settings = _load_settings()
        ph03 = next(p for p in settings["phases"] if p["id"] == "phase03")
        assert ph03.get("guardrails_required") is True

    def test_model_is_configured(self) -> None:
        settings = _load_settings()
        model = settings.get("model") or settings.get("anthropic", {}).get("model", "")
        assert model
        assert "claude" in model


# ── _normalise_phase ──────────────────────────────────────────────────────────

class TestNormalisePhase:
    def test_two_digit_string(self) -> None:
        assert _normalise_phase("01") == "phase01"

    def test_one_digit_string(self) -> None:
        assert _normalise_phase("3") == "phase03"

    def test_phase_prefix_with_two_digits(self) -> None:
        assert _normalise_phase("phase07") == "phase07"

    def test_phase_prefix_with_one_digit(self) -> None:
        assert _normalise_phase("phase5") == "phase05"

    def test_invalid_raises_bad_parameter(self) -> None:
        import typer
        with pytest.raises(typer.BadParameter):
            _normalise_phase("abc")

    def test_invalid_float_raises(self) -> None:
        import typer
        with pytest.raises(typer.BadParameter):
            _normalise_phase("1.5")


# ── Orchestrator — auto_approve mode ──────────────────────────────────────────

class TestOrchestratorAutoApprove:
    @pytest.fixture
    def orch(self) -> Orchestrator:
        return Orchestrator(settings=_load_settings(), auto_approve=True)

    def test_full_run_succeeds(
        self,
        orch: Orchestrator,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        state = orch.run(
            use_case_brief=sample_brief, run_id="test-run", run_dir=tmp_path
        )
        assert state["overall_status"] == "SUCCESS"
        assert len(state["phases_completed"]) == 7

    def test_checkpoint_resumes_completed_phases(
        self,
        orch: Orchestrator,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        checkpoint = {
            "run_id": "resume-run",
            "started_at": "2026-01-01T12:00:00Z",
            "use_case_brief": sample_brief,
            "phases_completed": ["phase01", "phase02", "phase03", "phase04", "phase05"],
            "phases_failed": [],
            "gate_history": [],
            "guardrail_outcomes": [],
            "total_tokens": 1500,
            "overall_status": "IN_PROGRESS",
            **{f"phase{n:02d}": _make_phase_mock(f"phase{n:02d}") for n in range(1, 6)},
        }
        state = orch.run(
            use_case_brief=sample_brief,
            run_id="resume-run",
            run_dir=tmp_path,
            checkpoint=checkpoint,
        )
        assert state["overall_status"] == "SUCCESS"
        assert "phase06" in state["phases_completed"]
        assert "phase07" in state["phases_completed"]

    def test_single_phase_mode(
        self,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            "orchestrator.run_phase01",
            lambda *a, **kw: _make_phase_mock("phase01"),
        )
        orch = Orchestrator(
            settings=_load_settings(), auto_approve=True, single_phase="phase01"
        )
        state = orch.run(
            use_case_brief=sample_brief, run_id="single-run", run_dir=tmp_path
        )
        assert "phase01" in state["phases_completed"]
        assert "phase02" not in state.get("phases_completed", [])

    def test_gate_history_populated(
        self,
        orch: Orchestrator,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        state = orch.run(
            use_case_brief=sample_brief, run_id="test-run", run_dir=tmp_path
        )
        assert len(state["gate_history"]) == 7

    def test_all_gate_decisions_approved(
        self,
        orch: Orchestrator,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        state = orch.run(
            use_case_brief=sample_brief, run_id="test-run", run_dir=tmp_path
        )
        for g in state["gate_history"]:
            assert g["status"] == "approved"

    def test_total_tokens_accumulated(
        self,
        orch: Orchestrator,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        state = orch.run(
            use_case_brief=sample_brief, run_id="test-run", run_dir=tmp_path
        )
        assert state["total_tokens"] == 7 * 300

    def test_phase_runner_exception_fails_pipeline(
        self,
        orch: Orchestrator,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            "orchestrator.run_phase01",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("LLM error")),
        )
        state = orch.run(
            use_case_brief=sample_brief, run_id="error-run", run_dir=tmp_path
        )
        assert state["overall_status"] == "FAILED"
        assert "phase01" in state["phases_failed"]

    def test_gate_rejection_halts_pipeline(
        self,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        # Make gate engine return rejected for G1
        original_evaluate = GateEngine.evaluate

        def patched_evaluate(self, gate_id: str, phase_output: dict) -> GateResult:
            if gate_id == "G1":
                result = GateResult(
                    gate_id="G1", status="rejected",
                    note="BRD insufficient", approver="human"
                )
                self._persist(result)
                return result
            return original_evaluate(self, gate_id, phase_output)

        monkeypatch.setattr(GateEngine, "evaluate", patched_evaluate)
        orch = Orchestrator(settings=_load_settings(), auto_approve=False)
        state = orch.run(
            use_case_brief=sample_brief, run_id="reject-run", run_dir=tmp_path
        )
        assert state["overall_status"] == "FAILED"
        assert "phase01" in state["phases_failed"]
        # Later phases must not have run
        assert "phase02" not in state.get("phases_completed", [])

    def test_feedback_triggers_phase_rerun(
        self,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _patch_all_phases(monkeypatch)
        call_count = [0]
        original_evaluate = GateEngine.evaluate

        def patched_evaluate(self, gate_id: str, phase_output: dict) -> GateResult:
            if gate_id == "G1":
                call_count[0] += 1
                if call_count[0] == 1:
                    result = GateResult(
                        gate_id="G1", status="feedback",
                        note="Please add more detail", approver="human"
                    )
                    self._persist(result)
                    return result
                # Second call: approve
                result = GateResult(gate_id="G1", status="approved", approver="human")
                self._persist(result)
                return result
            return original_evaluate(self, gate_id, phase_output)

        monkeypatch.setattr(GateEngine, "evaluate", patched_evaluate)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="feedback-run", run_dir=tmp_path
        )
        # phase01 ran twice (initial + feedback re-run), then approved on second try
        assert call_count[0] >= 2
        assert "phase01" in state["phases_completed"]


# ── Run report ────────────────────────────────────────────────────────────────

class TestRunReport:
    def _base_state(self) -> dict[str, Any]:
        return {
            "run_id": "test-run",
            "started_at": "2026-01-01T12:00:00Z",
            "completed_at": "2026-01-01T13:00:00Z",
            "overall_status": "SUCCESS",
            "phases_completed": ["phase01", "phase02"],
            "phases_failed": [],
            "gate_history": [
                {"gate_id": "G1", "status": "approved", "note": None},
                {"gate_id": "G2", "status": "approved", "note": None},
            ],
            "guardrail_outcomes": [],
            "total_tokens": 1000,
            "total_cost_usd": 0.01,
        }

    def test_writes_json_and_md(self, tmp_path: Path) -> None:
        _write_run_report(tmp_path, self._base_state())
        assert (tmp_path / "adlc_run_report.json").exists()
        assert (tmp_path / "adlc_run_report.md").exists()

    def test_json_report_is_parseable(self, tmp_path: Path) -> None:
        _write_run_report(tmp_path, self._base_state())
        parsed = json.loads((tmp_path / "adlc_run_report.json").read_text())
        assert parsed["run_id"] == "test-run"

    def test_md_contains_run_id(self, tmp_path: Path) -> None:
        _write_run_report(tmp_path, self._base_state())
        md = (tmp_path / "adlc_run_report.md").read_text()
        assert "test-run" in md

    def test_md_gate_table_uses_status_column(self, tmp_path: Path) -> None:
        _write_run_report(tmp_path, self._base_state())
        md = (tmp_path / "adlc_run_report.md").read_text()
        assert "Status" in md
        assert "approved" in md

    def test_md_lists_completed_phases(self, tmp_path: Path) -> None:
        _write_run_report(tmp_path, self._base_state())
        md = (tmp_path / "adlc_run_report.md").read_text()
        assert "phase01" in md
        assert "phase02" in md
