"""
Orchestrator integration tests.

These tests run the full 7-phase pipeline (or subsets) end-to-end with:
  - All phase runners replaced by lightweight mocks (no real Anthropic API calls)
  - Gates in auto_approve=True mode
  - Guardianship checks mocked to return a clean pass
  - Real filesystem I/O (checkpoint, gate log, guardianship report, run report)

They verify the complete data flow from CLI input to written artefacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import typer

from gates.gate_engine import GATE_MAP, GateEngine, GateResult
from guardrails.pre_repo_checks import GuardianResult
from orchestrator import (
    Orchestrator,
    _load_settings,
    _normalise_phase,
    _resolve_resume,
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _phase_mock(phase_id: str) -> dict[str, Any]:
    """Minimal unified-schema output — every field the orchestrator touches."""
    num = phase_id.replace("phase", "")
    next_num = f"{int(num) + 1:02d}" if int(num) < 7 else "01"
    return {
        "phase": num,
        "gate": GATE_MAP.get(phase_id, "G?"),
        "status": "PASS",
        "artifacts": {
            # Include the first artifact key expected by each gate so exit-criteria
            # rendering (when not auto_approve) would show a tick.
            "mock_artifact": True,
        },
        "issues": [],
        "recommendations": [],
        "hitl_required": False,
        "next_phase": next_num,
        "_meta": {
            "phase": phase_id,
            "run_id": "int-test",
            "model": "claude-sonnet-4-20250514",
            "input_tokens": 100,
            "output_tokens": 200,
            "total_tokens": 300,
        },
    }


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch all 7 phase runners and guardianship checks."""
    for n in range(1, 8):
        pid = f"phase{n:02d}"
        monkeypatch.setattr(
            f"orchestrator.run_phase{n:02d}",
            lambda *a, _pid=pid, **kw: _phase_mock(_pid),
        )
    monkeypatch.setattr(
        "orchestrator.PreRepoGuardian.run_all",
        lambda self, project_path: GuardianResult(
            checks=[], run_id=getattr(self, "run_id", "test")
        ),
    )


# ── _normalise_phase ──────────────────────────────────────────────────────────

class TestNormalisePhase:
    @pytest.mark.parametrize("raw,expected", [
        ("1",        "phase01"),
        ("01",       "phase01"),
        ("7",        "phase07"),
        ("07",       "phase07"),
        ("phase1",   "phase01"),
        ("phase01",  "phase01"),
        ("phase07",  "phase07"),
        ("PHASE03",  "phase03"),
    ])
    def test_normalises_correctly(self, raw: str, expected: str) -> None:
        assert _normalise_phase(raw) == expected

    @pytest.mark.parametrize("bad", ["abc", "phase", "1.5", "", "phase-1"])
    def test_invalid_raises_bad_parameter(self, bad: str) -> None:
        with pytest.raises(typer.BadParameter):
            _normalise_phase(bad)


# ── _resolve_resume ───────────────────────────────────────────────────────────

class TestResolveResume:
    def test_resolves_directory(self, tmp_path: Path) -> None:
        cp = {"run_id": "resume-001", "phases_completed": ["phase01"]}
        (tmp_path / "checkpoint.json").write_text(json.dumps(cp), encoding="utf-8")
        data, run_dir = _resolve_resume(str(tmp_path))
        assert data["run_id"] == "resume-001"
        assert run_dir == tmp_path

    def test_resolves_direct_file(self, tmp_path: Path) -> None:
        cp = {"run_id": "resume-file"}
        f = tmp_path / "checkpoint.json"
        f.write_text(json.dumps(cp), encoding="utf-8")
        data, run_dir = _resolve_resume(str(f))
        assert data["run_id"] == "resume-file"
        assert run_dir == tmp_path

    def test_missing_checkpoint_raises(self, tmp_path: Path) -> None:
        with pytest.raises(typer.BadParameter, match="checkpoint.json"):
            _resolve_resume(str(tmp_path))

    def test_nonexistent_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(typer.BadParameter):
            _resolve_resume(str(tmp_path / "no_such.json"))


# ── Full pipeline — auto-approve ──────────────────────────────────────────────

class TestFullPipelineAutoApprove:
    def test_all_seven_phases_complete(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path
        )
        assert state["overall_status"] == "SUCCESS"
        for n in range(1, 8):
            assert f"phase{n:02d}" in state["phases_completed"]

    def test_seven_gate_history_entries(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path
        )
        assert len(state["gate_history"]) == 7

    def test_all_gates_auto_approved(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path
        )
        gate_ids = [g["gate_id"] for g in state["gate_history"]]
        assert gate_ids == ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
        assert all(g["status"] == "approved" for g in state["gate_history"])
        assert all(g["approver"] == "auto" for g in state["gate_history"])

    def test_token_total_is_sum_of_all_phases(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path
        )
        assert state["total_tokens"] == 7 * 300  # 300 per phase mock


# ── Artefact files ────────────────────────────────────────────────────────────

class TestArtefactFiles:
    def test_checkpoint_written(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        orch.run(use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path)
        cp_file = tmp_path / "checkpoint.json"
        assert cp_file.exists()
        cp = json.loads(cp_file.read_text())
        assert cp["overall_status"] == "SUCCESS"

    def test_run_report_json_written(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        orch.run(use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path)
        report = tmp_path / "adlc_run_report.json"
        assert report.exists()
        data = json.loads(report.read_text())
        assert data["run_id"] == "int-test"
        assert data["overall_status"] == "SUCCESS"

    def test_run_report_md_written(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        orch.run(use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path)
        md = (tmp_path / "adlc_run_report.md").read_text()
        assert "int-test" in md
        assert "SUCCESS" in md

    def test_gate_log_written_inside_run_dir(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        orch.run(use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path)
        gate_log = tmp_path / "gates" / "int-test.json"
        assert gate_log.exists(), f"Gate log not found at {gate_log}"
        entries = json.loads(gate_log.read_text())
        assert len(entries) == 7
        assert entries[0]["gate_id"] == "G1"
        assert entries[-1]["gate_id"] == "G7"

    def test_gate_log_entries_have_required_fields(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        orch.run(use_case_brief=sample_brief, run_id="int-test", run_dir=tmp_path)
        entries = json.loads((tmp_path / "gates" / "int-test.json").read_text())
        for entry in entries:
            for key in ("gate_id", "status", "approver", "timestamp"):
                assert key in entry, f"Missing key '{key}' in gate entry: {entry}"


# ── Single-phase mode ─────────────────────────────────────────────────────────

class TestSinglePhaseMode:
    @pytest.mark.parametrize("phase_num", [1, 2, 4, 5, 6, 7])
    def test_only_target_phase_runs(
        self,
        phase_num: int,
        tmp_path: Path,
        sample_brief: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pid = f"phase{phase_num:02d}"
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(
            settings=_load_settings(), auto_approve=True, single_phase=pid
        )
        state = orch.run(
            use_case_brief=sample_brief, run_id="single-run", run_dir=tmp_path
        )
        assert pid in state["phases_completed"]
        assert len(state["phases_completed"]) == 1

    def test_single_phase_status_success(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(
            settings=_load_settings(), auto_approve=True, single_phase="phase03"
        )
        state = orch.run(
            use_case_brief=sample_brief, run_id="single-run", run_dir=tmp_path
        )
        assert state["overall_status"] == "SUCCESS"


# ── Checkpoint resume ─────────────────────────────────────────────────────────

class TestCheckpointResume:
    def test_resume_skips_completed_phases(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        executed: list[str] = []

        def tracking(phase_id: str):
            def runner(*a, **kw):
                executed.append(phase_id)
                return _phase_mock(phase_id)
            return runner

        for n in range(1, 8):
            monkeypatch.setattr(
                f"orchestrator.run_phase{n:02d}", tracking(f"phase{n:02d}")
            )
        monkeypatch.setattr(
            "orchestrator.PreRepoGuardian.run_all",
            lambda self, project_path: GuardianResult(checks=[]),
        )

        # Seed checkpoint with phases 01–04 already done
        completed = [f"phase{n:02d}" for n in range(1, 5)]
        checkpoint = {
            "run_id": "resume-test",
            "started_at": "2026-01-01T12:00:00Z",
            "use_case_brief": sample_brief,
            "phases_completed": completed,
            "phases_failed": [],
            "gate_history": [],
            "guardrail_outcomes": [],
            "total_tokens": 1200,
            "overall_status": "IN_PROGRESS",
            **{pid: _phase_mock(pid) for pid in completed},
        }
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief,
            run_id="resume-test",
            run_dir=tmp_path,
            checkpoint=checkpoint,
        )
        assert state["overall_status"] == "SUCCESS"
        # Only phases 05, 06, 07 should have actually run
        assert set(executed) == {"phase05", "phase06", "phase07"}

    def test_resume_preserves_token_total(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        checkpoint = {
            "run_id": "resume-token",
            "started_at": "2026-01-01T12:00:00Z",
            "use_case_brief": sample_brief,
            "phases_completed": ["phase01", "phase02"],
            "phases_failed": [],
            "gate_history": [],
            "guardrail_outcomes": [],
            "total_tokens": 5000,  # pre-existing token count
            "overall_status": "IN_PROGRESS",
            "phase01": _phase_mock("phase01"),
            "phase02": _phase_mock("phase02"),
        }
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief,
            run_id="resume-token",
            run_dir=tmp_path,
            checkpoint=checkpoint,
        )
        # 5000 existing + 5 remaining phases × 300 each
        assert state["total_tokens"] == 5000 + 5 * 300


# ── Gate — reject halts pipeline ──────────────────────────────────────────────

class TestGateRejectionHaltsPipeline:
    def test_reject_at_g1_stops_pipeline(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        original_evaluate = GateEngine.evaluate

        def patched_evaluate(self, gate_id: str, phase_output: dict) -> GateResult:
            if gate_id == "G1":
                r = GateResult(
                    gate_id="G1", status="rejected",
                    note="BRD incomplete", approver="human"
                )
                self._persist(r)
                return r
            return original_evaluate(self, gate_id, phase_output)

        monkeypatch.setattr(GateEngine, "evaluate", patched_evaluate)
        orch = Orchestrator(settings=_load_settings(), auto_approve=False)
        state = orch.run(
            use_case_brief=sample_brief, run_id="reject-run", run_dir=tmp_path
        )
        assert state["overall_status"] == "FAILED"
        assert "phase01" in state["phases_failed"]
        assert not any(
            p in state.get("phases_completed", [])
            for p in ["phase02", "phase03", "phase04"]
        )

    def test_reject_at_g4_leaves_g1_g3_completed(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        original_evaluate = GateEngine.evaluate

        def patched_evaluate(self, gate_id: str, phase_output: dict) -> GateResult:
            if gate_id == "G4":
                r = GateResult(
                    gate_id="G4", status="rejected",
                    note="Eval score too low", approver="human"
                )
                self._persist(r)
                return r
            return original_evaluate(self, gate_id, phase_output)

        monkeypatch.setattr(GateEngine, "evaluate", patched_evaluate)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="g4-reject", run_dir=tmp_path
        )
        assert state["overall_status"] == "FAILED"
        for p in ["phase01", "phase02", "phase03"]:
            assert p in state["phases_completed"]
        assert "phase04" in state["phases_failed"]


# ── Gate — feedback triggers re-run ──────────────────────────────────────────

class TestGateFeedbackRerun:
    def test_feedback_reruns_phase_then_approves(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        g1_call_count = [0]
        original_evaluate = GateEngine.evaluate

        def patched_evaluate(self, gate_id: str, phase_output: dict) -> GateResult:
            if gate_id == "G1":
                g1_call_count[0] += 1
                if g1_call_count[0] == 1:
                    r = GateResult(
                        gate_id="G1", status="feedback",
                        note="Add cost estimate to BRD", approver="human"
                    )
                    self._persist(r)
                    return r
                # Second call: approve
                r = GateResult(gate_id="G1", status="approved", approver="human")
                self._persist(r)
                return r
            return original_evaluate(self, gate_id, phase_output)

        monkeypatch.setattr(GateEngine, "evaluate", patched_evaluate)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="feedback-run", run_dir=tmp_path
        )
        assert g1_call_count[0] == 2  # initial + feedback re-run
        assert "phase01" in state["phases_completed"]
        assert state["overall_status"] == "SUCCESS"

    def test_feedback_exceeding_max_cycles_fails(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        original_evaluate = GateEngine.evaluate

        def always_feedback(self, gate_id: str, phase_output: dict) -> GateResult:
            if gate_id == "G1":
                r = GateResult(
                    gate_id="G1", status="feedback",
                    note="Still not good enough", approver="human"
                )
                self._persist(r)
                return r
            return original_evaluate(self, gate_id, phase_output)

        monkeypatch.setattr(GateEngine, "evaluate", always_feedback)
        settings = _load_settings()
        # Force max_feedback_cycles=2 so the test runs quickly
        settings.setdefault("gates", {})["max_feedback_cycles"] = 2
        orch = Orchestrator(settings=settings, auto_approve=False)
        state = orch.run(
            use_case_brief=sample_brief, run_id="max-feedback", run_dir=tmp_path
        )
        assert state["overall_status"] == "FAILED"
        assert "phase01" in state["phases_failed"]


# ── Guardianship integration ──────────────────────────────────────────────────

class TestGuardianshipIntegration:
    def test_guardianship_blocks_pipeline_on_failure(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from guardrails.pre_repo_checks import GuardianBlockError, CheckResult

        for n in range(1, 8):
            pid = f"phase{n:02d}"
            monkeypatch.setattr(
                f"orchestrator.run_phase{n:02d}",
                lambda *a, _pid=pid, **kw: _phase_mock(_pid),
            )

        failing_result = GuardianResult(
            checks=[CheckResult("static_analysis", passed=False, details="ruff failed")]
        )

        def failing_run_all(self, project_path: str) -> GuardianResult:
            raise GuardianBlockError(failing_result)

        monkeypatch.setattr("orchestrator.PreRepoGuardian.run_all", failing_run_all)

        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="guardian-fail", run_dir=tmp_path
        )
        assert state["overall_status"] == "FAILED"
        # phase03 gate passed but guardianship blocked phase04 onward
        assert "phase03" in state.get("phases_completed", [])
        assert "phase04" not in state.get("phases_completed", [])

    def test_guardianship_passes_pipeline_continues(
        self, tmp_path: Path, sample_brief: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_pipeline(monkeypatch)
        orch = Orchestrator(settings=_load_settings(), auto_approve=True)
        state = orch.run(
            use_case_brief=sample_brief, run_id="guardian-pass", run_dir=tmp_path
        )
        assert state["overall_status"] == "SUCCESS"
        # All 7 phases including those after phase03 completed
        for n in range(1, 8):
            assert f"phase{n:02d}" in state["phases_completed"]
