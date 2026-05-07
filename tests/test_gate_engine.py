"""Tests for the ADLC Gate Engine."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from gates.gate_engine import GATE_MAP, GateEngine, GateResult


SAMPLE_OUTPUT = {
    "phase": "01",
    "gate": "G1",
    "status": "PASS",
    "artifacts": {
        "brd": {"title": "Test BRD"},
        "use_case_canvas": {"primary_use_case": "Test"},
        "risk_tier": {"tier": 1},
        "agent_charter": {"name": "TestAgent"},
    },
    "issues": [],
    "recommendations": [],
    "hitl_required": False,
    "next_phase": "02",
}


# ── Auto-approve (CI) mode ─────────────────────────────────────────────────────

class TestAutoApproveMode:
    """All gate tests in auto_approve=True to avoid interactive prompts."""

    def test_evaluate_returns_approved_when_auto_approve(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="test")
        result = engine.evaluate("G1", SAMPLE_OUTPUT)
        assert result.status == "approved"

    def test_approver_is_auto(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="test")
        result = engine.evaluate("G1", SAMPLE_OUTPUT)
        assert result.approver == "auto"

    def test_note_explains_auto_approve(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="test")
        result = engine.evaluate("G1", SAMPLE_OUTPUT)
        assert result.note is not None
        assert "auto" in result.note.lower() or "CI" in result.note

    def test_gate_map_covers_all_seven_phases(self) -> None:
        expected = {f"phase{n:02d}" for n in range(1, 8)}
        assert set(GATE_MAP.keys()) == expected

    def test_gate_ids_are_g1_through_g7(self) -> None:
        assert GATE_MAP["phase01"] == "G1"
        assert GATE_MAP["phase07"] == "G7"

    def test_gate_map_on_class(self) -> None:
        assert GateEngine.GATE_MAP == GATE_MAP

    def test_history_recorded_after_evaluate(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="test")
        engine.evaluate("G1", SAMPLE_OUTPUT)
        history = engine.get_history()
        assert len(history) == 1
        assert history[0]["gate_id"] == "G1"

    def test_history_accumulates_across_gates(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="test")
        for gate_id in ("G1", "G2", "G3"):
            engine.evaluate(gate_id, SAMPLE_OUTPUT)
        assert len(engine.get_history()) == 3

    def test_history_gate_ids_are_correct(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="test")
        for gate_id in ("G1", "G2"):
            engine.evaluate(gate_id, SAMPLE_OUTPUT)
        history = engine.get_history()
        assert history[0]["gate_id"] == "G1"
        assert history[1]["gate_id"] == "G2"


# ── GateResult model ───────────────────────────────────────────────────────────

class TestGateResult:
    def test_is_pydantic_model(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="t")
        result = engine.evaluate("G3", SAMPLE_OUTPUT)
        assert isinstance(result, GateResult)

    def test_status_is_literal(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="t")
        result = engine.evaluate("G1", SAMPLE_OUTPUT)
        assert result.status in {"approved", "rejected", "feedback"}

    def test_timestamp_is_datetime(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="t")
        result = engine.evaluate("G1", SAMPLE_OUTPUT)
        assert isinstance(result.timestamp, datetime)

    def test_to_dict_required_keys(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="t")
        result = engine.evaluate("G2", SAMPLE_OUTPUT)
        d = result.to_dict()
        for key in ("gate_id", "status", "note", "timestamp", "approver"):
            assert key in d, f"Missing key: {key}"

    def test_to_dict_is_json_serialisable(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path / "gates", run_id="t")
        result = engine.evaluate("G1", SAMPLE_OUTPUT)
        serialised = json.dumps(result.to_dict(), default=str)
        parsed = json.loads(serialised)
        assert parsed["gate_id"] == "G1"
        assert parsed["status"] == "approved"

    def test_manual_approved_result(self) -> None:
        r = GateResult(gate_id="G5", status="approved", approver="human")
        assert r.gate_id == "G5"
        assert r.status == "approved"
        assert r.note is None

    def test_manual_feedback_result(self) -> None:
        r = GateResult(gate_id="G3", status="feedback", note="Add more detail", approver="human")
        assert r.status == "feedback"
        assert r.note == "Add more detail"

    def test_manual_rejected_result(self) -> None:
        r = GateResult(gate_id="G7", status="rejected", note="SLO not met", approver="human")
        assert r.status == "rejected"


# ── Gate log persistence ───────────────────────────────────────────────────────

class TestGatePersistence:
    def test_log_file_created(self, tmp_path: Path) -> None:
        engine = GateEngine(
            auto_approve=True,
            gates_dir=tmp_path / "gates",
            run_id="run-001",
        )
        engine.evaluate("G1", SAMPLE_OUTPUT)
        log_path = tmp_path / "gates" / "run-001.json"
        assert log_path.exists()

    def test_log_contains_one_entry_after_one_evaluate(self, tmp_path: Path) -> None:
        engine = GateEngine(
            auto_approve=True,
            gates_dir=tmp_path / "gates",
            run_id="run-001",
        )
        engine.evaluate("G1", SAMPLE_OUTPUT)
        entries = json.loads((tmp_path / "gates" / "run-001.json").read_text())
        assert len(entries) == 1
        assert entries[0]["gate_id"] == "G1"

    def test_log_accumulates_across_gates(self, tmp_path: Path) -> None:
        engine = GateEngine(
            auto_approve=True,
            gates_dir=tmp_path / "gates",
            run_id="run-multi",
        )
        for gate in ("G1", "G2", "G3"):
            engine.evaluate(gate, SAMPLE_OUTPUT)
        entries = json.loads((tmp_path / "gates" / "run-multi.json").read_text())
        assert len(entries) == 3
        assert [e["gate_id"] for e in entries] == ["G1", "G2", "G3"]

    def test_log_run_id_in_filename(self, tmp_path: Path) -> None:
        run_id = "adlc-run-20260507-143200"
        engine = GateEngine(auto_approve=True, gates_dir=tmp_path, run_id=run_id)
        engine.evaluate("G4", SAMPLE_OUTPUT)
        assert (tmp_path / f"{run_id}.json").exists()

    def test_gates_dir_created_if_absent(self, tmp_path: Path) -> None:
        gates_dir = tmp_path / "deep" / "nested" / "gates"
        assert not gates_dir.exists()
        engine = GateEngine(auto_approve=True, gates_dir=gates_dir, run_id="t")
        engine.evaluate("G1", SAMPLE_OUTPUT)
        assert gates_dir.exists()


# ── Exit-criteria rendering (smoke test — no crash) ───────────────────────────

class TestExitCriteriaRendering:
    """Verify _render_gate_panel and _render_exit_criteria don't raise on valid input."""

    def test_render_does_not_raise_on_full_output(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        # Should not raise; just produces Rich output
        engine._render_gate_panel("G1", SAMPLE_OUTPUT)

    def test_render_handles_missing_artifacts(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        sparse_output = {"status": "PARTIAL", "issues": ["one issue"], "artifacts": {}}
        engine._render_gate_panel("G2", sparse_output)

    def test_render_handles_unknown_gate(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        engine._render_gate_panel("G9", SAMPLE_OUTPUT)

    def test_render_exit_criteria_all_present(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        engine._render_exit_criteria("G1", SAMPLE_OUTPUT)

    def test_render_exit_criteria_all_missing(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        engine._render_exit_criteria("G1", {"status": "BLOCKED", "artifacts": {}, "issues": []})


# ── Prompt parsing ─────────────────────────────────────────────────────────────

class TestPromptParsing:
    """_prompt_operator is covered by integration tests; test input normalisation here."""

    def test_approve_returns_approved(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        with patch("builtins.input", return_value="approve"):
            result = engine._prompt_operator("G1")
        assert result.status == "approved"
        assert result.approver == "human"

    def test_reject_returns_rejected(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        with patch("builtins.input", return_value="reject"):
            result = engine._prompt_operator("G1")
        assert result.status == "rejected"

    def test_feedback_with_text_returns_feedback(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        with patch("builtins.input", return_value="feedback Please add more detail"):
            result = engine._prompt_operator("G1")
        assert result.status == "feedback"
        assert result.note == "Please add more detail"

    def test_feedback_without_text_reprompts_then_accepts(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        # First call: bare "feedback" → reprompt; second: proper feedback
        with patch("builtins.input", side_effect=["feedback", "feedback Some text"]):
            result = engine._prompt_operator("G1")
        assert result.status == "feedback"
        assert result.note == "Some text"

    def test_unknown_input_reprompts_then_accepts(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        with patch("builtins.input", side_effect=["wat", "approve"]):
            result = engine._prompt_operator("G1")
        assert result.status == "approved"

    def test_eof_returns_rejected(self, tmp_path: Path) -> None:
        engine = GateEngine(auto_approve=False, gates_dir=tmp_path, run_id="t")
        with patch("builtins.input", side_effect=EOFError):
            result = engine._prompt_operator("G1")
        assert result.status == "rejected"
        assert result.note is not None
