"""
ADLC Gate Engine — Human-in-the-Loop approval flow for governance gates G1–G7.

Each phase triggers its assigned gate before passing artefacts to the next phase.
The operator is presented with a formatted summary and exit-criteria table, then
prompted to enter one of:

  approve          — gate passes; proceed to the next phase
  reject           — gate fails; pipeline is blocked immediately
  feedback <text>  — gate fails; phase is re-run with the supplied feedback

The gate decision is persisted to outputs/gates/<run_id>.json after every call.
Gates are never auto-skipped unless auto_approve=True (CI/CD mode).
"""

from __future__ import annotations

import json
import signal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import structlog
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

log = structlog.get_logger(__name__)
console = Console()


# ── Gate map (module-level so orchestrator can import it) ─────────────────────

GATE_MAP: dict[str, str] = {
    "phase01": "G1",
    "phase02": "G2",
    "phase03": "G3",
    "phase04": "G4",
    "phase05": "G5",
    "phase06": "G6",
    "phase07": "G7",
}


# ── Exit-criteria definitions ─────────────────────────────────────────────────

# Human-readable labels aligned with each gate's deliverables
_GATE_CRITERIA: dict[str, list[str]] = {
    "G1": ["BRD present", "Use-case canvas present", "Risk tier classified", "Agent charter present"],
    "G2": ["Solution architecture present", "Guardrail spec present", "Data flow diagram present", "Prompt specifications present"],
    "G3": ["Agentic workflow present", "Tool integrations present", "CI code repo present"],
    "G4": ["Eval datasets present", "Eval reports present", "Red-team report present", "Hallucination & bias analysis present"],
    "G5": ["Bias scan report present", "PII exposure report present", "Compliance checklist present", "Governance sign-off present"],
    "G6": ["Runbook & incident playbook present", "Incident response plan present", "Training materials present", "Live dashboards present"],
    "G7": ["Drift & quality reports present", "Cost optimization reports present", "Improvement triggers present", "Retirement plan present"],
}

# Artifact dict keys to check for each gate
_GATE_ARTIFACT_KEYS: dict[str, list[str]] = {
    "G1": ["brd", "use_case_canvas", "risk_tier", "agent_charter"],
    "G2": ["solution_architecture", "guardrail_spec", "data_flow_diagram", "prompt_specifications"],
    "G3": ["agentic_workflow", "tool_integrations", "ci_code_repo"],
    "G4": ["eval_datasets", "eval_reports", "red_team_report", "hallucination_bias_analysis"],
    "G5": ["bias_scan_report", "pii_exposure_report", "compliance_checklist", "governance_sign_off"],
    "G6": ["runbook_incident_playbook", "incident_response_plan", "training_materials", "live_dashboards"],
    "G7": ["drift_quality_reports", "cost_optimization_reports", "improvement_triggers", "retirement_plan"],
}


# ── Data contract ─────────────────────────────────────────────────────────────

class GateResult(BaseModel):
    gate_id: str
    status: Literal["approved", "rejected", "feedback"]
    note: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    approver: str  # 'human' or 'auto'

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ── Engine ────────────────────────────────────────────────────────────────────

class GateEngine:
    """
    Manages HITL approval gates G1–G7.

    Parameters
    ----------
    auto_approve : bool
        If True, all gates auto-approve immediately (CI/CD pipelines).
        When False (default), the operator is prompted interactively.
    timeout_seconds : int
        Seconds to wait for operator input before auto-rejecting.
    max_feedback_cycles : int
        Maximum re-runs allowed per phase before the pipeline aborts.
    gates_dir : Path | None
        Directory where gate logs are written. Defaults to outputs/gates/.
    run_id : str
        Run identifier appended to the log filename: <run_id>.json.
    """

    GATE_MAP = GATE_MAP

    def __init__(
        self,
        auto_approve: bool = False,
        timeout_seconds: int = 300,
        max_feedback_cycles: int = 3,
        gates_dir: Path | None = None,
        run_id: str = "local",
    ) -> None:
        self.auto_approve = auto_approve
        self.timeout_seconds = timeout_seconds
        self.max_feedback_cycles = max_feedback_cycles
        self.run_id = run_id
        self.gates_dir = gates_dir or Path("outputs") / "gates"
        self.history: list[GateResult] = []

    # ── Public API ──────────────────────────────────────────────────────────

    def evaluate(self, gate_id: str, phase_output: dict[str, Any]) -> GateResult:
        """
        Present a formatted gate summary and collect the operator's decision.

        Returns a GateResult with status 'approved', 'rejected', or 'feedback'.
        The result is persisted to outputs/gates/<run_id>.json before returning.
        """
        log.info("gate.evaluating", gate_id=gate_id, auto_approve=self.auto_approve)

        if self.auto_approve:
            result = GateResult(
                gate_id=gate_id,
                status="approved",
                note="Auto-approved: auto_approve=True (CI/CD mode).",
                approver="auto",
            )
            self._persist(result)
            console.print(f"[dim]Gate {gate_id}: auto-approved (CI mode).[/dim]")
            log.info("gate.auto_approved", gate_id=gate_id)
            return result

        self._render_gate_panel(gate_id, phase_output)
        result = self._prompt_operator(gate_id)
        self._persist(result)

        log.info(
            "gate.decided",
            gate_id=gate_id,
            status=result.status,
            note=result.note,
            approver=result.approver,
        )
        return result

    def get_history(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.history]

    # ── Rendering ───────────────────────────────────────────────────────────

    def _render_gate_panel(self, gate_id: str, phase_output: dict[str, Any]) -> None:
        console.print()
        console.rule(f"[bold cyan]Governance Gate {gate_id}[/bold cyan]")

        # Summary row
        meta = Table(show_header=False, box=None, padding=(0, 1))
        meta.add_column("Key", style="bold")
        meta.add_column("Value")
        meta.add_row("Gate", gate_id)
        meta.add_row("Phase status", phase_output.get("status", "—"))
        meta.add_row("HITL required", str(phase_output.get("hitl_required", "—")))
        issues = phase_output.get("issues", [])
        meta.add_row("Open issues", str(len(issues)))
        console.print(meta)
        console.print()

        # Exit-criteria table
        self._render_exit_criteria(gate_id, phase_output)

        # Issues list
        if issues:
            console.print("[bold yellow]Issues[/bold yellow]")
            for issue in issues:
                console.print(f"  • {issue}")
            console.print()

        # Recommendations list
        recs = phase_output.get("recommendations", [])
        if recs:
            console.print("[bold blue]Recommendations[/bold blue]")
            for rec in recs:
                console.print(f"  → {rec}")
            console.print()

    def _render_exit_criteria(self, gate_id: str, phase_output: dict[str, Any]) -> None:
        labels = _GATE_CRITERIA.get(gate_id, [])
        artifact_keys = _GATE_ARTIFACT_KEYS.get(gate_id, [])
        artifacts = phase_output.get("artifacts", {})
        status = phase_output.get("status", "")
        issues = phase_output.get("issues", [])

        table = Table(title=f"Exit Criteria — {gate_id}", show_header=True, header_style="bold")
        table.add_column("Criterion")
        table.add_column("Pass / Fail", justify="center")

        # 1. Phase status must be PASS
        status_ok = status == "PASS"
        table.add_row(
            "Phase status = PASS",
            "[green]✓[/green]" if status_ok else f"[red]✗  ({status or 'missing'})[/red]",
        )

        # 2. Per-artifact presence
        for idx, key in enumerate(artifact_keys):
            label = labels[idx] if idx < len(labels) else key
            present = bool(artifacts.get(key))
            table.add_row(
                label,
                "[green]✓[/green]" if present else "[red]✗  missing[/red]",
            )

        # 3. No open issues
        table.add_row(
            "No open issues",
            "[green]✓[/green]" if not issues
            else f"[yellow]⚠  {len(issues)} issue(s)[/yellow]",
        )

        console.print(table)
        console.print()

    # ── Operator prompt ─────────────────────────────────────────────────────

    def _prompt_operator(self, gate_id: str) -> GateResult:
        """
        Block until the operator enters a valid decision, then return GateResult.

        Valid inputs:
          approve          → status='approved'
          reject           → status='rejected'
          feedback <text>  → status='feedback', note=<text>

        On timeout: auto-reject.
        On EOF/KeyboardInterrupt: reject with note.
        Unrecognised input: re-prompt (recursive).
        """
        timed_out: list[bool] = [False]

        def _on_alarm(signum: int, frame: Any) -> None:  # noqa: ARG001
            timed_out[0] = True

        use_alarm = hasattr(signal, "SIGALRM")
        if use_alarm:
            signal.signal(signal.SIGALRM, _on_alarm)
            signal.alarm(self.timeout_seconds)

        console.print(
            f"[bold yellow]Gate {gate_id}[/bold yellow] — Review the output above, then enter:\n"
            "  [green]approve[/green]            — gate passes; proceed to next phase\n"
            "  [red]reject[/red]             — gate fails; pipeline blocked\n"
            "  [cyan]feedback <text>[/cyan]  — re-run phase with your feedback\n"
        )

        try:
            raw = input(f"Gate {gate_id}: [approve / reject / feedback] > ").strip()
        except (KeyboardInterrupt, EOFError):
            if use_alarm:
                signal.alarm(0)
            console.print("\n[red]Gate interrupted. Rejecting.[/red]")
            return GateResult(
                gate_id=gate_id,
                status="rejected",
                note="Operator interrupted (KeyboardInterrupt / EOF).",
                approver="human",
            )

        if use_alarm:
            signal.alarm(0)

        if timed_out[0]:
            console.print(
                f"\n[red]Gate {gate_id} timed out after {self.timeout_seconds}s. "
                "Rejecting.[/red]"
            )
            return GateResult(
                gate_id=gate_id,
                status="rejected",
                note=f"No operator response within {self.timeout_seconds}s.",
                approver="human",
            )

        lower = raw.lower()

        if lower == "approve":
            return GateResult(gate_id=gate_id, status="approved", approver="human")

        if lower == "reject":
            return GateResult(gate_id=gate_id, status="rejected", approver="human")

        if lower.startswith("feedback"):
            note = raw[len("feedback"):].strip()
            if not note:
                console.print(
                    "[yellow]  No feedback text after 'feedback'. "
                    "Example: feedback Add more detail to the BRD.[/yellow]"
                )
                return self._prompt_operator(gate_id)
            return GateResult(gate_id=gate_id, status="feedback", note=note, approver="human")

        console.print(
            f"[red]  Unrecognised input '{raw}'. "
            "Enter approve, reject, or feedback <text>.[/red]"
        )
        return self._prompt_operator(gate_id)

    # ── Persistence ─────────────────────────────────────────────────────────

    def _persist(self, result: GateResult) -> None:
        """Append result to outputs/gates/<run_id>.json (creates file if absent)."""
        self.history.append(result)
        self.gates_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.gates_dir / f"{self.run_id}.json"

        existing: list[dict[str, Any]] = []
        if log_path.exists():
            try:
                existing = json.loads(log_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = []

        existing.append(result.to_dict())
        log_path.write_text(
            json.dumps(existing, indent=2, default=str), encoding="utf-8"
        )
        log.debug("gate.persisted", gate_id=result.gate_id, path=str(log_path))
