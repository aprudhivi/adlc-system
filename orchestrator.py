"""
ADLC Master Orchestrator.

Entry point for the 7-phase Agent Development Life Cycle pipeline.

Usage examples
--------------
  # Full run — interactive HITL at each gate
  python orchestrator.py --input usecase.json

  # Full run — auto-approve all gates (CI/CD mode)
  python orchestrator.py --input usecase.json --auto-approve

  # Run a single phase only
  python orchestrator.py --input usecase.json --phase 01

  # Resume from checkpoint directory
  python orchestrator.py --resume outputs/runs/run-20260507-143200/

  # View run report
  cat outputs/runs/<run_id>/adlc_run_report.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import structlog
import typer
import yaml
from dotenv import load_dotenv

load_dotenv()  # Load .env if present; no-op otherwise
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

# ── Local imports (sys.path set at bottom for CLI invocation) ─────────────────
from agents.phase01_discovery import run_phase01
from agents.phase02_design import run_phase02
from agents.phase03_build import run_phase03
from agents.phase04_eval_test import run_phase04
from agents.phase05_sec_gov import run_phase05
from agents.phase06_deploy import run_phase06
from agents.phase07_optimize import run_phase07
from gates.gate_engine import GATE_MAP, GateEngine, GateResult
from guardrails.pre_repo_checks import GuardianBlockError, GuardianResult, PreRepoGuardian

log = structlog.get_logger(__name__)
console = Console()
app = typer.Typer(
    name="adlc",
    help="ADLC Orchestrator — 7-phase Agent Development Life Cycle pipeline.",
    add_completion=False,
)

# ── Constants ─────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent
SETTINGS_PATH = PROJECT_ROOT / "adlc" / "config" / "settings.yaml"


def _load_settings() -> dict[str, Any]:
    return yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8"))


def _configure_logging(settings: dict[str, Any]) -> None:
    import logging
    obs = settings.get("observability", {})
    level_name = obs.get("log_level", "INFO")
    log_fmt = obs.get("log_format", "console")

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
    ]
    if log_fmt == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level_name, logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
    )


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def _save_checkpoint(run_dir: Path, state: dict[str, Any]) -> None:
    cp = run_dir / "checkpoint.json"
    cp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    log.debug("checkpoint.saved", path=str(cp))


def _load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    return json.loads(checkpoint_path.read_text(encoding="utf-8"))


# ── Report generation ─────────────────────────────────────────────────────────

def _write_run_report(run_dir: Path, state: dict[str, Any]) -> None:
    # JSON
    json_path = run_dir / "adlc_run_report.json"
    json_path.write_text(
        json.dumps(state, indent=2, default=str), encoding="utf-8"
    )

    # Markdown
    md_lines = [
        f"# ADLC Run Report",
        f"",
        f"**Run ID:** `{state['run_id']}`  ",
        f"**Started:** {state['started_at']}  ",
        f"**Completed:** {state.get('completed_at', 'IN PROGRESS')}  ",
        f"**Status:** {state.get('overall_status', 'UNKNOWN')}  ",
        f"",
        f"## Phases",
        f"",
    ]
    for ph in state.get("phases_completed", []):
        md_lines.append(f"- ✅ {ph}")
    for ph in state.get("phases_failed", []):
        md_lines.append(f"- ❌ {ph}")

    md_lines += [
        f"",
        f"## Gate Decisions",
        f"",
        f"| Gate | Status | Note |",
        f"|------|--------|------|",
    ]
    for g in state.get("gate_history", []):
        md_lines.append(
            f"| {g['gate_id']} | {g['status']} | {(g.get('note') or '')[:80]} |"
        )

    md_lines += [
        f"",
        f"## Guardrail Outcomes",
        f"",
    ]
    for c in state.get("guardrail_outcomes", []):
        icon = "✅" if c["passed"] else "❌"
        md_lines.append(f"- {icon} **{c['name']}**: {c['details']}")

    md_lines += [
        f"",
        f"## Token & Cost Summary",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total tokens | {state.get('total_tokens', 0):,} |",
        f"| Total cost (est.) | ${state.get('total_cost_usd', 0):.4f} |",
    ]

    md_path = run_dir / "adlc_run_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    log.info("report.written", json=str(json_path), md=str(md_path))


# ── Phase runner ──────────────────────────────────────────────────────────────

class Orchestrator:
    """Runs the 7-phase ADLC pipeline with HITL gates and guardianship checks."""

    # Maps phase_id → (runner_fn, arg_keys_from_state)
    PHASE_RUNNERS: dict[str, Any] = {
        "phase01": (run_phase01, ["use_case_brief"]),
        "phase02": (run_phase02, ["phase01"]),
        "phase03": (run_phase03, ["phase01", "phase02"]),
        "phase04": (run_phase04, ["phase01", "phase02", "phase03"]),
        "phase05": (run_phase05, ["phase01", "phase02", "phase03", "phase04"]),
        "phase06": (run_phase06, ["phase01", "phase02", "phase03", "phase05"]),
        "phase07": (run_phase07, ["ALL", "run_metadata"]),
    }

    def __init__(
        self,
        settings: dict[str, Any],
        auto_approve: bool = False,
        single_phase: str | None = None,
    ) -> None:
        self.settings = settings
        self.auto_approve = auto_approve
        self.single_phase = single_phase

        gates_cfg = settings.get("gates", {})
        self._gates_cfg = gates_cfg
        self._auto_approve = auto_approve
        # GateEngine is (re-)created in run() once run_id and run_dir are known.
        self.gate_engine: GateEngine | None = None

    def run(
        self,
        use_case_brief: str,
        run_id: str,
        run_dir: Path,
        checkpoint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Build gate engine now that run_id and run_dir are known.
        gates_dir = run_dir / "gates"
        self.gate_engine = GateEngine(
            auto_approve=self._auto_approve,
            timeout_seconds=self._gates_cfg.get("timeout_seconds", 300),
            max_feedback_cycles=self._gates_cfg.get("max_feedback_cycles", 3),
            gates_dir=gates_dir,
            run_id=run_id,
        )

        state: dict[str, Any] = checkpoint or {
            "run_id": run_id,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "use_case_brief": use_case_brief,
            "phases_completed": [],
            "phases_failed": [],
            "gate_history": [],
            "guardrail_outcomes": [],
            "total_tokens": 0,
            "overall_status": "IN_PROGRESS",
        }

        phases = self.settings.get("phases", [])
        if self.single_phase:
            phases = [p for p in phases if p["id"] == self.single_phase]
            if not phases:
                console.print(f"[red]Unknown phase: {self.single_phase}[/red]")
                raise SystemExit(1)

        for phase_cfg in phases:
            phase_id = phase_cfg["id"]

            if phase_id in state["phases_completed"]:
                console.print(f"[dim]Skipping {phase_id} (already completed)[/dim]")
                continue

            success = self._run_phase_with_gates(
                phase_id=phase_id,
                phase_cfg=phase_cfg,
                state=state,
                run_dir=run_dir,
                run_id=run_id,
            )
            if not success:
                state["overall_status"] = "FAILED"
                state["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
                _write_run_report(run_dir, state)
                return state

            # Pre-repo checks after Phase 03
            if phase_id == "phase03" and phase_cfg.get("guardrails_required"):
                guardian_passed = self._run_guardrails(state, run_dir)
                if not guardian_passed:
                    console.print(
                        "[bold red]Pre-repo guardianship checks FAILED. "
                        "Pipeline blocked.[/bold red]"
                    )
                    state["overall_status"] = "FAILED"
                    state["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
                    _write_run_report(run_dir, state)
                    return state

            _save_checkpoint(run_dir, state)

        state["overall_status"] = "SUCCESS"
        state["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
        state["gate_history"] = self.gate_engine.get_history()
        _save_checkpoint(run_dir, state)
        _write_run_report(run_dir, state)
        return state

    # ── Phase execution loop ──────────────────────────────────────────────────

    def _run_phase_with_gates(
        self,
        phase_id: str,
        phase_cfg: dict[str, Any],
        state: dict[str, Any],
        run_dir: Path,
        run_id: str,
    ) -> bool:
        assert self.gate_engine is not None  # created in run()
        max_feedback_cycles = self.gate_engine.max_feedback_cycles
        gate_id = GATE_MAP.get(phase_id, f"G?({phase_id})")
        feedback = ""

        # cycle 1 = initial run; cycles 2..max_feedback_cycles+1 = feedback re-runs
        for cycle in range(1, max_feedback_cycles + 2):
            console.print()
            console.rule(
                f"[bold blue]Phase {phase_id} — {phase_cfg['name']} "
                f"(cycle {cycle})[/bold blue]"
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
            ) as progress:
                task = progress.add_task(f"Running {phase_id}…", total=None)
                try:
                    output = self._invoke_phase(
                        phase_id=phase_id,
                        state=state,
                        feedback=feedback,
                        run_id=run_id,
                    )
                except Exception as exc:
                    log.error("phase.error", phase=phase_id, error=str(exc))
                    console.print(f"[red]Phase {phase_id} raised: {exc}[/red]")
                    state["phases_failed"].append(phase_id)
                    return False
                finally:
                    progress.remove_task(task)

            # Accumulate token usage
            meta = output.get("_meta", {})
            state["total_tokens"] = state.get("total_tokens", 0) + meta.get(
                "total_tokens", 0
            )
            state[phase_id] = output

            # Gate evaluation — evaluate(gate_id, phase_output) persists internally
            gate_result: GateResult = self.gate_engine.evaluate(
                gate_id=gate_id,
                phase_output=output,
            )
            state["gate_history"] = self.gate_engine.get_history()

            if gate_result.status == "approved":
                state["phases_completed"].append(phase_id)
                console.print(
                    f"[green]Gate {gate_id}: APPROVED "
                    f"(by {gate_result.approver})[/green]"
                )
                return True

            if gate_result.status == "rejected":
                console.print(
                    f"[red]Gate {gate_id}: REJECTED — pipeline blocked.[/red]"
                )
                if gate_result.note:
                    console.print(f"  [dim]{gate_result.note}[/dim]")
                state["phases_failed"].append(phase_id)
                return False

            # status == "feedback": re-run phase with operator's note
            feedback = gate_result.note or ""
            if cycle > max_feedback_cycles:
                console.print(
                    f"[red]Gate {gate_id}: max feedback cycles "
                    f"({max_feedback_cycles}) reached for {phase_id}. "
                    "Aborting.[/red]"
                )
                state["phases_failed"].append(phase_id)
                return False

            console.print(
                f"[yellow]Gate {gate_id}: feedback received — "
                f"re-running phase (cycle {cycle + 1}).[/yellow]"
            )
            if feedback:
                console.print(f"  [dim]Feedback: {feedback}[/dim]")

        return False  # unreachable; satisfies type checker

    def _invoke_phase(
        self,
        phase_id: str,
        state: dict[str, Any],
        feedback: str,
        run_id: str,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "project_root": PROJECT_ROOT,
            "feedback": feedback,
            "run_id": run_id,
        }

        if phase_id == "phase01":
            kwargs["use_case_brief"] = state["use_case_brief"]
            return run_phase01(**kwargs)

        elif phase_id == "phase02":
            kwargs["requirements"] = state.get("phase01")
            return run_phase02(**kwargs)

        elif phase_id == "phase03":
            kwargs["requirements"] = state.get("phase01")
            kwargs["design"] = state.get("phase02")
            return run_phase03(**kwargs)

        elif phase_id == "phase04":
            kwargs["requirements"] = state.get("phase01")
            kwargs["design"] = state.get("phase02")
            kwargs["build"] = state.get("phase03")
            return run_phase04(**kwargs)

        elif phase_id == "phase05":
            kwargs["requirements"] = state.get("phase01")
            kwargs["design"] = state.get("phase02")
            kwargs["build"] = state.get("phase03")
            kwargs["eval_results"] = state.get("phase04")
            return run_phase05(**kwargs)

        elif phase_id == "phase06":
            kwargs["requirements"] = state.get("phase01")
            kwargs["design"] = state.get("phase02")
            kwargs["build"] = state.get("phase03")
            kwargs["security"] = state.get("phase05")
            return run_phase06(**kwargs)

        elif phase_id == "phase07":
            all_outputs = {
                k: state[k]
                for k in [
                    "phase01", "phase02", "phase03",
                    "phase04", "phase05", "phase06",
                ]
                if k in state
            }
            run_metadata = {
                "run_id": run_id,
                "total_tokens": state.get("total_tokens", 0),
                "phases_completed": state.get("phases_completed", []),
                "gate_history": state.get("gate_history", []),
                "guardrail_outcomes": state.get("guardrail_outcomes", []),
            }
            kwargs["all_phase_outputs"] = all_outputs
            kwargs["run_metadata"] = run_metadata
            return run_phase07(**kwargs)

        raise ValueError(f"Unknown phase: {phase_id}")

    # ── Guardrails ────────────────────────────────────────────────────────────

    def _run_guardrails(
        self, state: dict[str, Any], run_dir: Path
    ) -> bool:
        console.print()
        console.rule("[bold magenta]Pre-Repository Guardianship Checks[/bold magenta]")

        run_id: str = state.get("run_id", "local")
        guardianship_dir = run_dir / "guardianship"

        guardian = PreRepoGuardian(
            project_root=PROJECT_ROOT,
            settings=self.settings,
            run_id=run_id,
            guardianship_dir=guardianship_dir,
        )

        result: GuardianResult
        try:
            result = guardian.run_all(project_path=str(PROJECT_ROOT / "adlc"))
        except GuardianBlockError as exc:
            result = exc.result

        table = Table(title="Guardianship Results", show_header=True)
        table.add_column("Check", style="bold")
        table.add_column("Status", justify="center")
        table.add_column("Details")

        for check in result.checks:
            status = "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]"
            table.add_row(check.name, status, check.details[:100])
            state["guardrail_outcomes"].append(check.to_dict())

        console.print(table)

        if not result.passed:
            console.print()
            console.print(
                Panel(
                    result.blocking_summary,
                    title="[bold red]Guardianship Blocked[/bold red]",
                    border_style="red",
                )
            )
            for check in result.failed_checks:
                if check.remediation:
                    console.print(
                        Panel(
                            check.remediation,
                            title=f"[red]Remediation: {check.name}[/red]",
                            border_style="red",
                            expand=False,
                        )
                    )
            if result.report_path:
                console.print(
                    f"[dim]Full report: {result.report_path}[/dim]"
                )

        return result.passed


# ── CLI helpers ───────────────────────────────────────────────────────────────

def _normalise_phase(value: str) -> str:
    """Accept '01', '1', 'phase01', 'phase1' — always returns 'phase01' form."""
    v = value.strip().lower()
    if v.startswith("phase"):
        digits = v[len("phase"):]
    else:
        digits = v
    if not digits.isdigit():
        raise typer.BadParameter(
            f"Phase must be a number 1–7 or 'phase01'–'phase07', got: '{value}'"
        )
    return f"phase{int(digits):02d}"


def _resolve_resume(resume_path: str) -> tuple[dict[str, Any], Path]:
    """
    Accept either a run directory or an explicit checkpoint.json path.
    Returns (checkpoint_dict, run_dir).
    """
    p = Path(resume_path)
    if p.is_dir():
        checkpoint_file = p / "checkpoint.json"
        run_dir = p
    else:
        checkpoint_file = p
        run_dir = p.parent
    if not checkpoint_file.exists():
        raise typer.BadParameter(
            f"No checkpoint.json found at {checkpoint_file}"
        )
    data = _load_checkpoint(checkpoint_file)
    return data, run_dir


# ── CLI entry point ───────────────────────────────────────────────────────────

@app.command()
def cmd_run(
    brief: Optional[str] = typer.Option(
        None, "--input", "-i",
        help="Path to use-case brief (.txt or .json) or inline text. "
             "Required unless --resume is given.",
    ),
    phase: Optional[str] = typer.Option(
        None, "--phase", "-p",
        help="Run a single phase only — pass the phase number: 01..07.",
    ),
    resume: Optional[str] = typer.Option(
        None, "--resume", "-r",
        help="Path to a previous run directory (contains checkpoint.json) to resume.",
    ),
    auto_approve: bool = typer.Option(
        False, "--auto-approve",
        help="Auto-approve all gates without prompting (CI/CD mode).",
    ),
    run_id: Optional[str] = typer.Option(
        None, "--run-id",
        help="Custom run ID. Defaults to run-YYYYMMDD-HHMMSS.",
    ),
) -> None:
    """Run the ADLC 7-phase Agent Development Life Cycle pipeline."""
    settings = _load_settings()
    _configure_logging(settings)

    # ── Normalise phase argument ───────────────────────────────────────────
    normalised_phase: str | None = None
    if phase is not None:
        normalised_phase = _normalise_phase(phase)

    # ── Resume or fresh start ──────────────────────────────────────────────
    checkpoint: dict[str, Any] | None = None
    run_dir: Path

    if resume:
        if brief is not None:
            console.print(
                "[yellow]--input is ignored when --resume is provided.[/yellow]"
            )
        checkpoint, run_dir = _resolve_resume(resume)
        resolved_run_id: str = checkpoint.get("run_id", run_id or f"run-{time.strftime('%Y%m%d-%H%M%S')}")
        console.print(
            f"[cyan]Resuming run [bold]{resolved_run_id}[/bold] "
            f"from {run_dir / 'checkpoint.json'}[/cyan]"
        )
        use_case_brief: str = checkpoint.get("use_case_brief", "")
    else:
        if brief is None:
            raise typer.BadParameter(
                "--input is required when not using --resume.",
                param_hint="'--input'",
            )
        brief_path = Path(brief)
        use_case_brief = (
            brief_path.read_text(encoding="utf-8")
            if brief_path.exists()
            else brief
        )
        resolved_run_id = run_id or f"run-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir = PROJECT_ROOT / "adlc" / "outputs" / "runs" / resolved_run_id

    run_dir.mkdir(parents=True, exist_ok=True)

    # ── Banner ─────────────────────────────────────────────────────────────
    console.print(
        Panel(
            f"[bold]ADLC Orchestrator[/bold]\n"
            f"Run ID   : {resolved_run_id}\n"
            f"Output   : {run_dir}\n"
            f"Phase    : {normalised_phase or 'ALL (01 → 07)'}\n"
            f"Gates    : {'auto-approve (CI)' if auto_approve else 'interactive HITL'}\n"
            f"Resuming : {'yes' if resume else 'no'}",
            border_style="blue",
        )
    )

    log.info(
        "orchestrator.start",
        run_id=resolved_run_id,
        phase=normalised_phase,
        auto_approve=auto_approve,
        resuming=bool(resume),
    )

    # ── Run ────────────────────────────────────────────────────────────────
    orchestrator = Orchestrator(
        settings=settings,
        auto_approve=auto_approve,
        single_phase=normalised_phase,
    )

    state = orchestrator.run(
        use_case_brief=use_case_brief,
        run_id=resolved_run_id,
        run_dir=run_dir,
        checkpoint=checkpoint,
    )

    # ── Final summary ──────────────────────────────────────────────────────
    status = state.get("overall_status", "UNKNOWN")
    color = "green" if status == "SUCCESS" else "red"
    report_path = run_dir / "adlc_run_report.md"

    console.print()
    console.print(
        Panel(
            f"[bold {color}]Run {status}[/bold {color}]\n"
            f"Phases completed : {', '.join(state.get('phases_completed', [])) or '—'}\n"
            f"Total tokens     : {state.get('total_tokens', 0):,}\n"
            f"Report           : {report_path}",
            border_style=color,
        )
    )

    raise SystemExit(0 if status == "SUCCESS" else 1)


if __name__ == "__main__":
    # Ensure imports resolve when invoked directly from adlc/
    sys.path.insert(0, str(Path(__file__).parent))
    app()
