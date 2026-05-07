# ADLC Orchestration System

**Agent Development Life Cycle** — a 7-phase framework for building, evaluating, securing, and deploying AI agent systems with full governance, human-in-the-loop approval, and four-pillar enforcement (Responsible AI · Security · Observability · Cost).

---

## Architecture

```
adlc/
├── orchestrator.py          # Master CLI — runs all 7 phases sequentially
├── agents/
│   ├── base.py              # Shared PhaseAgent base class
│   ├── phase01_discovery.py # Requirements elicitation
│   ├── phase02_design.py    # Architecture & design
│   ├── phase03_build.py     # Implementation artefacts
│   ├── phase04_eval_test.py # Evaluation & test strategy
│   ├── phase05_sec_gov.py   # Security & governance review
│   ├── phase06_deploy.py    # Deployment planning
│   └── phase07_optimize.py  # Optimisation & feedback loop
├── gates/
│   └── gate_engine.py       # HITL approval gates G1–G7
├── guardrails/
│   ├── pre_repo_checks.py   # Static analysis, safety, compliance, eval gate
│   └── prompt_safety.py     # Injection / PII / policy scanner
├── prompts/
│   ├── registry.yaml        # Versioned prompt index
│   └── phase01.yaml … phase07.yaml
├── evals/
│   └── promptfoo.yaml       # Promptfoo evaluation configuration
├── config/
│   └── settings.yaml        # All configuration (model, phases, guardrails…)
└── tests/
    ├── conftest.py
    ├── test_phase01.py … test_phase07.py
    ├── test_orchestrator.py
    ├── test_gate_engine.py
    └── test_guardrails.py
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.11 |
| Node.js (optional, for promptfoo) | ≥ 18 |
| `ANTHROPIC_API_KEY` environment variable | required |

---

## Installation

```bash
# 1. Clone / copy the project
cd adlc

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install promptfoo for eval threshold checks
npm install -g promptfoo

# 5. Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-...  # Windows: $env:ANTHROPIC_API_KEY=sk-...
```

---

## Quick Start

### Run the full 7-phase pipeline

```bash
# From the adlc/ directory
python orchestrator.py run --brief "Build a customer support chatbot that answers FAQs and escalates to humans."
```

### Run from a brief file

```bash
python orchestrator.py run --brief ../my_brief.txt
```

### Non-interactive mode (CI / automated)

```bash
python orchestrator.py run --brief brief.txt --skip-gates
```

### Run a single phase independently

```bash
python orchestrator.py run --brief brief.txt --phase phase01
```

### Resume from a checkpoint

```bash
python orchestrator.py run --brief brief.txt --resume outputs/adlc-run-20250101T120000-abc123/checkpoint.json
```

---

## Pipeline Overview

```
Brief ──► [Phase 01: Discovery]  ──► G1 ──►
          [Phase 02: Design]     ──► G2 ──►
          [Phase 03: Build]      ──► G3 ──► [Pre-Repo Checks] ──►
          [Phase 04: Eval/Test]  ──► G4 ──►
          [Phase 05: Sec/Gov]    ──► G5 ──►
          [Phase 06: Deploy]     ──► G6 ──►
          [Phase 07: Optimise]   ──► G7 ──► Run Report (JSON + MD)
```

Each gate (G1–G7) pauses for operator input:
- **approve** — proceed to the next phase
- **reject** — re-run the current phase with your feedback injected
- **skip** — bypass (non-production / CI only)

---

## Pre-Repository Guardianship Checks (after Phase 03)

Four checks must **all** pass before the pipeline continues:

| Check | Tool | Failure action |
|---|---|---|
| Static analysis | `ruff` + `mypy` | Block pipeline |
| Prompt safety | Built-in scanner | Block pipeline |
| Policy compliance | `pip-audit` | Block pipeline |
| Eval threshold | `promptfoo` (≥ 0.85) | Block pipeline |

---

## Four Pillars

Every phase agent annotates its output against four pillars:

| Pillar | Annotation | Enforcement |
|---|---|---|
| Responsible AI | `[RA]` | Bias check, human override, PII redaction |
| Security | `[SEC]` | Secret scan, RBAC, OWASP LLM Top 10 |
| Observability | `[OBS]` | Structured JSON logs, token counts, latency |
| Cost | `[COST]` | Token budget (warn >100k), model-tier selection |

---

## Configuration

All settings live in [`config/settings.yaml`](config/settings.yaml). Key sections:

```yaml
anthropic:
  model: claude-sonnet-4-20250514
  max_tokens: 4096

token_budget:
  warn_threshold: 100_000

guardrails:
  static_analysis:
    enabled: true
  eval_threshold:
    min_score: 0.85

gates:
  timeout_seconds: 300
  max_feedback_cycles: 3
```

Override any value with an environment variable:
```bash
ADLC_ANTHROPIC_MODEL=claude-opus-4-7
```

---

## Prompt Registry

All system prompts are versioned in [`prompts/registry.yaml`](prompts/registry.yaml) and stored as individual `prompts/phase0N.yaml` files. To version them:

```bash
git tag prompts/v1.0.0
```

---

## Running Tests

```bash
# From the adlc/ directory
pytest tests/ -v --cov=. --cov-report=term-missing
```

Test coverage targets:
- Every phase agent: input contracts, output contracts, LLM call (mocked), persistence
- Gate engine: all decision paths
- Guardrails: injection, PII, policy detection; pre-repo check orchestration
- Orchestrator: full run (skip-gates), checkpoint resume, single-phase mode, report writing

---

## Outputs

Each run writes to `outputs/<run-id>/`:

```
outputs/adlc-run-20250101T120000-abc123/
├── checkpoint.json          # Live state — used for --resume
├── adlc_run_report.json     # Structured run report
├── adlc_run_report.md       # Human-readable run report
└── phase01/20250101T120001/output.json
    phase02/…
    …
```

---

## Adding a New Phase

1. Add a Pydantic input/output model in `agents/phaseXX_name.py`
2. Subclass `PhaseAgent`, implement `_prompt_file`, `_build_user_content`, `_parse_response`
3. Add a `prompts/phaseXX.yaml` with `system_prompt`
4. Register it in `prompts/registry.yaml`
5. Add a phase entry in `config/settings.yaml`
6. Wire it into `orchestrator.py` `_invoke_phase`
7. Add tests in `tests/test_phaseXX.py`

---

## Security Notes

- `ANTHROPIC_API_KEY` is read from the environment — **never** stored in config files or committed to git.
- The prompt safety scanner runs at build time (pre-repo checks) and can be called at runtime before any LLM call.
- All outputs are JSON-serialisable and written to disk for audit.

---

## License

Internal use. Contact the ADLC team for licensing information.
