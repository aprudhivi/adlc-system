"""
ADLC Agent Base Class.

Shared infrastructure used by all 7 phase agents:
  - Prompt loading from YAML registry
  - Anthropic SDK call with retry, token tracking, and latency logging
  - Output persistence to outputs/<phase>/<timestamp>/
  - Four-pillar logging annotations
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TypeVar

import anthropic
import structlog
import yaml
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = structlog.get_logger(__name__)

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)

TOKEN_WARN_THRESHOLD = 100_000


def _load_settings(settings_path: Path) -> dict[str, Any]:
    with settings_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_prompt(prompt_file: Path) -> str:
    data = yaml.safe_load(prompt_file.read_text(encoding="utf-8"))
    return str(data.get("system_prompt", ""))


class PhaseAgent(ABC):
    """
    Abstract base for all ADLC phase agents.

    Subclasses must implement:
      - phase_id  (class attribute, e.g. "phase01")
      - InputModel / OutputModel  (Pydantic models)
      - _build_user_content(input_data) → str
      - _parse_response(raw_text) → dict[str, Any]
    """

    phase_id: str = ""

    def __init__(
        self,
        project_root: Path,
        feedback: str = "",
        run_id: str = "local",
    ) -> None:
        self.project_root = project_root
        self.feedback = feedback
        self.run_id = run_id

        settings_path = project_root / "adlc" / "config" / "settings.yaml"
        self.settings = _load_settings(settings_path)

        ant_cfg = self.settings.get("anthropic", {})
        self.model: str = ant_cfg.get("model", "claude-sonnet-4-20250514")
        self.max_tokens: int = int(ant_cfg.get("max_tokens", 4096))

        prompt_path = project_root / "adlc" / self._prompt_file()
        self.system_prompt = _load_prompt(prompt_path)
        if self.feedback:
            self.system_prompt += f"\n\n## Operator Feedback (re-run)\n{self.feedback}"

        self.client = anthropic.Anthropic()
        self._cumulative_tokens: int = 0

        log.info(
            "agent.init",
            phase=self.phase_id,
            model=self.model,
            run_id=self.run_id,
        )

    # ── Abstract interface ──────────────────────────────────────────────────

    @abstractmethod
    def _prompt_file(self) -> str:
        """Return relative path to the phase's YAML prompt, e.g. 'prompts/phase01.yaml'."""

    @abstractmethod
    def _build_user_content(self, input_data: BaseModel) -> str:
        """Serialise the typed input into the LLM user message."""

    @abstractmethod
    def _parse_response(self, raw_text: str) -> dict[str, Any]:
        """Extract and validate the structured output from the LLM response."""

    # ── Public run method ───────────────────────────────────────────────────

    def run(self, input_data: BaseModel) -> dict[str, Any]:
        """
        Execute the phase:
          1. Build user content
          2. Call Claude with retry
          3. Parse response
          4. Persist output
          5. Return typed output dict
        """
        user_content = self._build_user_content(input_data)
        raw_text, usage = self._call_llm(user_content)
        output = self._parse_response(raw_text)
        output["_meta"] = {
            "phase": self.phase_id,
            "run_id": self.run_id,
            "model": self.model,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        }
        self._persist_output(output)
        return output

    # ── LLM call with retry ─────────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type(
            (anthropic.RateLimitError, anthropic.APIStatusError)
        ),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _call_llm(self, user_content: str) -> tuple[str, dict[str, int]]:
        t0 = time.perf_counter()
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_content}],
            )
        except anthropic.BadRequestError as exc:
            log.error("agent.llm_bad_request", phase=self.phase_id, error=str(exc))
            raise

        latency_ms = (time.perf_counter() - t0) * 1000
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        }
        self._cumulative_tokens += usage["total_tokens"]

        log.info(
            "agent.llm_call",
            phase=self.phase_id,
            model=self.model,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            latency_ms=round(latency_ms, 1),
            cumulative_tokens=self._cumulative_tokens,
            # Four-pillar annotations
            pillar_cost=True,
            pillar_obs=True,
        )

        if self._cumulative_tokens > TOKEN_WARN_THRESHOLD:
            log.warning(
                "agent.token_budget_warning",
                phase=self.phase_id,
                cumulative_tokens=self._cumulative_tokens,
                threshold=TOKEN_WARN_THRESHOLD,
            )

        raw_text = response.content[0].text if response.content else ""
        return raw_text, usage

    # ── Output persistence ──────────────────────────────────────────────────

    def _persist_output(self, output: dict[str, Any]) -> Path:
        timestamp = time.strftime("%Y%m%dT%H%M%S")
        out_dir = (
            self.project_root / "adlc" / "outputs" / self.phase_id / timestamp
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "output.json"
        out_file.write_text(
            json.dumps(output, indent=2, default=str), encoding="utf-8"
        )
        log.info("agent.output_saved", phase=self.phase_id, path=str(out_file))
        return out_file

    # ── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        """
        Extract the first JSON object from an LLM response that may contain
        markdown fences, prose, or extra whitespace.
        """
        import re

        # Strip markdown fences
        fenced = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
        if fenced:
            text = fenced.group(1)

        # Find outermost { … }
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1:
            text = text[brace_start : brace_end + 1]

        return json.loads(text)
