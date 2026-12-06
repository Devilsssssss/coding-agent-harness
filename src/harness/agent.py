"""Minimalist transparent ReAct Coding Agent powered by HarnessConfig."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import HarnessConfig
from .context import ContextManager, compute_prefix_reuse_ratio
from .guards import GuardSuite
from .llm import CostLedger, LLMProvider
from .sandbox import Sandbox
from .tools import TOOL_SCHEMAS, ToolExecutor

DEFAULT_SYSTEM_PROMPT = """You are a precise software engineering agent working inside a sandboxed workspace.
You have 5 tools: bash, read_file, edit_file, write_file, finish.
Rules:
1. First inspect workspace files and run tests to understand the failure.
2. Read the relevant source files directly and make minimal, targeted edits using edit_file.
3. Always verify your fix by running the test suite (e.g. `pytest`) after editing, checking all requirements and edge cases.
4. As soon as all tests pass and edge cases are verified, IMMEDIATELY call `finish(summary=...)` instead of running redundant checks."""


@dataclass
class AgentResult:
    task_id: str
    config_name: str
    finished: bool
    final_answer: str
    turns: int
    ledger: CostLedger
    compactions: int
    guard_interventions: list[dict[str, Any]] = field(default_factory=list)
    offloaded_chars: int = 0
    stop_reason: str = "completed"
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "config_name": self.config_name,
            "finished": self.finished,
            "stop_reason": self.stop_reason,
            "turns": self.turns,
            "compactions": self.compactions,
            "guard_interventions": len(self.guard_interventions),
            "guard_details": self.guard_interventions,
            "offloaded_chars": self.offloaded_chars,
            **self.ledger.to_dict(),
        }


class CodingAgent:
    """Pure Python ReAct loop with exact prefix-reuse accounting and ablatable Harness modules."""

    def __init__(
        self,
        llm: LLMProvider,
        sandbox: Sandbox,
        config: HarnessConfig | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.sandbox = sandbox
        self.config = config or HarnessConfig.v2_full_harness()
        self.system_prompt = system_prompt

    def run(
        self,
        task_prompt: str,
        task_id: str = "task",
        trajectory_path: Path | None = None,
        cancel_event: Any | None = None,
        on_step: Any | None = None,
    ) -> AgentResult:
        tools = ToolExecutor(
            self.sandbox,
            command_timeout_s=self.config.command_timeout_s,
            observation_pack=self.config.observation_pack,
            max_inline_obs_chars=self.config.max_inline_obs_chars,
        )
        ctx_mgr = ContextManager(self.config)
        guards = GuardSuite(config=self.config, sandbox=self.sandbox)
        guards.on_start()

        if trajectory_path is not None:
            trajectory_path.parent.mkdir(parents=True, exist_ok=True)
            trajectory_path.write_text("", encoding="utf-8")

        def _append_step(rec: dict[str, Any]) -> None:
            trajectory.append(rec)
            if trajectory_path is not None:
                with trajectory_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if on_step is not None:
                try:
                    on_step(rec, ledger, guards, ctx_mgr, total_offloaded)
                except Exception:
                    pass

        ledger = CostLedger()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        prev_sent_messages: list[dict[str, Any]] = []
        trajectory: list[dict[str, Any]] = []
        total_offloaded = 0
        final_answer = ""
        stop_reason = "max_turns"
        finished = False
        turn = 0

        for turn in range(1, self.config.max_turns + 1):
            if cancel_event is not None and cancel_event.is_set():
                stop_reason = "cancelled"
                break

            messages = ctx_mgr.apply(messages, turn=turn, llm=self.llm, ledger=ledger)
            prefix_reuse = compute_prefix_reuse_ratio(prev_sent_messages, messages)
            prev_sent_messages = list(messages)

            resp = self.llm.chat(
                messages,
                tools=TOOL_SCHEMAS,
                model=self.config.model,
                temperature=self.config.temperature,
                turn=turn,
                prefix_reuse_ratio=prefix_reuse,
            )
            ledger.add(resp.usage)
            messages.append(resp.raw_assistant_message)

            step_record: dict[str, Any] = {
                "turn": turn,
                "prefix_reuse_ratio": round(prefix_reuse, 4),
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "cached_tokens": resp.usage.cached_tokens,
                "assistant_content": resp.content[:500],
                "tool_calls": [],
            }

            if not resp.tool_calls:
                verify_msg = guards.check_finish(turn=turn)
                if verify_msg:
                    messages.append({"role": "user", "content": verify_msg})
                    step_record["guard_intervention"] = verify_msg
                    _append_step(step_record)
                    continue
                final_answer = resp.content
                finished = True
                stop_reason = "completed"
                _append_step(step_record)
                break

            guard_feedbacks: list[str] = []
            accepted_finish = False
            for tc in resp.tool_calls:
                if cancel_event is not None and cancel_event.is_set():
                    stop_reason = "cancelled"
                    break
                if tc.name == "finish":
                    verify_msg = guards.check_finish(turn=turn)
                    if verify_msg:
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": verify_msg})
                        step_record["tool_calls"].append({"name": "finish", "is_error": True, "exit_code": None, "offloaded_chars": 0})
                        step_record["guard_intervention"] = verify_msg
                    else:
                        final_answer = str(tc.arguments.get("summary") or resp.content or "Done")
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": "OK: task completed."})
                        step_record["tool_calls"].append({"name": "finish", "is_error": False, "exit_code": 0, "offloaded_chars": 0})
                        finished = True
                        stop_reason = "completed"
                        accepted_finish = True
                    continue

                outcome = tools.execute(tc.name, tc.arguments)
                total_offloaded += outcome.offloaded_chars
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": outcome.output,
                    }
                )
                step_record["tool_calls"].append(
                    {
                        "name": tc.name,
                        "is_error": outcome.is_error,
                        "exit_code": outcome.exit_code,
                        "offloaded_chars": outcome.offloaded_chars,
                    }
                )
                fb = guards.on_tool_result(turn, tc.name, tc.arguments, outcome)
                if fb:
                    guard_feedbacks.append(fb)

            if guard_feedbacks:
                combined_fb = "\n".join(guard_feedbacks)
                messages.append({"role": "user", "content": combined_fb})
                step_record["guard_intervention"] = combined_fb

            _append_step(step_record)
            if accepted_finish or stop_reason == "cancelled":
                break

        result = AgentResult(
            task_id=task_id,
            config_name=self.config.name,
            finished=finished,
            final_answer=final_answer,
            turns=turn,
            ledger=ledger,
            compactions=len(ctx_mgr.events),
            guard_interventions=[
                {"turn": g.turn, "guard": g.guard, "reason": g.reason}
                for g in guards.interventions
            ],
            offloaded_chars=total_offloaded,
            stop_reason=stop_reason,
            trajectory=trajectory,
        )

        return result
