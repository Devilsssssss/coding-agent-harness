"""Offline unit tests verifying every architectural invariant of coding-agent-harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from harness.agent import CodingAgent
from harness.config import HarnessConfig
from harness.context import (
    ContextManager,
    compute_prefix_reuse_ratio,
    group_atomic_blocks,
)
from harness.guards import GuardSuite
from harness.llm import CostLedger, LLMResponse, ToolCall, TurnUsage
from harness.sandbox import LocalSandbox
from harness.tools import ToolExecOutcome, ToolExecutor


def test_local_sandbox_cwd_snapshot_rollback_and_isolation(tmp_path: Path) -> None:
    sb = LocalSandbox(tmp_path)
    try:
        sb.write_file("pkg/app.py", "def add(a, b):\n    return a + b\n")
        assert sb.snapshot("initial")

        r = sb.run("cd pkg")
        assert r.exit_code == 0
        assert Path(sb.cwd).name == "pkg"
        assert "return a + b" in sb.read_file("app.py")

        with pytest.raises(PermissionError):
            sb.read_file("../../outside.txt")

        sb.write_file("app.py", "BROKEN SYNTAX ((((")
        assert sb.rollback("initial")
        assert "return a + b" in sb.read_file("app.py")
    finally:
        sb.close()


def test_observation_pack_offloads_large_logs_and_extracts_errors(tmp_path: Path) -> None:
    sb = LocalSandbox(tmp_path)
    try:
        tools = ToolExecutor(sb, observation_pack=True, max_inline_obs_chars=400)
        noisy_lines = [f"INFO step {i}: processing item {i}" for i in range(120)]
        noisy_lines[60] = "AssertionError: expected 42 but got 41 in billing.py:88"
        sb.write_file("big.log", "\n".join(noisy_lines))

        out = tools.execute("read_file", {"path": "big.log"})
        assert not out.is_error
        assert out.offloaded_chars > 0
        assert "ObservationPack Voucher" in out.output
        assert "AssertionError: expected 42" in out.output
        assert "INFO step 119" in sb.read_file(".harness_logs/obs_0001_read.txt")
    finally:
        sb.close()


def test_atomic_blocks_never_split_tool_call_pairs() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for i in range(8):
        msgs.append(
            {
                "role": "assistant",
                "content": f"step {i}",
                "tool_calls": [
                    {"id": f"tc_{i}", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": "x" * 600})

    blocks = group_atomic_blocks(msgs[2:])
    assert len(blocks) == 8
    cfg = HarnessConfig.v1_prefix_opt(context_budget_tokens=600, compaction_watermark=0.5, keep_recent_turns=2)
    cm = ContextManager(cfg)
    compacted = cm.apply(msgs, turn=8)
    assert len(cm.events) == 1
    for idx, m in enumerate(compacted):
        if m["role"] == "tool":
            assert idx > 0 and compacted[idx - 1]["role"] in ("assistant", "tool")


def test_fair_same_watermark_v0_vs_v1_prefix_reuse() -> None:
    """Both V0 and V1 must stay untouched below watermark, and V1 must beat V0 above watermark."""
    def simulate(cfg: HarnessConfig, turns: int) -> tuple[float, int]:
        cm = ContextManager(cfg)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "system prompt " * 20},
            {"role": "user", "content": "fix the bug in app.py"},
        ]
        prev: list[dict[str, Any]] = []
        ratios: list[float] = []
        for t in range(1, turns + 1):
            msgs = cm.apply(msgs, turn=t)
            if prev:
                ratios.append(compute_prefix_reuse_ratio(prev, msgs))
            prev = list(msgs)
            msgs.append(
                {
                    "role": "assistant",
                    "content": f"turn {t}",
                    "tool_calls": [
                        {"id": f"c{t}", "type": "function", "function": {"name": "bash", "arguments": f'{{"command":"echo {t}"}}'}}
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"c{t}", "content": f"out {t} " * 80})
        return sum(ratios) / len(ratios), len(cm.events)

    # Below watermark (short task, 4 turns, 16k budget): BOTH must have 0 compactions (no strawman!)
    _, v0_short_ev = simulate(HarnessConfig.v0_naive(context_budget_tokens=16_000), turns=4)
    _, v1_short_ev = simulate(HarnessConfig.v1_prefix_opt(context_budget_tokens=16_000), turns=4)
    assert v0_short_ev == 0 and v1_short_ev == 0

    # Above exact same watermark (long horizon, 24 turns, 2400 budget): V1 >> V0 on prefix reuse
    v0_reuse, v0_ev = simulate(HarnessConfig.v0_naive(context_budget_tokens=2400, compaction_watermark=0.75, keep_recent_turns=2), turns=24)
    v1_reuse, v1_ev = simulate(HarnessConfig.v1_prefix_opt(context_budget_tokens=2400, compaction_watermark=0.75, keep_recent_turns=2), turns=24)
    assert v0_ev > v1_ev
    assert v1_reuse > v0_reuse + 0.25, f"Expected V1 ({v1_reuse:.2f}) >> V0 ({v0_reuse:.2f})"


def test_guards_regression_rollback_and_clustered_loop(tmp_path: Path) -> None:
    sb = LocalSandbox(tmp_path)
    try:
        sb.write_file("calc.py", "def f(): return 1\n")
        cfg = HarnessConfig.v2_full_harness(loop_repeat_threshold=3)
        guards = GuardSuite(config=cfg, sandbox=sb)
        guards.on_start()

        # Passing suite creates last_green snapshot (3 passed)
        guards.on_tool_result(
            1,
            "bash",
            {"command": "pytest"},
            ToolExecOutcome(output="[exit_code=0] 3 passed in 0.1s", is_error=False, ran_command="pytest", exit_code=0),
        )

        # Bad edit breaks tests (1 passed, 2 failed) -> RollbackGuard restores last_green!
        sb.write_file("calc.py", "def f(): return 999\n")
        fb_reg = guards.on_tool_result(
            2,
            "bash",
            {"command": "pytest"},
            ToolExecOutcome(output="[exit_code=1] 1 passed, 2 failed", is_error=True, ran_command="pytest", exit_code=1),
        )
        assert fb_reg is not None and "ROLLBACK GUARD" in fb_reg
        assert sb.read_file("calc.py") == "def f(): return 1\n"

        # Clustered LoopGuard: 3 DIFFERENT commands hitting same TypeError cluster
        fb_loop = None
        for idx, cmd in enumerate(["python a.py", "python b.py", "python c.py"], start=3):
            fb_loop = guards.on_tool_result(
                idx,
                "bash",
                {"command": cmd},
                ToolExecOutcome(output="[exit_code=1] TypeError: unsupported operand", is_error=True, ran_command=cmd, exit_code=1),
            )
        assert fb_loop is not None and "LOOP GUARD" in fb_loop
    finally:
        sb.close()


class _ScriptedMockLLM:
    def __init__(self, responses: list[tuple[str, list[ToolCall]]]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self.models_called: list[str] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        turn: int = 0,
        prefix_reuse_ratio: float = 0.0,
    ) -> LLMResponse:
        self.models_called.append(model or "mock")
        if tools is None:
            # Reducer model call
            return LLMResponse(
                content="- Modified math_util.py\n- Tests pending",
                tool_calls=[],
                usage=TurnUsage(turn=turn, model=model or "reducer", prompt_tokens=100, completion_tokens=20, cost_usd=0.00005),
                raw_assistant_message={"role": "assistant", "content": "- Modified math_util.py"},
            )
        content, tcs = self._responses[self._idx]
        self._idx += 1
        raw_tcs = [
            {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.raw_arguments or "{}"}}
            for tc in tcs
        ]
        raw_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if raw_tcs:
            raw_msg["tool_calls"] = raw_tcs
        return LLMResponse(
            content=content,
            tool_calls=tcs,
            usage=TurnUsage(
                turn=turn,
                model=model or "mock",
                prompt_tokens=500,
                completion_tokens=80,
                cached_tokens=int(500 * prefix_reuse_ratio),
                api_reported_cache=True,
                prefix_reuse_ratio=prefix_reuse_ratio,
                cost_usd=0.0002,
            ),
            raw_assistant_message=raw_msg,
        )


def test_reducer_model_is_actually_called_and_accounted() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    for i in range(6):
        msgs.append({"role": "assistant", "content": f"s{i}", "tool_calls": [{"id": f"t{i}", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}]})
        msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": "y" * 700})

    mock_llm = _ScriptedMockLLM([])
    ledger = CostLedger()
    cfg = HarnessConfig.v1_prefix_opt(context_budget_tokens=800, compaction_watermark=0.5, keep_recent_turns=2, reducer_model="cheap-7b")
    cm = ContextManager(cfg)
    out = cm.apply(msgs, turn=6, llm=mock_llm, ledger=ledger)
    assert len(cm.events) == 1
    assert cm.events[0].used_reducer_model is True
    assert "cheap-7b" in mock_llm.models_called
    assert ledger.total_tokens == 120
    assert any("cheap-7b" in str(m.get("content", "")) for m in out)


def test_coding_agent_explicit_finish_tool_and_verify_guard(tmp_path: Path) -> None:
    sb = LocalSandbox(tmp_path)
    try:
        sb.write_file("math_util.py", "def mul(a, b):\n    return a + b\n")
        sb.write_file("test_math.py", "from math_util import mul\ndef test_mul():\n    assert mul(3, 4) == 12\n")

        mock_llm = _ScriptedMockLLM(
            [
                # Turn 1: edit file
                (
                    "Fixing mul",
                    [
                        ToolCall(
                            id="tc1",
                            name="edit_file",
                            arguments={"path": "math_util.py", "old_text": "return a + b", "new_text": "return a * b"},
                            raw_arguments='{"path":"math_util.py","old_text":"return a + b","new_text":"return a * b"}',
                        )
                    ],
                ),
                # Turn 2: calls finish prematurely without running pytest -> VerifyGuard intercepts!
                (
                    "Finishing",
                    [ToolCall(id="tc2", name="finish", arguments={"summary": "Fixed mul"}, raw_arguments='{"summary":"Fixed mul"}')],
                ),
                # Turn 3: runs pytest
                (
                    "Running pytest",
                    [ToolCall(id="tc3", name="bash", arguments={"command": "pytest"}, raw_arguments='{"command":"pytest"}')],
                ),
                # Turn 4: calls finish cleanly -> accepted!
                (
                    "Done",
                    [ToolCall(id="tc4", name="finish", arguments={"summary": "Fixed mul and pytest passed"}, raw_arguments='{"summary":"Fixed mul and pytest passed"}')],
                ),
            ]
        )

        agent = CodingAgent(mock_llm, sb, HarnessConfig.v2_full_harness())
        res = agent.run("Fix mul in math_util.py", task_id="demo_finish")
        assert res.finished
        assert res.turns == 4
        assert res.final_answer == "Fixed mul and pytest passed"
        assert len(res.guard_interventions) == 1
        assert res.guard_interventions[0]["guard"] == "verify_guard"
    finally:
        sb.close()


def test_v3_phase_guard_and_post_green_stop_guard(tmp_path: Path) -> None:
    sb = LocalSandbox(tmp_path)
    try:
        sb.write_file("app.py", "x = 1\n")
        cfg = HarnessConfig.v3_phase_driven(max_turns=20, phase_nudge_turns=(5, 10))
        guards = GuardSuite(config=cfg, sandbox=sb)
        guards.on_start()

        # At turn 5 with 0 edit_file calls -> PhaseGuard fires!
        fb = guards.on_tool_result(
            5,
            "bash",
            {"command": "ls"},
            ToolExecOutcome(output="[exit_code=0] app.py", is_error=False, ran_command="ls", exit_code=0),
        )
        assert fb is not None and "PHASE GUARD" in fb

        # After edit_file + passing runtests.py -> Post-Green Stop Guard fires!
        guards.on_tool_result(6, "edit_file", {"path": "app.py"}, ToolExecOutcome(output="OK", is_error=False, modified_file="app.py"))
        fb_stop = guards.on_tool_result(
            7,
            "bash",
            {"command": "python test_repro.py"},
            ToolExecOutcome(output="[exit_code=0] OK", is_error=False, ran_command="python test_repro.py", exit_code=0),
        )
        assert fb_stop is not None and "STOP GUARD" in fb_stop

        # Writing a temporary debug script via write_file must NOT trigger VerifyGuard false positive
        guards.on_tool_result(8, "write_file", {"path": "tmp_test.py"}, ToolExecOutcome(output="OK", is_error=False, modified_file="tmp_test.py"))
        assert guards.check_finish(turn=9) is None
    finally:
        sb.close()
