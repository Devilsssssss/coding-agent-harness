"""Context & KV-Cache management: fair token-gated rolling_truncate (V0) vs prefix_preserving_epoch (V1/V2)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .config import HarnessConfig
from .llm import CostLedger, LLMProvider


def serialize_message(msg: dict[str, Any]) -> str:
    """Deterministic canonical serialization for prefix-match and token estimation."""
    return json.dumps(msg, sort_keys=True, ensure_ascii=False)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast, deterministic ~3.5 chars/token heuristic for budget gating."""
    total_chars = sum(len(serialize_message(m)) for m in messages)
    return max(1, int(total_chars / 3.5))


def compute_prefix_reuse_ratio(
    prev_messages: list[dict[str, Any]], curr_messages: list[dict[str, Any]]
) -> float:
    """Exact message-prefix stability ratio between consecutive turns.

    Because LLM KV-Cache (Prefix Caching / RadixAttention) matches strictly from token 0,
    any mutation at index i invalidates all tokens from index i onward.
    """
    if not prev_messages or not curr_messages:
        return 0.0

    prev_ser = [serialize_message(m) for m in prev_messages]
    curr_ser = [serialize_message(m) for m in curr_messages]
    curr_total = sum(len(s) for s in curr_ser)
    if curr_total == 0:
        return 0.0

    matched_chars = 0
    for p, c in zip(prev_ser, curr_ser):
        if p == c:
            matched_chars += len(c)
        else:
            break
    return matched_chars / curr_total


def group_atomic_blocks(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages into atomic blocks so assistant(tool_calls) and its tool outputs are never split."""
    blocks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            block = [msg]
            i += 1
            while i < n and messages[i].get("role") == "tool":
                block.append(messages[i])
                i += 1
            blocks.append(block)
        else:
            blocks.append([msg])
            i += 1
    return blocks


def build_evidence_preserving_summary(blocks: list[list[dict[str, Any]]]) -> str:
    """Deterministic Evidence-Preserving Reducer (zero hallucination, preserves paths/errors/status)."""
    files_touched: list[str] = []
    commands_run: list[str] = []
    key_errors: list[str] = []
    assistant_notes: list[str] = []

    for block in blocks:
        for msg in block:
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "assistant":
                if content.strip():
                    first_line = content.strip().splitlines()[0][:180]
                    assistant_notes.append(first_line)
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", "")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        args = {}
                    if name in ("edit_file", "write_file") and "path" in args:
                        p = str(args["path"])
                        if p not in files_touched:
                            files_touched.append(p)
                    elif name == "bash" and "command" in args:
                        commands_run.append(str(args["command"])[:120])
            elif role == "tool":
                m = re.search(r"\[exit_code=(\d+)\]", content)
                if m and m.group(1) != "0":
                    err_lines = [
                        ln.strip()[:160]
                        for ln in content.splitlines()
                        if re.search(r"(error|failed|assert|exception|traceback)", ln, re.I)
                    ]
                    if err_lines:
                        key_errors.append(err_lines[0])

    parts = ["[Epoch Compaction Summary — Evidence Preserved]"]
    if files_touched:
        parts.append("Files modified: " + ", ".join(files_touched[-10:]))
    if commands_run:
        parts.append("Recent commands: " + " | ".join(commands_run[-6:]))
    if key_errors:
        parts.append("Key errors observed: " + " ; ".join(key_errors[-4:]))
    if assistant_notes:
        parts.append("Prior progress notes: " + " -> ".join(assistant_notes[-4:]))
    return "\n".join(parts)


@dataclass
class CompactionEvent:
    turn: int
    policy: str
    tokens_before: int
    tokens_after: int
    blocks_compacted: int
    used_reducer_model: bool = False


class ContextManager:
    """Manages conversation history under fair token-gated V0 vs V1/V2 policies.

    Fairness invariant: Both `rolling_truncate` (V0) and `prefix_preserving_epoch` (V1/V2)
    are gated by the EXACT same `context_budget_tokens * compaction_watermark` threshold.
    """

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config
        self.events: list[CompactionEvent] = []

    def _should_compact_breakeven(self, current_tokens: int, estimated_after_tokens: int) -> bool:
        """SoL-Pi inspired break-even gate: only compact if future cache-read savings beat rewrite cost."""
        if current_tokens >= int(self.config.context_budget_tokens * 0.95):
            return True
        alpha = self.config.cache_discount_ratio
        r = max(1, self.config.expected_remaining_turns)
        cost_keep = r * alpha * current_tokens
        cost_compact = 1.0 * estimated_after_tokens + max(0, r - 1) * alpha * estimated_after_tokens
        return cost_compact < cost_keep

    def _summarize_blocks(
        self,
        old_blocks: list[list[dict[str, Any]]],
        *,
        turn: int,
        llm: LLMProvider | None,
        ledger: CostLedger | None,
    ) -> tuple[str, bool]:
        deterministic = build_evidence_preserving_summary(old_blocks)
        if not self.config.reducer_model or llm is None:
            return deterministic, False

        # Call configured cheaper reducer_model and record its exact cost in the shared CostLedger
        snippet = "\n".join(serialize_message(m)[:600] for b in old_blocks for m in b)[:6000]
        prompt = (
            "Summarize the following coding-agent history into <=8 concise bullet points. "
            "Preserve exact file paths, command exit codes, failing test names, and root-cause findings.\n\n"
            f"Structured facts:\n{deterministic}\n\nRaw excerpt:\n{snippet}"
        )
        try:
            resp = llm.chat(
                [{"role": "user", "content": prompt}],
                tools=None,
                model=self.config.reducer_model,
                temperature=0.0,
                turn=turn,
                prefix_reuse_ratio=0.0,
            )
            if ledger is not None:
                ledger.add(resp.usage)
            if resp.content.strip():
                return f"[Epoch Compaction Summary ({self.config.reducer_model})]\n{resp.content.strip()}", True
        except Exception:
            pass
        return deterministic, False

    def apply(
        self,
        messages: list[dict[str, Any]],
        turn: int,
        *,
        llm: LLMProvider | None = None,
        ledger: CostLedger | None = None,
    ) -> list[dict[str, Any]]:
        """Return the context window to send on this turn (fair token-gated policies)."""
        policy = self.config.context_policy
        if policy == "none" or len(messages) <= 2:
            return messages

        curr_tokens = estimate_tokens(messages)
        watermark_tokens = int(self.config.context_budget_tokens * self.config.compaction_watermark)

        # Fair shared gate: neither V0 nor V1/V2 mutates history below the token watermark
        if curr_tokens < watermark_tokens:
            return messages

        pinned = messages[:2]  # system + original user task
        tail_blocks = group_atomic_blocks(messages[2:])
        keep = max(2, self.config.keep_recent_turns)
        if len(tail_blocks) <= keep:
            return messages

        if policy == "rolling_truncate":
            # V0 fair baseline: standard FIFO sliding-window eviction once above token watermark.
            # Evicts just enough oldest atomic blocks to drop below watermark -> causes repeated
            # prefix invalidation on subsequent turns as new messages push tokens back over watermark.
            dropped = 0
            remaining = list(tail_blocks)
            while len(remaining) > keep:
                candidate = list(pinned) + [m for b in remaining for m in b]
                if estimate_tokens(candidate) < watermark_tokens:
                    break
                remaining.pop(0)
                dropped += 1
            if dropped == 0:
                return messages
            new_msgs = list(pinned) + [m for b in remaining for m in b]
            self.events.append(
                CompactionEvent(
                    turn=turn,
                    policy="rolling_truncate",
                    tokens_before=curr_tokens,
                    tokens_after=estimate_tokens(new_msgs),
                    blocks_compacted=dropped,
                )
            )
            return new_msgs

        if policy == "prefix_preserving_epoch":
            # V1/V2 flagship: discrete epoch compaction with break-even gating.
            # Compacts all older blocks at once so subsequent turns stay 100% Append-Only.
            old_blocks = tail_blocks[:-keep]
            recent_blocks = tail_blocks[-keep:]
            summary_text, used_llm = self._summarize_blocks(old_blocks, turn=turn, llm=llm, ledger=ledger)
            summary_msg = {"role": "user", "content": summary_text}
            candidate = list(pinned) + [summary_msg] + [m for b in recent_blocks for m in b]
            after_tokens = estimate_tokens(candidate)

            if not self._should_compact_breakeven(curr_tokens, after_tokens):
                return messages

            self.events.append(
                CompactionEvent(
                    turn=turn,
                    policy="prefix_preserving_epoch",
                    tokens_before=curr_tokens,
                    tokens_after=after_tokens,
                    blocks_compacted=len(old_blocks),
                    used_reducer_model=used_llm,
                )
            )
            return candidate

        return messages
