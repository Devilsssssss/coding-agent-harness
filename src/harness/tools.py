"""Minimal 4-tool coding interface with SoL-Pi inspired ObservationPack offloading."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .sandbox import Sandbox

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the sandbox workspace. Working directory persists across calls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file with line numbers. Supports optional start_line and end_line (1-indexed, inclusive).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace or absolute."},
                    "start_line": {"type": "integer", "description": "1-indexed start line (optional)."},
                    "end_line": {"type": "integer", "description": "1-indexed end line (optional)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a file. Fails if old_text is not found or ambiguous.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with full content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for a text or regex pattern across repository files (returns matching file:line:text).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Search pattern (e.g. function or class name)."},
                    "path": {"type": "string", "description": "Optional subdirectory to restrict search (e.g. 'sympy/polys')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call this tool immediately once all requirements are implemented and tests pass.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concise summary of the fix and verification results."},
                },
                "required": ["summary"],
            },
        },
    },
]

_ERROR_PATTERN = re.compile(
    r"(error|exception|traceback|failed|assert|syntaxerror|indentationerror|importerror|typeerror|valueerror|keyerror)",
    re.IGNORECASE,
)


@dataclass
class ToolExecOutcome:
    output: str
    is_error: bool
    modified_file: str | None = None
    ran_command: str | None = None
    exit_code: int | None = None
    offloaded_chars: int = 0


class ToolExecutor:
    """Executes tool calls inside a Sandbox and optionally applies ObservationPack."""

    def __init__(
        self,
        sandbox: Sandbox,
        *,
        command_timeout_s: int = 60,
        observation_pack: bool = True,
        max_inline_obs_chars: int = 3_500,
    ) -> None:
        self.sandbox = sandbox
        self.command_timeout_s = command_timeout_s
        self.observation_pack = observation_pack
        self.max_inline_obs_chars = max_inline_obs_chars
        self._obs_counter = 0

    def _pack_observation(self, text: str, label: str) -> tuple[str, int]:
        """SoL-Pi inspired ObservationPack: offload giant outputs and return a compact voucher."""
        if not self.observation_pack:
            # Naive mode: only guard against extreme API payload overflows
            hard_cap = 24_000
            if len(text) > hard_cap:
                return text[:hard_cap] + f"\n...[truncated {len(text) - hard_cap} chars]", 0
            return text, 0

        if len(text) <= self.max_inline_obs_chars:
            return text, 0

        self._obs_counter += 1
        rel_log_path = f".harness_logs/obs_{self._obs_counter:04d}_{label}.txt"
        try:
            self.sandbox.write_file(rel_log_path, text)
        except Exception:
            rel_log_path = "(offload unavailable)"

        lines = text.splitlines()
        head = "\n".join(lines[:15])
        tail = "\n".join(lines[-20:]) if len(lines) > 35 else ""

        # Extract high-signal error/failure lines from the middle
        middle = lines[15:-20] if len(lines) > 35 else []
        signal_lines = [ln for ln in middle if _ERROR_PATTERN.search(ln)][:12]
        signal_block = ""
        if signal_lines:
            signal_block = "\n--- High-Signal Error/Failure Lines ---\n" + "\n".join(signal_lines)

        voucher = (
            f"[ObservationPack Voucher | {len(lines)} lines, {len(text)} chars | full log: {rel_log_path}]\n"
            f"--- Head (lines 1-15) ---\n{head}"
            f"{signal_block}\n"
            f"--- Tail (last 20 lines) ---\n{tail}\n"
            f"[Use read_file('{rel_log_path}', start_line=..., end_line=...) to inspect specific sections.]"
        )
        saved = max(0, len(text) - len(voucher))
        return voucher, saved

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolExecOutcome:
        if "_parse_error" in arguments:
            return ToolExecOutcome(
                output=f"Error: invalid JSON tool arguments: {arguments['_parse_error'][:300]}",
                is_error=True,
            )

        if name == "bash":
            cmd = str(arguments.get("command", "")).strip()
            if not cmd:
                return ToolExecOutcome(output="Error: empty command", is_error=True)
            res = self.sandbox.run(cmd, timeout_s=self.command_timeout_s)
            raw = f"[exit_code={res.exit_code}]\n{res.combined_output}" if res.combined_output else f"[exit_code={res.exit_code}] (no output)"
            packed, saved = self._pack_observation(raw, "bash")
            return ToolExecOutcome(
                output=packed,
                is_error=res.exit_code != 0,
                ran_command=cmd,
                exit_code=res.exit_code,
                offloaded_chars=saved,
            )

        if name == "read_file":
            path = str(arguments.get("path", "")).strip()
            if not path:
                return ToolExecOutcome(output="Error: missing path", is_error=True)
            try:
                content = self.sandbox.read_file(path)
            except Exception as exc:
                return ToolExecOutcome(output=f"Error reading {path}: {exc}", is_error=True)
            lines = content.splitlines()
            start = max(1, int(arguments.get("start_line") or 1))
            end = min(len(lines), int(arguments.get("end_line") or len(lines)))
            numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
            header = f"[File: {path} | lines {start}-{end} of {len(lines)}]\n"
            packed, saved = self._pack_observation(header + numbered, "read")
            return ToolExecOutcome(output=packed, is_error=False, offloaded_chars=saved)

        if name == "edit_file":
            path = str(arguments.get("path", "")).strip()
            old_text = str(arguments.get("old_text", ""))
            new_text = str(arguments.get("new_text", ""))
            if not path or not old_text:
                return ToolExecOutcome(output="Error: path and old_text are required", is_error=True)
            try:
                content = self.sandbox.read_file(path)
            except Exception as exc:
                return ToolExecOutcome(output=f"Error reading {path}: {exc}", is_error=True)
            count = content.count(old_text)
            if count == 0:
                return ToolExecOutcome(
                    output=f"Error: old_text not found in {path}. Read the file to verify exact whitespace/lines.",
                    is_error=True,
                )
            if count > 1:
                return ToolExecOutcome(
                    output=f"Error: old_text matched {count} times in {path}. Include more surrounding context to make it unique.",
                    is_error=True,
                )
            updated = content.replace(old_text, new_text, 1)
            try:
                self.sandbox.write_file(path, updated)
            except Exception as exc:
                return ToolExecOutcome(output=f"Error writing {path}: {exc}", is_error=True)
            return ToolExecOutcome(
                output=f"OK: updated {path} (replaced {len(old_text)} chars with {len(new_text)} chars).",
                is_error=False,
                modified_file=path,
            )

        if name == "search_files":
            pattern = str(arguments.get("pattern", "")).strip()
            subpath = str(arguments.get("path", "")).strip()
            if not pattern:
                return ToolExecOutcome(output="Error: pattern is required", is_error=True)
            safe_pat = pattern.replace('"', '\\"')
            cmd = f'git grep -n -I "{safe_pat}"'
            if subpath:
                cmd += f' -- "{subpath}"'
            res = self.sandbox.run(cmd, timeout_s=30)
            if res.exit_code == 1 and not res.stdout.strip():
                return ToolExecOutcome(output=f"No matches found for '{pattern}'.", is_error=False)
            raw = res.combined_output or "(no matches)"
            packed, saved = self._pack_observation(raw, "search")
            return ToolExecOutcome(output=packed, is_error=(res.exit_code not in (0, 1)), offloaded_chars=saved)

        if name == "write_file":
            path = str(arguments.get("path", "")).strip()
            content = str(arguments.get("content", ""))
            if not path:
                return ToolExecOutcome(output="Error: path is required", is_error=True)
            try:
                self.sandbox.write_file(path, content)
            except Exception as exc:
                return ToolExecOutcome(output=f"Error writing {path}: {exc}", is_error=True)
            return ToolExecOutcome(
                output=f"OK: wrote {path} ({len(content)} chars).",
                is_error=False,
                modified_file=path,
            )

        return ToolExecOutcome(output=f"Error: unknown tool '{name}'", is_error=True)
