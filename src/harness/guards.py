"""Execution Guardrails: clustered LoopGuard, VerifyGuard, and test-regression RollbackGuard."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .config import HarnessConfig
from .sandbox import Sandbox
from .tools import ToolExecOutcome

_VERIFY_CMD_RE = re.compile(
    r"(?:\b(pytest|python\s+-m\s+pytest|python\s+-m\s+unittest|unittest|runtests\.py|mypy|ruff|flake8|npm\s+test|cargo\s+test|go\s+test|make\s+test)\b|python(?:\d+(?:\.\d+)?)?\s+\S*test\S*\.py\b)",
    re.IGNORECASE,
)
_SYNTAX_ERR_RE = re.compile(r"(SyntaxError|IndentationError|TabError)", re.IGNORECASE)
_ERROR_CLASS_RE = re.compile(
    r"\b(AssertionError|TypeError|ValueError|KeyError|AttributeError|IndexError|ImportError|ModuleNotFoundError|NameError|RuntimeError|SyntaxError|IndentationError|FileNotFoundError|ZeroDivisionError|TimeoutExpired)\b"
)
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error)", re.IGNORECASE)


def parse_test_counts(output: str, exit_code: int | None) -> tuple[int, int] | None:
    """Parse (passed, failed) counts from pytest/unittest output."""
    m_pass = _PYTEST_PASSED_RE.search(output)
    m_fail = _PYTEST_FAILED_RE.search(output)
    if m_pass or m_fail:
        return (int(m_pass.group(1)) if m_pass else 0, int(m_fail.group(1)) if m_fail else 0)
    if exit_code == 0:
        return (1, 0)
    return None


def extract_error_cluster(tool_name: str, output: str) -> str:
    """Cluster errors by normalized error class rather than brittle byte-exact command strings."""
    m = _ERROR_CLASS_RE.search(output)
    if m:
        return f"{tool_name}:{m.group(1)}"
    # Fallback: first non-empty error line normalized (strip digits/line numbers)
    first_err = next((ln.strip() for ln in output.splitlines() if "error" in ln.lower() or "fail" in ln.lower()), output[:120])
    norm = re.sub(r"\d+", "#", first_err)[:100]
    return f"{tool_name}:{hashlib.sha1(norm.encode('utf-8', errors='ignore')).hexdigest()[:8]}"


@dataclass
class GuardIntervention:
    turn: int
    guard: str
    reason: str


@dataclass
class GuardSuite:
    """Coordinates all toggleable execution guardrails for one task."""

    config: HarnessConfig
    sandbox: Sandbox
    interventions: list[GuardIntervention] = field(default_factory=list)

    # LoopGuard state
    _recent_action_sigs: list[str] = field(default_factory=list)
    _recent_error_clusters: list[str] = field(default_factory=list)
    _recent_edited_files: list[str] = field(default_factory=list)

    # VerifyGuard & PhaseGuard state
    _dirty_files: set[str] = field(default_factory=set)
    _repo_edited_files: set[str] = field(default_factory=set)
    _verify_blocked_count: int = 0
    _any_verify_passed: bool = False
    _phase_nudges_sent: set[int] = field(default_factory=set)

    # RollbackGuard state
    _has_green_snapshot: bool = False
    _has_initial_snapshot: bool = False
    _best_passed_count: int = 0
    _last_suite_was_green: bool = False
    _consecutive_syntax_errors: int = 0

    def on_start(self) -> None:
        if self.config.rollback_guard:
            self._has_initial_snapshot = self.sandbox.snapshot("initial")

    def on_tool_result(
        self,
        turn: int,
        tool_name: str,
        arguments: dict,
        outcome: ToolExecOutcome,
    ) -> str | None:
        """Observe a tool execution and optionally return a corrective guardrail message."""
        messages: list[str] = []

        # 1. Track edits (only real repo edit_file patches mark dirty; temp write_file debug scripts do not)
        if outcome.modified_file:
            if tool_name == "edit_file":
                self._dirty_files.add(outcome.modified_file)
                self._repo_edited_files.add(outcome.modified_file)
            self._recent_edited_files.append(outcome.modified_file)
            if len(self._recent_edited_files) > 6:
                self._recent_edited_files.pop(0)

        # 2. Track verification commands & RollbackGuard (test regression OR repeated syntax corruption)
        if outcome.ran_command and _VERIFY_CMD_RE.search(outcome.ran_command):
            counts = parse_test_counts(outcome.output, outcome.exit_code)
            if outcome.exit_code == 0:
                had_repo_edit = bool(self._repo_edited_files)
                self._dirty_files.clear()
                self._any_verify_passed = True
                self._consecutive_syntax_errors = 0
                self._last_suite_was_green = True
                if counts:
                    self._best_passed_count = max(self._best_passed_count, counts[0])
                if self.config.rollback_guard:
                    self._has_green_snapshot = self.sandbox.snapshot("last_green")
                if self.config.post_green_stop_guard and had_repo_edit:
                    self.interventions.append(
                        GuardIntervention(turn=turn, guard="post_green_stop_guard", reason="repo edit verified passing")
                    )
                    messages.append(
                        "[HARNESS STOP GUARD] Your repository edit passed the test suite (exit_code=0). "
                        "Do NOT write extra temporary scripts. Call `finish(summary=...)` NOW if all requirements are satisfied."
                    )
            else:
                regressed = False
                if self.config.rollback_guard:
                    if counts is not None:
                        passed_now, failed_now = counts
                        if self._has_green_snapshot and (
                            (self._last_suite_was_green and failed_now > 0)
                            or (self._best_passed_count > 0 and passed_now < self._best_passed_count and failed_now > 0)
                        ):
                            regressed = True
                        elif passed_now > self._best_passed_count:
                            self._best_passed_count = passed_now
                            self._has_green_snapshot = self.sandbox.snapshot("last_green")

                    if regressed and self.sandbox.rollback("last_green"):
                        self._last_suite_was_green = True
                        self._dirty_files.clear()
                        self.interventions.append(
                            GuardIntervention(
                                turn=turn,
                                guard="rollback_guard",
                                reason=f"test regression detected (best_passed={self._best_passed_count}); rolled back to last_green",
                            )
                        )
                        messages.append(
                            f"[HARNESS ROLLBACK GUARD] Your latest edit caused a test regression "
                            f"(previously {self._best_passed_count} tests passed). Workspace has been restored to 'last_green'. "
                            f"Re-inspect the failing case and apply a cleaner, non-breaking edit."
                        )
                    elif _SYNTAX_ERR_RE.search(outcome.output):
                        self._consecutive_syntax_errors += 1
                        if self._consecutive_syntax_errors >= 2:
                            tag = "last_green" if self._has_green_snapshot else ("initial" if self._has_initial_snapshot else None)
                            if tag and self.sandbox.rollback(tag):
                                self._consecutive_syntax_errors = 0
                                self.interventions.append(
                                    GuardIntervention(
                                        turn=turn,
                                        guard="rollback_guard",
                                        reason=f"rolled back to {tag} after repeated syntax errors",
                                    )
                                )
                                messages.append(
                                    f"[HARNESS ROLLBACK GUARD] Repeated syntax/indentation errors detected. "
                                    f"Workspace restored to snapshot '{tag}'. Re-read the file before editing."
                                )

        # 3. LoopGuard: clustered error signatures OR repeated identical actions OR edit thrashing
        if self.config.loop_guard:
            action_sig = hashlib.sha1(f"{tool_name}:{sorted(arguments.items())}".encode("utf-8", errors="ignore")).hexdigest()[:12]
            self._recent_action_sigs.append(action_sig)
            if len(self._recent_action_sigs) > 8:
                self._recent_action_sigs.pop(0)

            thresh = self.config.loop_repeat_threshold
            if self._recent_action_sigs.count(action_sig) >= thresh:
                self._recent_action_sigs.clear()
                self.interventions.append(
                    GuardIntervention(turn=turn, guard="loop_guard", reason=f"repeated identical action {tool_name}")
                )
                messages.append(
                    "[HARNESS LOOP GUARD] You repeated the exact same tool call multiple times without progress. "
                    "STOP repeating it and switch to a different diagnostic or fix strategy."
                )
            elif outcome.is_error:
                cluster = extract_error_cluster(tool_name, outcome.output)
                self._recent_error_clusters.append(cluster)
                if len(self._recent_error_clusters) > 8:
                    self._recent_error_clusters.pop(0)
                if self._recent_error_clusters.count(cluster) >= thresh:
                    self._recent_error_clusters.clear()
                    self.interventions.append(
                        GuardIntervention(turn=turn, guard="loop_guard", reason=f"clustered error loop ({cluster})")
                    )
                    messages.append(
                        f"[HARNESS LOOP GUARD] Error cluster '{cluster}' occurred {thresh} times in recent steps. "
                        f"Pause, re-read the root source file carefully, and change your approach instead of retrying."
                    )
            else:
                self._recent_error_clusters.clear()

        # 4. Phase-Budget Guard (V3): cure Analysis Paralysis when spending too many turns without editing repo files
        if self.config.phase_guard and not self._repo_edited_files:
            for milestone in self.config.phase_nudge_turns:
                if turn >= milestone and milestone not in self._phase_nudges_sent:
                    self._phase_nudges_sent.add(milestone)
                    remaining = max(1, self.config.max_turns - turn)
                    self.interventions.append(
                        GuardIntervention(turn=turn, guard="phase_guard", reason=f"0 repo edits by turn {turn}")
                    )
                    messages.append(
                        f"[HARNESS PHASE GUARD] Turn {turn}/{self.config.max_turns} ({remaining} turns left) and you have NOT edited any repository source file yet. "
                        f"STOP writing exploratory scripts or re-searching. Immediately apply your best targeted fix to the target repository file using `edit_file`, "
                        f"run the repo test suite to verify, and call `finish`."
                    )
                    break

        return "\n".join(messages) if messages else None

    def check_finish(self, turn: int) -> str | None:
        """VerifyGuard: intercept premature finish if edits exist without post-edit passing verification."""
        if not self.config.verify_guard:
            return None
        if self._dirty_files and self._verify_blocked_count < 2:
            self._verify_blocked_count += 1
            files_list = ", ".join(sorted(self._dirty_files))
            self.interventions.append(
                GuardIntervention(turn=turn, guard="verify_guard", reason=f"unverified edits in {files_list}")
            )
            return (
                f"[HARNESS VERIFY GUARD] Rejected premature finish: you modified ({files_list}) without a passing "
                f"test/verification run afterward. Run the test suite (e.g. `pytest`) and confirm 0 failures before calling finish."
            )
        return None
