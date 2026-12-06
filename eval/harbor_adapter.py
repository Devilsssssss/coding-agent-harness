"""Genuine Harbor 0.28+ BaseAgent implementation (Scheme 1: Host-driven Docker bridge, zero API keys in container).

Usage:
    harbor run -d terminal-bench@2.0 --agent-import-path eval.harbor_adapter:CodingHarnessAgent \
        --ak variant=v2_full_harness --model deepseek-ai/DeepSeek-V3.2 -n 1 -l 1
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import posixpath
import shlex
import threading
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from harness.agent import CodingAgent
from harness.config import HarnessConfig
from harness.llm import OpenAICompatibleClient
from harness.sandbox import ExecResult

HARBOR_LINUX_SYSTEM_PROMPT = """You are an expert Linux systems & software engineering agent inside a Docker container.
You have 5 tools: bash, read_file, edit_file, write_file, finish.
Rules:
1. Inspect the environment, files, and requirements carefully first.
2. Execute targeted bash commands and file edits; keep outputs concise.
3. Verify your final state thoroughly against every requirement in the instruction before finishing.
4. As soon as all requirements are verified, IMMEDIATELY call `finish(summary=...)`."""


def _load_local_dotenv() -> None:
    for p in (Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"):
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


class HarborEnvironmentSandbox:
    """Thread-safe host-driven Sandbox wrapping Harbor's async BaseEnvironment.exec()."""

    _CWD_MARKER = "__HARNESS_CWD__="

    def __init__(
        self,
        environment: BaseEnvironment,
        loop: asyncio.AbstractEventLoop,
        initial_cwd: str = "/app",
    ) -> None:
        self._env = environment
        self._loop = loop
        self._cwd = initial_cwd
        self._snapshots: set[str] = set()

    @property
    def cwd(self) -> str:
        return self._cwd

    def _exec_sync(self, command: str, timeout_s: int = 60) -> tuple[int, str, str, bool]:
        async def _call():
            return await self._env.exec(command=command, cwd=self._cwd, timeout_sec=timeout_s)

        fut = asyncio.run_coroutine_threadsafe(_call(), self._loop)
        try:
            res = fut.result(timeout=timeout_s + 15)
            return int(res.return_code), (res.stdout or ""), (res.stderr or ""), False
        except Exception as exc:
            return 124, "", f"Execution error/timeout: {exc}", True

    def _resolve_posix(self, path: str) -> str:
        clean = path.replace("\\", "/")
        if clean.startswith("/"):
            return posixpath.normpath(clean)
        return posixpath.normpath(posixpath.join(self._cwd, clean))

    def run(self, command: str, timeout_s: int = 60) -> ExecResult:
        # Normalize CRLF just in case and preserve stateful CWD across stateless exec calls
        cmd_clean = command.replace("\r\n", "\n")
        wrapped = (
            f"cd {shlex.quote(self._cwd)} && "
            f"{{ {cmd_clean}\n}}; "
            f"__ec=$?; printf '\\n{self._CWD_MARKER}%s\\n' \"$(pwd)\"; exit $__ec"
        )
        rc, stdout, stderr, timed_out = self._exec_sync(wrapped, timeout_s=timeout_s)
        if self._CWD_MARKER in stdout:
            before, after = stdout.rsplit(self._CWD_MARKER, 1)
            new_cwd = after.strip().splitlines()[0].strip() if after.strip() else self._cwd
            if new_cwd.startswith("/"):
                self._cwd = new_cwd
            stdout = before.rstrip("\n")
        return ExecResult(
            command=command,
            exit_code=rc,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
        )

    def read_file(self, path: str) -> str:
        target = self._resolve_posix(path)
        rc, stdout, stderr, _ = self._exec_sync(f"cat {shlex.quote(target)}", timeout_s=20)
        if rc != 0:
            raise FileNotFoundError(stderr or f"Cannot read {target}")
        return stdout

    def write_file(self, path: str, content: str) -> None:
        target = self._resolve_posix(path)
        parent = posixpath.dirname(target)
        # Normalize to LF and transfer via base64 to avoid Windows CRLF / shell quoting corruption
        b64 = base64.b64encode(content.replace("\r\n", "\n").encode("utf-8")).decode("ascii")
        cmd = f"mkdir -p {shlex.quote(parent)} && printf '%s' {shlex.quote(b64)} | base64 -d > {shlex.quote(target)}"
        rc, _, stderr, _ = self._exec_sync(cmd, timeout_s=20)
        if rc != 0:
            raise IOError(stderr or f"Failed to write {target}")

    def snapshot(self, tag: str) -> bool:
        snap_dir = f"/tmp/.harness_snap_{tag}"
        rc, _, _, _ = self._exec_sync(
            f"rm -rf {shlex.quote(snap_dir)} && cp -a {shlex.quote(self._cwd)} {shlex.quote(snap_dir)}",
            timeout_s=30,
        )
        if rc == 0:
            self._snapshots.add(tag)
            return True
        return False

    def rollback(self, tag: str) -> bool:
        if tag not in self._snapshots:
            return False
        snap_dir = f"/tmp/.harness_snap_{tag}"
        rc, _, _, _ = self._exec_sync(
            f"find {shlex.quote(self._cwd)} -mindepth 1 -maxdepth 1 ! -name '.harness_logs' -exec rm -rf {{}} + "
            f"&& cp -a {shlex.quote(snap_dir)}/. {shlex.quote(self._cwd)}/",
            timeout_s=30,
        )
        return rc == 0

    def close(self) -> None:
        pass


class CodingHarnessAgent(BaseAgent):
    """First-class Harbor BaseAgent running coding-agent-harness on the host."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        variant: str = "v2_full_harness",
        max_turns: int = 30,
        command_timeout_s: int = 180,
        context_budget_tokens: int = 16_000,
        reducer_model: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.variant = variant
        self.max_turns = int(max_turns)
        self.command_timeout_s = int(command_timeout_s)
        self.context_budget_tokens = int(context_budget_tokens)
        self.reducer_model = reducer_model
        self._initial_cwd = "/app"

    @staticmethod
    def name() -> str:
        return "coding-agent-harness"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Scheme 1 host-driven setup: <1s cold start, zero container pollution."""
        res = await environment.exec(command="pwd", timeout_sec=15)
        if res.return_code == 0 and res.stdout and res.stdout.strip().startswith("/"):
            self._initial_cwd = res.stdout.strip().splitlines()[-1].strip()

    def _build_config(self) -> HarnessConfig:
        _load_local_dotenv()
        model = self.model_name or os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-V3.2")
        # Strip optional provider prefix if user passed e.g. openai/deepseek-ai/DeepSeek-V3.2
        if model.startswith("openai/"):
            model = model[len("openai/") :]
        common = dict(
            model=model,
            max_turns=self.max_turns,
            command_timeout_s=self.command_timeout_s,
            context_budget_tokens=self.context_budget_tokens,
            reducer_model=self.reducer_model,
        )
        if self.variant == "v0_naive":
            return HarnessConfig.v0_naive(**common)
        if self.variant == "v1_prefix_opt":
            return HarnessConfig.v1_prefix_opt(**common)
        return HarnessConfig.v2_full_harness(**common)

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        cfg = self._build_config()
        loop = asyncio.get_running_loop()
        sandbox = HarborEnvironmentSandbox(environment=environment, loop=loop, initial_cwd=self._initial_cwd)
        llm = OpenAICompatibleClient(default_model=cfg.model, pricing=cfg.pricing)
        agent = CodingAgent(
            llm=llm,
            sandbox=sandbox,
            config=cfg,
            system_prompt=HARBOR_LINUX_SYSTEM_PROMPT,
        )

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        traj_path = self.logs_dir / "trajectory.jsonl"
        task_id = self.session_id or self.logs_dir.name
        cancel_event = threading.Event()

        def _on_step(rec, ledger, guards, ctx_mgr, offloaded):
            # Live-populate Harbor AgentContext every turn so telemetry survives timeouts
            context.n_input_tokens = ledger.prompt_tokens
            context.n_cache_tokens = ledger.cached_tokens
            context.n_output_tokens = ledger.completion_tokens
            context.cost_usd = ledger.total_cost_usd
            context.metadata = {
                "variant": self.variant,
                "turns": rec.get("turn", 0),
                "compactions": len(ctx_mgr.events),
                "guard_interventions": len(guards.interventions),
                "offloaded_chars": offloaded,
                "mean_prefix_reuse_ratio": ledger.mean_prefix_reuse_ratio,
                "api_cache_hit_rate": ledger.api_cache_hit_rate,
            }

        try:
            result = await asyncio.to_thread(
                agent.run,
                instruction,
                task_id,
                traj_path,
                cancel_event,
                _on_step,
            )
        except asyncio.CancelledError:
            cancel_event.set()
            raise

        summary = result.to_summary_dict()
        (self.logs_dir / "harness_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Finalize Harbor's native AgentContext
        context.n_input_tokens = result.ledger.prompt_tokens
        context.n_cache_tokens = result.ledger.cached_tokens
        context.n_output_tokens = result.ledger.completion_tokens
        context.cost_usd = result.ledger.total_cost_usd
        context.metadata = {
            "variant": self.variant,
            "turns": result.turns,
            "finished": result.finished,
            "stop_reason": result.stop_reason,
            "compactions": result.compactions,
            "guard_interventions": len(result.guard_interventions),
            "guard_details": result.guard_interventions,
            "offloaded_chars": result.offloaded_chars,
            "mean_prefix_reuse_ratio": result.ledger.mean_prefix_reuse_ratio,
            "api_cache_hit_rate": result.ledger.api_cache_hit_rate,
        }
