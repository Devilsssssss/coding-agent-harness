"""Host-driven Sandbox abstraction (LocalSandbox & DockerSandbox) with stateful CWD and snapshots."""

from __future__ import annotations

import os
import posixpath
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class ExecResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def combined_output(self) -> str:
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        if self.timed_out:
            parts.append("[TIMEOUT: command exceeded limit and was terminated]")
        return "\n".join(parts).strip()


class Sandbox(Protocol):
    """Unified execution interface so the same Harness runs locally or inside Docker."""

    @property
    def cwd(self) -> str: ...

    def run(self, command: str, timeout_s: int = 60) -> ExecResult: ...
    def read_file(self, path: str) -> str: ...
    def write_file(self, path: str, content: str) -> None: ...
    def snapshot(self, tag: str) -> bool: ...
    def rollback(self, tag: str) -> bool: ...
    def close(self) -> None: ...


class LocalSandbox:
    """Isolated local workspace sandbox with stateful cwd and file-tree snapshot/rollback."""

    def __init__(self, workdir: str | Path) -> None:
        self.root = Path(workdir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._cwd = self.root
        self._snapshots_dir = Path(tempfile.mkdtemp(prefix="harness_snap_"))
        self._snapshots: dict[str, Path] = {}

    @property
    def cwd(self) -> str:
        return str(self._cwd)

    def _resolve_path(self, path: str) -> Path:
        p = Path(path)
        if not p.is_absolute():
            p = (self._cwd / p).resolve()
        else:
            p = p.resolve()
        # Prevent escaping workspace root
        try:
            p.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError(f"Path escapes sandbox root: {path}") from exc
        return p

    def run(self, command: str, timeout_s: int = 60) -> ExecResult:
        # Handle simple `cd <dir>` commands statefully
        stripped = command.strip()
        if stripped.startswith("cd ") and "&&" not in stripped and ";" not in stripped:
            target = stripped[3:].strip().strip('"').strip("'")
            try:
                new_cwd = self._resolve_path(target)
                if new_cwd.is_dir():
                    self._cwd = new_cwd
                    return ExecResult(command=command, exit_code=0, stdout=str(self._cwd), stderr="")
                return ExecResult(command=command, exit_code=1, stdout="", stderr=f"Not a directory: {target}")
            except PermissionError as exc:
                return ExecResult(command=command, exit_code=1, stdout="", stderr=str(exc))

        # Strip sensitive API keys from child environment
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not any(tok in k.upper() for tok in ("API_KEY", "SECRET", "TOKEN", "PASSWORD"))
        }
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self._cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=clean_env,
            )
            return ExecResult(
                command=command,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                command=command,
                exit_code=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                timed_out=True,
            )

    def read_file(self, path: str) -> str:
        p = self._resolve_path(path)
        return p.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path: str, content: str) -> None:
        p = self._resolve_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def snapshot(self, tag: str) -> bool:
        dest = self._snapshots_dir / tag
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(
            self.root,
            dest,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".harness_logs"),
        )
        self._snapshots[tag] = dest
        return True

    def rollback(self, tag: str) -> bool:
        src = self._snapshots.get(tag)
        if not src or not src.exists():
            return False
        for item in self.root.iterdir():
            if item.name == ".harness_logs":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        for item in src.iterdir():
            target = self.root / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        return True

    def close(self) -> None:
        if self._snapshots_dir.exists():
            shutil.rmtree(self._snapshots_dir, ignore_errors=True)


class DockerSandbox:
    """Host-driven Docker sandbox (Scheme 1): zero API keys in container, stateful CWD."""

    _CWD_MARKER = "__HARNESS_CWD__="

    def __init__(self, container_id: str, initial_cwd: str = "/app") -> None:
        self.container_id = container_id
        self._cwd = initial_cwd
        self._snapshots: set[str] = set()

    @property
    def cwd(self) -> str:
        return self._cwd

    def _resolve_posix(self, path: str) -> str:
        if path.startswith("/"):
            return posixpath.normpath(path)
        return posixpath.normpath(posixpath.join(self._cwd, path))

    def run(self, command: str, timeout_s: int = 60) -> ExecResult:
        wrapped = (
            f"cd {shlex.quote(self._cwd)} && "
            f"{{ {command}; }}; "
            f"__ec=$?; printf '\\n{self._CWD_MARKER}%s\\n' \"$(pwd)\"; exit $__ec"
        )
        try:
            proc = subprocess.run(
                ["docker", "exec", self.container_id, "bash", "-lc", wrapped],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            stdout = proc.stdout
            if self._CWD_MARKER in stdout:
                before, after = stdout.rsplit(self._CWD_MARKER, 1)
                new_cwd = after.strip().splitlines()[0].strip() if after.strip() else self._cwd
                if new_cwd.startswith("/"):
                    self._cwd = new_cwd
                stdout = before.rstrip("\n")
            return ExecResult(
                command=command,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=proc.stderr,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                command=command,
                exit_code=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                timed_out=True,
            )

    def read_file(self, path: str) -> str:
        target = self._resolve_posix(path)
        res = self.run(f"cat {shlex.quote(target)}", timeout_s=15)
        if res.exit_code != 0:
            raise FileNotFoundError(res.stderr or f"Cannot read {target}")
        return res.stdout

    def write_file(self, path: str, content: str) -> None:
        target = self._resolve_posix(path)
        parent = posixpath.dirname(target)
        proc = subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                self.container_id,
                "bash",
                "-lc",
                f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(target)}",
            ],
            input=content,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        if proc.returncode != 0:
            raise IOError(proc.stderr or f"Failed to write {target}")

    def snapshot(self, tag: str) -> bool:
        snap_dir = f"/tmp/.harness_snap_{tag}"
        res = self.run(f"rm -rf {shlex.quote(snap_dir)} && cp -a {shlex.quote(self._cwd)} {shlex.quote(snap_dir)}", timeout_s=30)
        if res.exit_code == 0:
            self._snapshots.add(tag)
            return True
        return False

    def rollback(self, tag: str) -> bool:
        if tag not in self._snapshots:
            return False
        snap_dir = f"/tmp/.harness_snap_{tag}"
        res = self.run(
            f"find {shlex.quote(self._cwd)} -mindepth 1 -maxdepth 1 ! -name '.harness_logs' -exec rm -rf {{}} + "
            f"&& cp -a {shlex.quote(snap_dir)}/. {shlex.quote(self._cwd)}/",
            timeout_s=30,
        )
        return res.exit_code == 0

    def close(self) -> None:
        pass
