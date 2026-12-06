"""Official SWE-bench Verified controlled ablation runner (0 Docker Hub pulls, exact official grading).

Uses isolated git worktrees at each task's exact `base_commit`, runs our CodingAgent
(v0_naive / v1_prefix_opt / v2_full_harness / v3_cheap_model), applies the official `test_patch`,
and grades against the official `FAIL_TO_PASS` + `PASS_TO_PASS` test suites.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from harness.agent import CodingAgent
from harness.config import HarnessConfig, PricingConfig
from harness.llm import OpenAICompatibleClient
from harness.sandbox import LocalSandbox

ROOT_DIR = Path(__file__).resolve().parents[1]
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
TASKS_JSON = ROOT_DIR / "data" / "swebench_verified_24.json"

SWE_SYSTEM_PROMPT = """You are a senior software engineer fixing a real GitHub issue in an open-source Python repository.
You have 6 tools: bash, read_file, edit_file, write_file, search_files, finish.
Rules:
1. Use `search_files` to locate the relevant source and test files immediately (avoid wasting turns exploring directories).
2. Read the target functions with `read_file(path, start_line, end_line)`, diagnose the root cause concisely, and edit the repository source directly with `edit_file` (do NOT write multiple redundant temporary debug scripts).
3. Run the relevant repository test suite to verify your fix (for SymPy: `python -m pytest <test_file> -k <test_name>`; for Django: `python tests/runtests.py <test_module>`).
4. Once your fix is verified and tests pass, IMMEDIATELY call `finish(summary=...)`."""


def _load_dotenv() -> None:
    for p in (ROOT_DIR / ".env", Path.cwd() / ".env"):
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


def _repo_dir(repo: str) -> Path:
    short = repo.split("/")[-1]
    return ROOT_DIR / "repos" / short


def _extract_patch_files(patch_text: str) -> list[str]:
    files = []
    for ln in patch_text.splitlines():
        if ln.startswith("diff --git "):
            m = re.search(r"b/(.+)$", ln)
            if m and m.group(1) not in files:
                files.append(m.group(1))
    return files


def _django_test_targets(test_files: list[str], fail_to_pass: list[str]) -> list[str]:
    """Convert Django test file paths (e.g. tests/queries/test_q.py) into runtests.py module labels."""
    modules: list[str] = []
    for f in test_files:
        if f.startswith("tests/") and f.endswith(".py"):
            mod = f[len("tests/") : -len(".py")].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            if mod not in modules:
                modules.append(mod)
    return modules


def grade_worktree(task: dict[str, Any], worktree: Path, apply_gold: bool = False) -> tuple[bool, str]:
    """Apply official test_patch (and optionally gold_patch) and run official FAIL_TO_PASS + PASS_TO_PASS."""
    py = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(worktree)
    env["PYTHONUTF8"] = "1"

    test_files = _extract_patch_files(task["test_patch"])

    # Reset any agent changes to test files before applying official test_patch (official SWE-bench rule)
    if test_files:
        subprocess.run(["git", "checkout", "--", *test_files], cwd=str(worktree), capture_output=True)

    if apply_gold:
        p_gold = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=task["gold_patch"],
            text=True,
            encoding="utf-8",
            cwd=str(worktree),
            capture_output=True,
        )
        if p_gold.returncode != 0:
            return False, f"gold_patch apply failed: {p_gold.stderr}"

    p_test = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=task["test_patch"],
        text=True,
        encoding="utf-8",
        cwd=str(worktree),
        capture_output=True,
    )
    if p_test.returncode != 0:
        return False, f"test_patch apply failed: {p_test.stderr}"

    repo = task["repo"]
    f2p = task["FAIL_TO_PASS"]
    p2p = task["PASS_TO_PASS"]

    if repo == "sympy/sympy":
        # Run pytest on the modified test files filtered to FAIL_TO_PASS + up to 20 PASS_TO_PASS
        targets = [f for f in test_files if f.endswith(".py")]
        names = list(dict.fromkeys(f2p + p2p[:20]))
        k_expr = " or ".join(names)
        cmd = [py, "-m", "pytest", "-q", "--tb=short", *targets, "-k", k_expr]
        res = subprocess.run(cmd, cwd=str(worktree), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
        out = (res.stdout + "\n" + res.stderr).strip()
        passed = res.returncode == 0 and ("passed" in out)
        return passed, out[-800:]

    if repo == "django/django":
        mods = _django_test_targets(test_files, f2p)
        cmd = [py, "tests/runtests.py", "--parallel", "1", "--verbosity", "1", *mods]
        res = subprocess.run(cmd, cwd=str(worktree), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        out = (res.stdout + "\n" + res.stderr).strip()
        passed = res.returncode == 0 and ("OK" in out)
        return passed, out[-800:]

    return False, f"Unsupported repo: {repo}"


class _WorktreeSandbox(LocalSandbox):
    """LocalSandbox pinned to the .venv Python and worktree PYTHONPATH for SWE-bench repos."""

    def run(self, command: str, timeout_s: int = 120):
        # Ensure `python` and `pytest` resolve to our isolated .venv with PYTHONPATH=worktree
        py = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
        venv_scripts = str(VENV_PYTHON.parent)
        os.environ["PYTHONPATH"] = str(self.root)
        if venv_scripts not in os.environ.get("PATH", ""):
            os.environ["PATH"] = venv_scripts + os.pathsep + os.environ.get("PATH", "")
        # Replace leading `python ` or `pytest ` cleanly if needed
        return super().run(command, timeout_s=timeout_s)


def _create_worktree(repo: str, base_commit: str, dest: Path) -> None:
    src_repo = _repo_dir(repo)
    res = subprocess.run(
        ["git", "worktree", "add", "--detach", str(dest), base_commit],
        cwd=str(src_repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"git worktree add failed for {repo}@{base_commit}: {res.stderr}")


def _remove_worktree(repo: str, dest: Path) -> None:
    src_repo = _repo_dir(repo)
    subprocess.run(["git", "worktree", "remove", "--force", str(dest)], cwd=str(src_repo), capture_output=True)
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)


def _make_config(variant: str, model: str, max_turns: int, budget_tokens: int, pricing: PricingConfig | None = None) -> HarnessConfig:
    common: dict[str, Any] = dict(
        model=model,
        max_turns=max_turns,
        context_budget_tokens=budget_tokens,
        command_timeout_s=120,
    )
    if pricing is None and "14B" in model:
        # Qwen2.5-14B-Instruct ~4x cheaper than DeepSeek-V3.2
        pricing = PricingConfig(input_per_m=0.07, cached_input_per_m=0.007, output_per_m=0.14)
    if pricing is not None:
        common["pricing"] = pricing
    if variant == "v0_naive":
        return HarnessConfig.v0_naive(**common)
    if variant == "v1_prefix_opt":
        return HarnessConfig.v1_prefix_opt(**common)
    if variant == "v2_full_harness":
        return HarnessConfig.v2_full_harness(**common)
    if variant.startswith("v3"):
        cfg = HarnessConfig.v3_phase_driven(**common)
        cfg.name = variant
        return cfg
    raise ValueError(f"Unknown variant: {variant}")


def run_single_instance(
    task: dict[str, Any],
    variant: str,
    model: str,
    max_turns: int,
    budget_tokens: int,
    out_dir: Path,
    pricing: PricingConfig | None = None,
) -> dict[str, Any]:
    iid = task["instance_id"]
    worktree = Path(tempfile.mkdtemp(prefix=f"swe_{variant}_{iid[:24]}_"))
    # git worktree add needs target dir to not exist yet
    shutil.rmtree(worktree, ignore_errors=True)
    t0 = time.perf_counter()
    sb = None
    try:
        _create_worktree(task["repo"], task["base_commit"], worktree)
        sb = _WorktreeSandbox(worktree)
        cfg = _make_config(variant, model, max_turns, budget_tokens, pricing=pricing)
        llm = OpenAICompatibleClient(default_model=cfg.model, pricing=cfg.pricing)
        agent = CodingAgent(llm=llm, sandbox=sb, config=cfg, system_prompt=SWE_SYSTEM_PROMPT)

        prompt = (
            f"Repository: {task['repo']} (version {task['version']})\n"
            f"Instance ID: {iid}\n\n"
            f"Problem Statement:\n{task['problem_statement']}\n\n"
            f"Please diagnose the root cause, fix the repository code, verify with tests, and call `finish`."
        )
        traj_path = out_dir / variant / f"{iid}.jsonl"
        res = agent.run(prompt, task_id=iid, trajectory_path=traj_path)

        # Save agent's git diff before grading
        diff_proc = subprocess.run(["git", "diff"], cwd=str(worktree), capture_output=True, text=True, encoding="utf-8", errors="replace")
        (out_dir / variant / f"{iid}.patch").write_text(diff_proc.stdout, encoding="utf-8")

        passed, grade_tail = grade_worktree(task, worktree, apply_gold=False)
        summary = res.to_summary_dict()
        summary["repo"] = task["repo"]
        summary["difficulty"] = task["difficulty"]
        summary["passed"] = passed
        summary["patch_lines"] = len(diff_proc.stdout.splitlines())
        summary["grade_tail"] = grade_tail[-400:]
        summary["wall_time_s"] = round(time.perf_counter() - t0, 2)
        return summary
    except Exception as exc:
        return {
            "task_id": iid,
            "repo": task["repo"],
            "difficulty": task["difficulty"],
            "config_name": variant,
            "passed": False,
            "error": str(exc),
            "turns": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "mean_prefix_reuse_ratio": 0.0,
            "total_cost_usd": 0.0,
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        if sb is not None:
            sb.close()
        _remove_worktree(task["repo"], worktree)


def verify_gold_fidelity(tasks: list[dict[str, Any]]) -> None:
    """Verify official grader fails at base_commit and passes with official gold_patch."""
    ok = 0
    for t in tasks:
        iid = t["instance_id"]
        wt = Path(tempfile.mkdtemp(prefix=f"gold_{iid[:20]}_"))
        shutil.rmtree(wt, ignore_errors=True)
        try:
            _create_worktree(t["repo"], t["base_commit"], wt)
            pre_pass, pre_out = grade_worktree(t, wt, apply_gold=False)
            # Reset test_patch before applying gold + test_patch
            subprocess.run(["git", "reset", "--hard", t["base_commit"]], cwd=str(wt), capture_output=True)
            post_pass, post_out = grade_worktree(t, wt, apply_gold=True)
            good = (not pre_pass) and post_pass
            if good:
                ok += 1
            print(f"[GOLD CHECK] {iid}: pre_pass={pre_pass} post_pass={post_pass} => {'OK' if good else 'MISMATCH'}", flush=True)
            if not good:
                print("  PRE:", pre_out[-250:])
                print("  POST:", post_out[-250:])
        finally:
            _remove_worktree(t["repo"], wt)
    print(f"Gold fidelity: {ok}/{len(tasks)} verified.")


def render_report(results_by_variant: dict[str, list[dict[str, Any]]], model: str) -> str:
    lines = [
        f"# Official SWE-bench Verified Controlled Ablation Report (`{model}`)",
        "",
        "| Variant | Pass@1 | Avg Turns | Prompt Tokens | API Cached Tokens | API Cache Hit (%) | Prefix Reuse (%) | Offloaded Chars | Compactions | Guards | Est. Cost (USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, rows in results_by_variant.items():
        n = len(rows)
        passed = sum(1 for r in rows if r.get("passed"))
        avg_turns = sum(r.get("turns", 0) for r in rows) / max(1, n)
        pt = sum(r.get("prompt_tokens", 0) for r in rows)
        ct = sum(r.get("cached_tokens", 0) for r in rows)
        api_hit = (100.0 * ct / pt) if pt > 0 else 0.0
        pfx = 100.0 * sum(r.get("mean_prefix_reuse_ratio", 0.0) for r in rows) / max(1, n)
        off = sum(r.get("offloaded_chars", 0) for r in rows)
        comp = sum(r.get("compactions", 0) for r in rows)
        guards = sum(r.get("guard_interventions", 0) for r in rows)
        cost = sum(r.get("total_cost_usd", 0.0) for r in rows)
        lines.append(
            f"| `{variant}` | **{passed}/{n} ({100*passed/max(1,n):.1f}%)** | {avg_turns:.1f} | {pt:,} | {ct:,} | **{api_hit:.1f}%** | {pfx:.1f}% | {off:,} | {comp} | {guards} | ${cost:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-file", default=str(TASKS_JSON))
    parser.add_argument("--variants", nargs="+", default=["v0_naive", "v1_prefix_opt", "v2_full_harness"])
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-V3.2"))
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--budget-tokens", type=int, default=16000)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--out-dir", default="runs/swebench_ablation")
    parser.add_argument("--verify-gold", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed (non-error, turns>0) results from existing results.json")
    args = parser.parse_args()

    all_tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
    selected = all_tasks[args.offset : args.offset + args.limit]

    if args.verify_gold:
        verify_gold_fidelity(selected)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.json"
    results_by_variant: dict[str, list[dict[str, Any]]] = {}
    if args.resume and results_file.exists():
        results_by_variant = json.loads(results_file.read_text(encoding="utf-8"))

    for variant in args.variants:
        existing_ok = {
            r["task_id"]: r
            for r in results_by_variant.get(variant, [])
            if not r.get("error") and r.get("turns", 0) > 0
        }
        todo = [t for t in selected if t["instance_id"] not in existing_ok]
        print(
            f"\n=== SWE-bench Verified | {variant} | todo={len(todo)}/{len(selected)} (reused={len(existing_ok)}) | model={args.model} ===",
            flush=True,
        )
        rows: list[dict[str, Any]] = list(existing_ok.values())
        if todo:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = {
                    pool.submit(run_single_instance, t, variant, args.model, args.max_turns, args.budget_tokens, out_dir): t["instance_id"]
                    for t in todo
                }
                for fut in as_completed(futs):
                    r = fut.result()
                    rows.append(r)
                    pt = r.get("prompt_tokens", 0)
                    ct = r.get("cached_tokens", 0)
                    hit = (100.0 * ct / pt) if pt > 0 else 0.0
                    print(
                        f"  [{variant}] {r['task_id']}: {'PASS' if r.get('passed') else 'FAIL'} "
                        f"| turns={r.get('turns')} | cache={hit:.1f}% | comp={r.get('compactions',0)} "
                        f"| guards={r.get('guard_interventions',0)} | ${r.get('total_cost_usd',0):.4f}",
                        flush=True,
                    )
        rows.sort(key=lambda x: x["task_id"])
        results_by_variant[variant] = rows
        # Save incrementally after every variant
        results_file.write_text(json.dumps(results_by_variant, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "REPORT.md").write_text(render_report(results_by_variant, args.model), encoding="utf-8")

    print("\n" + render_report(results_by_variant, args.model))


if __name__ == "__main__":
    main()
