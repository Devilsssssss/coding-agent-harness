"""Controlled apples-to-apples ablation runner and Markdown report generator."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from eval.bench_tasks import TASKS, BenchTask, materialize_task
from harness.agent import CodingAgent
from harness.config import HarnessConfig
from harness.llm import OpenAICompatibleClient
from harness.sandbox import LocalSandbox


def _load_dotenv_if_needed() -> None:
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[1] / ".env",
        Path(r"f:\找实习\tau2-agent-opt\.env"),
    ]
    for p in candidates:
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


def _make_config(variant: str, model: str, max_turns: int, budget_tokens: int) -> HarnessConfig:
    common = dict(model=model, max_turns=max_turns, context_budget_tokens=budget_tokens)
    if variant == "v0_naive":
        return HarnessConfig.v0_naive(**common)
    if variant == "v1_prefix_opt":
        return HarnessConfig.v1_prefix_opt(**common)
    if variant == "v2_full_harness":
        return HarnessConfig.v2_full_harness(**common)
    raise ValueError(f"Unknown variant: {variant}")


def run_single_task(
    task: BenchTask,
    variant: str,
    model: str,
    max_turns: int,
    budget_tokens: int,
    out_dir: Path,
) -> dict[str, Any]:
    cfg = _make_config(variant, model, max_turns, budget_tokens)
    workdir = Path(tempfile.mkdtemp(prefix=f"bench_{variant}_{task.task_id}_"))
    sb = LocalSandbox(workdir)
    t0 = time.perf_counter()
    try:
        materialize_task(task, workdir, include_hidden=False)
        llm = OpenAICompatibleClient(default_model=cfg.model, pricing=cfg.pricing)
        agent = CodingAgent(llm=llm, sandbox=sb, config=cfg)
        traj_path = out_dir / variant / f"{task.task_id}.jsonl"
        res = agent.run(task.prompt, task_id=task.task_id, trajectory_path=traj_path)

        # Inject hidden grading tests AFTER agent finishes and run pytest cleanly
        hidden_path = workdir / task.hidden_test_file
        hidden_path.write_text(task.hidden_test_code, encoding="utf-8")
        grade = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        passed = grade.returncode == 0
        summary = res.to_summary_dict()
        summary["passed"] = passed
        summary["grade_returncode"] = grade.returncode
        summary["grade_tail"] = (grade.stdout + "\n" + grade.stderr).strip()[-400:]
        summary["wall_time_s"] = round(time.perf_counter() - t0, 2)
        return summary
    except Exception as exc:
        return {
            "task_id": task.task_id,
            "config_name": variant,
            "passed": False,
            "error": str(exc),
            "turns": 0,
            "total_tokens": 0,
            "mean_prefix_reuse_ratio": 0.0,
            "total_cost_usd": 0.0,
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        sb.close()
        shutil.rmtree(workdir, ignore_errors=True)


def render_report(results_by_variant: dict[str, list[dict[str, Any]]], model: str) -> str:
    lines = [
        f"# Controlled Ablation Report (`{model}`)",
        "",
        "| Variant | Pass@1 | Avg Turns | Prompt Tokens | API Cached Tokens | API Cache Hit (%) | Prefix Reuse (%) | Offloaded Chars | Guards | Est. Cost (USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, rows in results_by_variant.items():
        n = len(rows)
        passed = sum(1 for r in rows if r.get("passed"))
        avg_turns = sum(r.get("turns", 0) for r in rows) / max(1, n)
        prompt_toks = sum(r.get("prompt_tokens", 0) for r in rows)
        cached_toks = sum(r.get("cached_tokens", 0) for r in rows)
        api_hit = (100.0 * cached_toks / prompt_toks) if prompt_toks > 0 else 0.0
        avg_prefix = 100.0 * sum(r.get("mean_prefix_reuse_ratio", 0.0) for r in rows) / max(1, n)
        offloaded = sum(r.get("offloaded_chars", 0) for r in rows)
        guards = sum(r.get("guard_interventions", 0) for r in rows)
        cost = sum(r.get("total_cost_usd", 0.0) for r in rows)
        lines.append(
            f"| `{variant}` | **{passed}/{n} ({100*passed/max(1,n):.1f}%)** | {avg_turns:.1f} | {prompt_toks:,} | {cached_toks:,} | **{api_hit:.1f}%** | {avg_prefix:.1f}% | {offloaded:,} | {guards} | ${cost:.4f} |"
        )

    lines.append("")
    lines.append("## Per-Task Matrix")
    variants = list(results_by_variant.keys())
    header = "| Task | " + " | ".join(variants) + " |"
    sep = "|---|" + "|".join(["---"] * len(variants)) + "|"
    lines.extend([header, sep])
    task_ids = [t.task_id for t in TASKS if any(r["task_id"] == t.task_id for rows in results_by_variant.values() for r in rows)]
    for tid in task_ids:
        cells = []
        for v in variants:
            row = next((r for r in results_by_variant[v] if r["task_id"] == tid), None)
            if not row:
                cells.append("-")
            else:
                mark = "PASS" if row.get("passed") else "FAIL"
                pt = row.get("prompt_tokens", 0)
                ct = row.get("cached_tokens", 0)
                hit = (100.0 * ct / pt) if pt > 0 else 0.0
                cells.append(f"{mark} ({row.get('turns',0)}t, {hit:.0f}% cache)")
        lines.append(f"| `{tid}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    _load_dotenv_if_needed()
    parser = argparse.ArgumentParser(description="Run controlled Coding Agent Harness ablations.")
    parser.add_argument("--variants", nargs="+", default=["v0_naive", "v1_prefix_opt", "v2_full_harness"])
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-V3.2"))
    parser.add_argument("--limit", type=int, default=len(TASKS))
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--budget-tokens", type=int, default=16000)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--out-dir", default="runs/ablation_latest")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_tasks = TASKS[: args.limit]
    results_by_variant: dict[str, list[dict[str, Any]]] = {}

    for variant in args.variants:
        print(f"\n=== Running {variant} ({len(selected_tasks)} tasks, model={args.model}) ===", flush=True)
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {
                pool.submit(run_single_task, t, variant, args.model, args.max_turns, args.budget_tokens, out_dir): t.task_id
                for t in selected_tasks
            }
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                status = "PASS" if r.get("passed") else "FAIL"
                print(
                    f"  [{variant}] {r['task_id']}: {status} | turns={r.get('turns')} "
                    f"| toks={r.get('total_tokens')} | pfx={100*r.get('mean_prefix_reuse_ratio',0):.1f}% "
                    f"| guards={r.get('guard_interventions',0)}",
                    flush=True,
                )
        rows.sort(key=lambda x: x["task_id"])
        results_by_variant[variant] = rows

    (out_dir / "results.json").write_text(json.dumps(results_by_variant, indent=2, ensure_ascii=False), encoding="utf-8")
    report = render_report(results_by_variant, args.model)
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
