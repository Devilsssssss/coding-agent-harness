"""Automated Failure Taxonomy & Trajectory Analyzer for SWE-bench Verified ablation runs."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def inspect_task(traj_path: Path) -> dict:
    lines = [json.loads(ln) for ln in traj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tool_counts = Counter()
    write_debug_scripts = 0
    first_edit_turn = None
    for r in lines:
        for tc in r.get("tool_calls", []):
            name = tc["name"]
            tool_counts[name] += 1
            if name == "edit_file" and first_edit_turn is None:
                first_edit_turn = r["turn"]
            if name == "write_file":
                write_debug_scripts += 1
    return {
        "turns": len(lines),
        "tool_counts": dict(tool_counts),
        "write_debug_scripts": write_debug_scripts,
        "first_edit_turn": first_edit_turn,
        "last_msg": lines[-1].get("assistant_content", "")[:160] if lines else "",
    }


def main() -> None:
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/swebench24_main")
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))

    for variant, rows in data.items():
        n = len(rows)
        passed = [r for r in rows if r.get("passed")]
        empty_fail = [r for r in rows if not r.get("passed") and r.get("patch_lines", 0) == 0]
        edited_fail = [r for r in rows if not r.get("passed") and r.get("patch_lines", 0) > 0]
        edited_total = len(passed) + len(edited_fail)

        write_file_total = 0
        edit_file_total = 0
        search_total = 0
        bash_total = 0
        read_total = 0
        first_edits = []

        for r in rows:
            tp = run_dir / variant / f"{r['task_id']}.jsonl"
            if tp.exists():
                info = inspect_task(tp)
                tc = info["tool_counts"]
                write_file_total += tc.get("write_file", 0)
                edit_file_total += tc.get("edit_file", 0)
                search_total += tc.get("search_files", 0)
                bash_total += tc.get("bash", 0)
                read_total += tc.get("read_file", 0)
                if info["first_edit_turn"] is not None:
                    first_edits.append(info["first_edit_turn"])

        avg_first = (sum(first_edits) / len(first_edits)) if first_edits else 0.0
        print(f"=== {variant} (N={n}) ===")
        print(f"  Pass@1: {len(passed)}/{n} ({100*len(passed)/n:.1f}%)")
        print(f"  Failure Taxonomy: empty_patch (analysis paralysis)={len(empty_fail)} | edited_but_wrong={len(edited_fail)}")
        print(f"  Conditional Pass Rate given >=1 repo edit: {len(passed)}/{edited_total} ({100*len(passed)/max(1,edited_total):.1f}%)")
        print(f"  Tool calls: bash={bash_total}, read={read_total}, search={search_total}, write_file(scripts)={write_file_total}, edit_file={edit_file_total}")
        print(f"  Avg first edit_file turn: {avg_first:.1f} (count={len(first_edits)}/{n})")
        print()


if __name__ == "__main__":
    main()
