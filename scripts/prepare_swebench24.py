"""Freeze a stratified 24-task Python 3.11-compatible SWE-bench Verified subset (12 SymPy + 12 Django)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PARQUET_PATH = Path("data/swebench_verified.parquet")
OUT_PATH = Path("data/swebench_verified_24.json")


def _parse_list(val) -> list[str]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        return json.loads(val)
    return list(val)


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)

    # 12 SymPy tasks (versions >= 1.9, stratified: 4 easy + 8 medium)
    sy = df[(df["repo"] == "sympy/sympy") & (df["version"].isin(["1.9", "1.10", "1.11", "1.12", "1.13"]))].sort_values("instance_id")
    sy_easy = sy[sy["difficulty"] == "<15 min fix"].head(4)
    sy_med = sy[sy["difficulty"] == "15 min - 1 hour"].head(8)
    sy_sel = pd.concat([sy_easy, sy_med], ignore_index=True)

    # 12 Django tasks (versions 4.2 / 5.0, stratified: 4 easy + 6 medium + 2 hard)
    dj = df[(df["repo"] == "django/django") & (df["version"].isin(["4.2", "5.0"]))].sort_values("instance_id")
    dj_easy = dj[dj["difficulty"] == "<15 min fix"].head(4)
    dj_med = dj[dj["difficulty"] == "15 min - 1 hour"].head(6)
    dj_hard = dj[dj["difficulty"] == "1-4 hours"].head(2)
    dj_sel = pd.concat([dj_easy, dj_med, dj_hard], ignore_index=True)

    combined = pd.concat([sy_sel, dj_sel], ignore_index=True)
    records = []
    for _, row in combined.iterrows():
        records.append(
            {
                "instance_id": row["instance_id"],
                "repo": row["repo"],
                "version": row["version"],
                "difficulty": row["difficulty"],
                "base_commit": row["base_commit"],
                "problem_statement": row["problem_statement"],
                "test_patch": row["test_patch"],
                "gold_patch": row["patch"],
                "FAIL_TO_PASS": _parse_list(row["FAIL_TO_PASS"]),
                "PASS_TO_PASS": _parse_list(row["PASS_TO_PASS"]),
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(records)} frozen SWE-bench Verified tasks to {OUT_PATH}")
    print("By repo:", combined["repo"].value_counts().to_dict())
    print("By difficulty:", combined["difficulty"].value_counts().to_dict())


if __name__ == "__main__":
    main()
