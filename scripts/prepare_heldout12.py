"""Freeze 12 strictly disjoint Blind Held-Out SWE-bench Verified tasks (6 SymPy + 6 Django)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PARQUET_PATH = Path("data/swebench_verified.parquet")
DEV_PATH = Path("data/swebench_verified_24.json")
OUT_PATH = Path("data/swebench_heldout_12.json")


def _parse_list(val) -> list[str]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        return json.loads(val)
    return list(val)


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    dev_ids = {r["instance_id"] for r in json.loads(DEV_PATH.read_text(encoding="utf-8"))}

    # Strictly disjoint remaining tasks
    rem = df[~df["instance_id"].isin(dev_ids)]

    # 6 SymPy (>=1.9, remaining after the 12 dev tasks)
    sy = rem[(rem["repo"] == "sympy/sympy") & (rem["version"].isin(["1.9", "1.10", "1.11", "1.12", "1.13"]))].sort_values("instance_id")
    sy_sel = sy.head(6)

    # 6 Django (4.2/5.0, stratified 2 easy + 3 medium + 1 hard)
    dj = rem[(rem["repo"] == "django/django") & (rem["version"].isin(["4.2", "5.0"]))].sort_values("instance_id")
    dj_sel = pd.concat(
        [
            dj[dj["difficulty"] == "<15 min fix"].head(2),
            dj[dj["difficulty"] == "15 min - 1 hour"].head(3),
            dj[dj["difficulty"] == "1-4 hours"].head(1),
        ],
        ignore_index=True,
    )

    combined = pd.concat([sy_sel, dj_sel], ignore_index=True)
    heldout_ids = set(combined["instance_id"])
    assert len(dev_ids & heldout_ids) == 0, "Leakage detected between Dev and Held-out!"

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

    OUT_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(records)} strictly disjoint Blind Held-Out tasks to {OUT_PATH} (dev_overlap=0)")
    print("By repo:", combined["repo"].value_counts().to_dict())
    print("By difficulty:", combined["difficulty"].value_counts().to_dict())
    print("IDs:", [r["instance_id"] for r in records])


if __name__ == "__main__":
    main()
