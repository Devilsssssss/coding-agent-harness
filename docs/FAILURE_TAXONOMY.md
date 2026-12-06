# Failure Taxonomy & Closed-Loop Harness Iteration (`SWE-bench Verified`, N=24)

This document records the exact empirical failure analysis that motivated the evolution from `v0_naive` → `v1_prefix_opt` → `v2_full_harness` → `v3_phase_driven`.

## 1. Quantitative Failure Taxonomy Across All 4 Variants

| Variant | Pass@1 | Empty-Patch Fail *(Analysis Paralysis)* | Edited-but-Wrong Fail | Conditional Pass Rate *(given >=1 repo edit)* | Avg First `edit_file` Turn | Temp Debug Scripts (`write_file`) | Real Repo Edits (`edit_file`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` | 6/24 (25.0%) | **18 / 24 (75.0%)** | 0 | 6/6 (100.0%) | 22.5 (8/24) | 78 | 11 |
| `v1_prefix_opt` | 6/24 (25.0%) | **17 / 24 (70.8%)** | 1 | 6/7 (85.7%) | 21.0 (11/24) | 66 | 16 |
| `v2_full_harness` | 6/24 (25.0%) | **15 / 24 (62.5%)** | 3 | 6/9 (66.7%) | 20.0 (10/24) | 61 | 19 |
| **`v3_phase_driven`** | **12/24 (50.0%)** | **5 / 24 (20.8%)** | 7 | 12/19 (63.2%) | **16.5 (20/24)** | **47 (-39.7%)** | **40 (+263%)** |

## 2. Root-Cause Diagnosis

1. **Why `v1_prefix_opt` Cut Cost by 37.6% Without Lifting Pass@1**:
   - Under fair same-watermark gating (12K token threshold on a 16K budget), `v0_naive` triggered **110** FIFO sliding-window evictions, repeatedly mutating the prompt prefix and dragging real API-billed KV-Cache hit rate down to **74.3%**.
   - `v1_prefix_opt` replaced FIFO eviction with discrete **Append-Only Epoch Compaction** + **ObservationPack** (offloading 782K chars of noisy test/file output), dropping compactions to **30 (-72.7%)**, lifting real KV-Cache hit rate to **83.3%**, and cutting cost from **\$0.6734 → \$0.4205**.
   - However, accuracy remained `6/24` because the primary accuracy bottleneck was **not** context overflow — it was behavioral.

2. **Why `v2_full_harness` Static Guards Fired 0 Times**:
   - Static `VerifyGuard` (intercepting premature `finish`) and `RollbackGuard` (reverting test regressions) only activate **after** the agent edits repository source files or attempts to finish.
   - Trajectory inspection revealed **Analysis Paralysis**: on 15/24 tasks, `DeepSeek-V3.2` spent 20–32 turns calling `search_files`, `read_file`, and writing temporary reproduction scripts (`write_file`), never committing an `edit_file` patch to the repository before hitting `max_turns=32`.
   - Crucially, whenever the model *did* commit a repository edit, its conditional pass rate was **66.7%–100.0%**.

3. **How `v3_phase_driven` Closed the Loop (Statistically Significant `p = 0.03125`)**:
   - **`Phase-Budget Guard`**: Tracks tracked repository edits (`edit_file`) separately from exploratory scripts (`write_file`). At turn milestones (10 / 18 / 24), if 0 repository edits exist, injects a phase-transition directive forcing the agent to commit its best targeted fix and test it.
   - **`Post-Green Stop Guard`**: Once a repository edit is verified by a passing test suite (`exit_code=0`), prompts immediate `finish(summary=...)` instead of running redundant checks.
   - **Result**:
     - Empty-patch failures collapsed from **18 → 5 (-72.2%)**.
     - **6 previously failed tasks flipped to PASS with 0 regressions**:
       `django__django-15741`, `django__django-15814`, `sympy__sympy-22456`, `sympy__sympy-22714`, `sympy__sympy-22914`, `sympy__sympy-23262`.
     - Exact two-sided McNemar test: `b = 6, c = 0 ⇒ p = 0.03125 < 0.05`.
     - Example single-task efficiency gain: `sympy__sympy-21847` dropped from `32 turns / \$0.0333` (`v0`) to **`15 turns / \$0.0071` (`v3`, -78.7% cost)** while passing all official tests.
