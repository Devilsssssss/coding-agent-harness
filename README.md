<div align="center">

# coding-agent-harness

**Minimalist, transparent Python Coding Agent Harness with KV-Cache-preserving context engineering, failure-driven execution guardrails, and statistically rigorous `SWE-bench Verified` ablations.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-8%20passed-brightgreen.svg?style=flat-square)](tests/test_harness_core.py)
[![SWE-bench Verified](https://img.shields.io/badge/SWE--bench%20Verified-27.8%25%20%E2%86%92%2055.6%25%20(p%3D0.00195)-2563eb.svg?style=flat-square)](#-key-results-official-swe-bench-verified)
[![Zero GPU](https://img.shields.io/badge/GPU-0%20required-10b981.svg?style=flat-square)](#-quickstart)

**English** | [简体中文](README_ZH.md)

</div>

---

## Why This Project?

Most open-source Coding Agent repos either wrap opaque frameworks (LangChain / LangGraph) or report a single headline score without controlled ablations. **`coding-agent-harness`** is a ~950-line, zero-framework Python runtime built from scratch to answer two concrete engineering questions on real `SWE-bench Verified` repositories:

1. **Prefix-Cache Efficiency**: Under the *exact same* token budget and compaction watermark (no strawman baseline), how much does **Append-Only Prefix-Preserving Epoch Compaction + ObservationPack** lift real API-billed KV-Cache hit rate and cut cost?
2. **Failure-Driven Accuracy**: When static guardrails fail to lift Pass@1, can systematic **Failure Taxonomy** + targeted phase/stop guardrails double Pass@1 — and **generalize to a strictly disjoint Blind Held-Out test set**?

---

## Key Results (Official `SWE-bench Verified`)

![Ablation & Cost-Accuracy Pareto Frontier](docs/assets/ablation_pareto.png)

> **Evaluation Protocol**: 36 official `SWE-bench Verified` instances (**24 Dev + 12 strictly disjoint Blind Held-Out**, `dev_overlap = 0`) across `sympy/sympy` and `django/django`. Every variant uses the **exact same model (`deepseek-ai/DeepSeek-V3.2`)**, **exact same 16K context budget / 12K compaction watermark**, isolated git worktrees, and official `test_patch` + `FAIL_TO_PASS` / `PASS_TO_PASS` grading (verified **24/24 = 100%** Gold Patch fidelity on Dev; 132 total runs, 0 infrastructure errors).

### 1. Dev Set Controlled Ablation (N = 24: 12 SymPy + 12 Django)

| Variant | **Pass@1** | Avg Turns | Prompt Tokens | API Cached Tokens | **API Cache Hit** | Compactions | Guards Fired | **Est. Cost (USD)\*** | **Est. Cost / Solved** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` *(FIFO rolling truncate)* | 6/24 (25.0%) | 32.0 | 6,734,527 | 5,006,848 | 74.3% | 110 | 0 | \$0.6734 | \$0.1122 |
| `v1_prefix_opt` *(+ Epoch Compaction + ObservationPack)* | 6/24 (25.0%) | 32.0 | 5,362,659 | 4,466,176 | 83.3% | 30 | 0 | \$0.4205 (-37.6%) | \$0.0701 |
| `v2_full_harness` *(+ Static Loop/Verify/Rollback)* | 6/24 (25.0%) | 32.0 | 5,307,539 | 4,435,584 | 83.6% | 26 | 0 | \$0.4130 (-38.7%) | \$0.0688 |
| **`v3_phase_driven`** *(+ Phase-Budget & Post-Green Stop)* | **12/24 (50.0%)** | **29.8** | **4,701,060** | **4,163,968** | **88.6%** | **19** | **54** *(42 phase, 10 stop, 1 verify, 1 rollback)* | **\$0.3104 (-53.9%)** | **\$0.0259 (-77.0%)** |

### 2. Blind Held-Out Validation & Small-Model Pareto Boundary (N = 12, `dev_overlap = 0`)

Zero code or hyperparameter changes from Dev:

| Variant (Model) | **Pass@1** | Avg Turns | Prompt Tokens | API Cached Tokens | **API Cache Hit** | Compactions | Guards Fired | **Est. Cost (USD)\*** | **Est. Cost / Solved** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` (`DeepSeek-V3.2`) | 4/12 (33.3%) | 32.0 | 3,131,558 | 2,264,320 | 72.3% | 58 | 0 | \$0.3332 | \$0.0833 |
| **`v3_phase_driven` (`DeepSeek-V3.2`)** | **8/12 (66.7%)** | **26.2** | **1,859,241** | **1,653,504** | **88.9%** | **6 (-89.7%)** | **34** | **\$0.1246 (-62.6%)** | **\$0.0156 (-81.3%)** |
| `v3_qwen14b` (`Qwen/Qwen2.5-14B-Instruct`) | 0/12 (0.0%) | 9.5 | 472,683 | 347,936 | 73.6% | 4 | 20 | \$0.0215 | — |

> \* **Cost Accounting**: `Est. Cost (USD)` is computed from API-billed `prompt_tokens`, `cached_tokens`, and `completion_tokens` using DeepSeek official cache pricing (`$0.28/M` uncached input, `$0.028/M` cached input, `$0.42/M` output) and `$0.07/$0.007/$0.14` per M for `Qwen2.5-14B`.

### Headline Findings
1. **Statistically Significant Generalization (`N = 36`, `p = 0.00195`)**: Across all 36 official tasks (24 Dev + 12 Blind Held-Out), `v3_phase_driven` doubled Pass@1 from **27.8% (10/36) → 55.6% (20/36)** with **+10 gained tasks and 0 regressions** (exact two-sided McNemar `p = 0.00195 < 0.002`; Dev `+6/-0, p = 0.03125`; Blind Held-Out `+4/-0`).
2. **Real Billed KV-Cache Gain & 4.6× Cost Efficiency**: Prefix-Preserving Epoch Compaction + ObservationPack lifted real API KV-Cache hit rate from **74.3% → 88.6%** (Dev) and **72.3% → 88.9%** (Held-Out), cut compactions by **83%–90%**, reduced total Est. Cost by **56.8%** (`$1.0066 → $0.4350`), and slashed Est. Cost per solved task by **78.4%** (`$0.1007 → $0.0218`).
3. **Closed-Loop Failure Taxonomy**: Trajectory analysis (`docs/FAILURE_TAXONOMY.md`) revealed that **83%–100% of V0–V2 failures were "Analysis Paralysis"** (0 repo edits before Turn 32, despite 67%–100% conditional pass rate once edited). `Phase-Budget Guard` + `Post-Green Stop Guard` slashed empty-patch failures from **75.0% → 20.8%**.
4. **Honest Small-Model Pareto Boundary**: `Qwen2.5-14B-Instruct + V3` scored `0/12` (`$0.0215`), confirming that Harness optimization shifts capable models dramatically up-and-left on the Pareto frontier but cannot overcome a hard multi-file reasoning capability cliff in 14B models.

---

## Architecture

```mermaid
flowchart LR
    U[Task Prompt] --> A[CodingAgent ReAct Loop]
    A --> C[ContextManager<br/>Append-Only + Break-Even Epoch Compaction]
    C --> L[LLMClient + CostLedger<br/>Exact Billed cached_tokens]
    L --> T[ToolExecutor + ObservationPack<br/>6 Tools + Giant-Log Offloading]
    T --> S[Host-Driven Sandbox<br/>LocalSandbox / DockerSandbox / Harbor]
    T --> G[GuardSuite<br/>Phase / Stop / Verify / Rollback / Loop]
    G --> A
```

```text
coding-agent-harness/
├── src/harness/
│   ├── config.py        # HarnessConfig, PricingConfig, V0/V1/V2/V3 presets
│   ├── llm.py           # OpenAI-compatible client, exact billed cached_tokens & CostLedger
│   ├── sandbox.py       # Host-driven LocalSandbox & DockerSandbox (stateful CWD, snapshots)
│   ├── tools.py         # 6-tool coding interface + ObservationPack giant-log offloading
│   ├── context.py       # Fair token-gated rolling_truncate vs prefix_preserving_epoch + reducer_model
│   ├── guards.py        # PhaseGuard, Post-Green StopGuard, VerifyGuard, Regression RollbackGuard, LoopGuard
│   └── agent.py         # Transparent ReAct loop with streaming trajectory.jsonl & cancel_event
├── eval/
│   ├── run_swebench.py  # Official SWE-bench Verified git-worktree runner, gold-patch verifier, --resume
│   ├── harbor_adapter.py# Native Harbor 0.28+ BaseAgent (Scheme 1 host-driven Docker bridge)
│   ├── run_ablation.py  # Local 8-task fast ablation runner
│   └── bench_tasks.py   # Self-contained 8-task debugging suite with hidden tests
├── scripts/
│   ├── prepare_swebench24.py  # Freezes stratified 24-task Dev split
│   ├── prepare_heldout12.py   # Freezes strictly disjoint 12-task Blind Held-Out split
│   ├── analyze_swebench.py    # Automated Failure Taxonomy & tool-usage diagnostics
│   └── plot_pareto.py         # Generates ablation & Cost-Accuracy Pareto chart
├── tests/
│   └── test_harness_core.py   # 8 offline unit tests covering every architectural invariant
└── docs/
    ├── FAILURE_TAXONOMY.md    # Detailed V0->V3 error analysis & Before/After trajectories
    └── assets/ablation_pareto.png
```

---

## Quickstart

```bash
# 1. Create virtual environment & run offline unit tests (8/8 pass in ~5s)
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
pytest -v

# 2. Configure OpenAI-compatible API key (SiliconFlow / DeepSeek / OpenAI)
cp .env.example .env

# 3. Verify official SWE-bench grader fidelity against gold patches
python -m eval.run_swebench --verify-gold --limit 24

# 4. Run controlled V0/V1/V2/V3 ablation with incremental resume
python -m eval.run_swebench --variants v0_naive v1_prefix_opt v2_full_harness v3_phase_driven --limit 24 --resume

# 5. Run Blind Held-Out evaluation & generate Pareto chart
python -m eval.run_swebench --tasks-file data/swebench_heldout_12.json --variants v0_naive v3_phase_driven --limit 12 --out-dir runs/swebench12_heldout --resume
python scripts/plot_pareto.py
```

---

## Limitations & Transparency

1. **Scope & Single-Trial Variance**: Evaluated on 36 official tasks (24 Dev + 12 Blind Held-Out) from two pure-Python `SWE-bench Verified` repositories (`sympy/sympy`, `django/django`) via isolated git worktrees with `n=1` at `temperature=0.0` (verified **24/24 = 100%** Gold Patch fidelity on Dev). This is a controlled pure-Python subset rather than the full 500-task official Docker leaderboard.
2. **Honest Guard Attribution**: In `v2_full_harness`, the 3 static guards (`loop_guard`, `verify_guard`, `rollback_guard`) fired **0 times**; in `v3_phase_driven` (Dev), 52 of 54 interventions came from `phase_guard` (42) and `post_green_stop_guard` (10), while `verify_guard` (1) and `rollback_guard` (1) acted as low-frequency safety nets.
3. **Inspiration & Attribution**: Minimalist tool-loop design is inspired by `SWE-agent/mini-swe-agent`; break-even prefix-preserving compaction and `ObservationPack` voucher offloading are inspired by NVIDIA Research's `SoL-Pi` and LLM Prefix Caching principles. All code in this repository is written from scratch.
