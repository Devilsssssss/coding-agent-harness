# coding-agent-harness

**A minimalist, transparent Python Coding Agent Harness focused on KV-Cache-preserving context engineering, failure-driven execution guardrails, and statistically rigorous `SWE-bench Verified` ablations — built from scratch with zero heavy frameworks and zero GPU cost.**

---

## Key Results (Official `SWE-bench Verified` — 24 Dev + 12 Blind Held-Out, 132 Total Runs)

![Ablation & Cost-Accuracy Pareto Frontier](docs/assets/ablation_pareto.png)

### 1. Dev Set Controlled Ablation (24 Frozen Tasks: 12 SymPy + 12 Django, `DeepSeek-V3.2`)

All 4 variants were evaluated on the **exact same 24 stratified official `SWE-bench Verified` instances**, using the **exact same model (`deepseek-ai/DeepSeek-V3.2`)**, **exact same 16K context budget / 12K compaction watermark** (zero strawman baseline), and **official `test_patch` + `FAIL_TO_PASS` / `PASS_TO_PASS` grading** (verified **24/24 = 100%** Gold Patch fidelity):

| Variant | Pass@1 | Avg Turns | Prompt Tokens | API Cached Tokens | **API Cache Hit (%)** | Compactions | Guards Fired | **Est. Cost (USD)\*** | **Est. Cost / Solved** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` *(FIFO rolling truncate)* | 6/24 (25.0%) | 32.0 | 6,734,527 | 5,006,848 | 74.3% | 110 | 0 | \$0.6734 | \$0.1122 |
| `v1_prefix_opt` *(+ Prefix-Preserving Epoch + ObservationPack)* | 6/24 (25.0%) | 32.0 | 5,362,659 | 4,466,176 | 83.3% | 30 | 0 | \$0.4205 (-37.6%) | \$0.0701 |
| `v2_full_harness` *(+ Static Loop/Verify/Rollback Guards)* | 6/24 (25.0%) | 32.0 | 5,307,539 | 4,435,584 | 83.6% | 26 | 0 | \$0.4130 (-38.7%) | \$0.0688 |
| **`v3_phase_driven`** *(Failure-Driven + Phase-Budget & Post-Green Stop)* | **12/24 (50.0%)** | **29.8** | **4,701,060** | **4,163,968** | **88.6%** | **19** | **54** *(42 phase, 10 stop, 1 verify, 1 rollback)* | **\$0.3104 (-53.9%)** | **\$0.0259 (-77.0%)** |

### 2. Blind Held-Out Validation & Small-Model Pareto Check (12 Strictly Disjoint Tasks, `dev_overlap = 0`)

To rule out in-sample overfitting from the Dev Failure Taxonomy, we froze **12 completely unseen `SWE-bench Verified` tasks** (6 SymPy + 6 Django, `data/swebench_heldout_12.json`) and evaluated `v0_naive` vs `v3_phase_driven` with **zero hyperparameter changes**, plus a ~4× cheaper smaller model (`Qwen/Qwen2.5-14B-Instruct`) for Pareto boundary testing:

| Variant (Model) | Pass@1 | Avg Turns | Prompt Tokens | API Cached Tokens | **API Cache Hit (%)** | Compactions | Guards Fired | **Est. Cost (USD)\*** | **Est. Cost / Solved** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` (`DeepSeek-V3.2`) | 4/12 (33.3%) | 32.0 | 3,131,558 | 2,264,320 | 72.3% | 58 | 0 | \$0.3332 | \$0.0833 |
| **`v3_phase_driven` (`DeepSeek-V3.2`)** | **8/12 (66.7%)** | **26.2** | **1,859,241** | **1,653,504** | **88.9%** | **6 (-89.7%)** | **34** | **\$0.1246 (-62.6%)** | **\$0.0156 (-81.3%)** |
| `v3_qwen14b` (`Qwen/Qwen2.5-14B-Instruct`) | 0/12 (0.0%) | 9.5 | 472,683 | 347,936 | 73.6% | 4 | 20 | \$0.0215 | — |

> \* **Cost Accounting Transparency**: `Est. Cost (USD)` is computed from API-billed `prompt_tokens`, `cached_tokens`, and `completion_tokens` using standard DeepSeek official cache pricing (`$0.28/M` uncached input, `$0.028/M` cached input, `$0.42/M` output) and `$0.07/$0.007/$0.14` per M for `Qwen2.5-14B`.

### Headline Findings
1. **Highly Significant Generalization Across 36 Official Tasks (`p = 0.00195`)**: Across all **36 tasks (24 Dev + 12 Blind Held-Out)**, `v3_phase_driven` doubled official `SWE-bench Verified` Pass@1 from **27.8% (10/36) → 55.6% (20/36)** with **+10 gained tasks and 0 regressions** (**exact two-sided McNemar test `p = 0.00195 < 0.002`**; Dev `+6/-0, p=0.03125`; Blind Held-Out `+4/-0`).
2. **Real Billed KV-Cache Hit Rate & 4.6× Cost Efficiency**: Prefix-Preserving Epoch Compaction + ObservationPack lifted billed API KV-Cache hit rate from **74.3% → 88.6%** (Dev) and **72.3% → 88.9%** (Held-Out), cut compactions by **83%–90%**, reduced total Est. Cost by **56.8%** (`$1.0066 → $0.4350`), and slashed Est. Cost per solved task by **78.4%** (`$0.1007 → $0.0218`).
3. **Honest Small-Model Pareto Boundary**: `Qwen2.5-14B-Instruct + V3` scored `0/12` (`$0.0215`), demonstrating empirically that while Harness optimization shifts capable models dramatically up-and-left on the Cost-Accuracy Pareto frontier, it cannot overcome a hard multi-file reasoning capability cliff in 14B models.

---

## Architecture (~950 lines of pure Python, zero agent frameworks)

```text
coding-agent-harness/
├── src/harness/
│   ├── config.py        # HarnessConfig, PricingConfig, V0/V1/V2/V3 presets
│   ├── llm.py           # OpenAI-compatible client, exact billed cached_tokens & CostLedger
│   ├── sandbox.py       # Host-driven LocalSandbox & DockerSandbox (stateful CWD, snapshots)
│   ├── tools.py         # 6-tool coding interface + ObservationPack giant-log offloading
│   ├── context.py       # Fair token-gated rolling_truncate vs prefix_preserving_epoch + reducer_model
│   ├── guards.py        # Clustered LoopGuard, VerifyGuard, Regression RollbackGuard, PhaseGuard, StopGuard
│   └── agent.py         # Transparent ReAct loop with streaming trajectory.jsonl & cancel_event
├── eval/
│   ├── run_swebench.py  # Official SWE-bench Verified git-worktree runner, gold-patch verifier, --resume
│   ├── harbor_adapter.py# Genuine Harbor 0.28+ BaseAgent (Scheme 1 host-driven Docker bridge)
│   ├── run_ablation.py  # Local 8-task fast ablation runner
│   └── bench_tasks.py   # Self-contained 8-task debugging suite with hidden tests
├── scripts/
│   ├── prepare_swebench24.py  # Freezes stratified 24-task SWE-bench Verified split
│   └── analyze_swebench.py    # Automated Failure Taxonomy & tool-usage diagnostics
├── tests/
│   └── test_harness_core.py   # 8 offline unit tests covering every architectural invariant
└── docs/
    └── FAILURE_TAXONOMY.md    # Detailed V0->V3 error analysis & Before/After trajectories
```

---

## Quickstart

```bash
# 1. Create isolated environment & run offline unit tests (8/8 pass in ~5s)
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
pytest -v

# 2. Configure API key (OpenAI-compatible: SiliconFlow / DeepSeek / OpenAI)
cp .env.example .env
# Edit .env with LLM_BASE_URL, LLM_API_KEY, LLM_MODEL

# 3. Verify official SWE-bench grader fidelity against gold patches
python -m eval.run_swebench --verify-gold --limit 2

# 4. Run controlled V0/V1/V2/V3 ablation with incremental resume
python -m eval.run_swebench --variants v0_naive v1_prefix_opt v2_full_harness v3_phase_driven --limit 24 --resume

# 5. Generate Failure Taxonomy diagnostics
python scripts/analyze_swebench.py runs/swebench24_main
```

### Harbor / Terminal-Bench Integration
`eval/harbor_adapter.py` implements Harbor 0.28+'s native `BaseAgent` using **Scheme 1 (host-driven Docker bridge)**: `<1s` cold start, stateful `cwd` across stateless `environment.exec()`, base64 LF-safe file writes, live per-turn `AgentContext` telemetry, and zero API key exposure inside containers.

---

## Limitations & Transparency

1. **Scope, Local Worktree Execution & Single-Trial Variance**: Results are evaluated on 24 Dev + 12 disjoint Blind Held-Out tasks from two pure-Python `SWE-bench Verified` repositories (`sympy/sympy` and `django/django`) using isolated git worktrees and official `test_patch` grading (verified **24/24 = 100%** Gold Patch fidelity), with `n=1` trial per task at `temperature=0.0`. This is a controlled pure-Python subset rather than the full 500-task official Docker leaderboard.
2. **Guard Attribution Honesty**: In `v2_full_harness`, the 3 static guards (`loop_guard`, `verify_guard`, `rollback_guard`) fired **0 times** (making `v2` functionally equivalent to `v1` on this split); in `v3_phase_driven`, 52 of 54 interventions came from the failure-driven `phase_guard` (42) and `post_green_stop_guard` (10), while `verify_guard` (1) and `rollback_guard` (1) acted as low-frequency safety nets.
3. **Remaining 12 Failures in V3**: After curing Analysis Paralysis (`empty_patch`: `18 → 5`), the remaining 12 failures split into **7 incorrect/partial patches** (genuine reasoning/domain complexity limits) and **5 residual empty patches** on harder multi-module issues.
4. **Inspiration & Attribution**: Minimalist tool-loop design is inspired by `SWE-agent/mini-swe-agent`; break-even prefix-preserving compaction and `ObservationPack` voucher offloading are inspired by NVIDIA Research's `SoL-Pi` and LLM Prefix Caching principles. All code in this repository is written from scratch.
