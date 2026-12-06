<div align="center">

# coding-agent-harness

**纯 Python 从零手写的极简 Coding Agent Harness：聚焦 KV-Cache 前缀保护上下文工程、错题驱动执行守卫，以及严格同口径的 `SWE-bench Verified` 消融评测。**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-8%20passed-brightgreen.svg?style=flat-square)](tests/test_harness_core.py)
[![SWE-bench Verified](https://img.shields.io/badge/SWE--bench%20Verified-27.8%25%20%E2%86%92%2055.6%25%20(p%3D0.00195)-2563eb.svg?style=flat-square)](#-核心实验结果官方-swe-bench-verified)
[![Zero GPU](https://img.shields.io/badge/GPU-0%20显卡依赖-10b981.svg?style=flat-square)](#-快速开始)

[English](README.md) | **简体中文**

</div>

---

## 为什么做这个项目？

市面上大多数 Coding Agent 仓库要么重度封装黑盒框架（LangChain / LangGraph），要么只展示单个最终分数、缺少严格的控制变量消融实验。**`coding-agent-harness`** 是一个仅约 **950 行纯 Python**、零重型框架依赖、**零 GPU 成本**的自研 Agent 运行时，专门围绕真实 `SWE-bench Verified` 大仓库回答两个硬核工程问题：

1. **前缀缓存与长程降本**：在**完全相同的 Token 预算与触发水位线**下（彻底杜绝“稻草人基线”），**Append-Only 前缀保护离散压缩 + ObservationPack 大日志外置**能让真实 API 计费 KV-Cache 命中率提升多少、总成本下降多少？
2. **错题归因驱动的真实提点**：当常规静态守卫无法拉升 Pass@1 时，通过系统化的 **Failure Taxonomy（错题归因）** 设计针对性机制，能否把通过率翻倍——并在**严格互斥的全新盲测集（Blind Held-Out）**上复现？

---

## 核心实验结果（官方 `SWE-bench Verified`）

![消融实验与 Cost-Accuracy 帕累托前沿](docs/assets/ablation_pareto.png)

> **评测协议**：从官方 `SWE-bench Verified` 选取 **36 道纯 Python 真题**（**24 题 Dev + 12 题严格互斥 Blind Held-Out**，`dev_overlap = 0`），覆盖 `sympy/sympy` 与 `django/django`。所有对照组统一采用 **`deepseek-ai/DeepSeek-V3.2`**、**完全相同的 16K 上下文预算 / 12K 压缩水位线**、独立 `git worktree` 隔离环境，并严格应用官方 `test_patch` 与 `FAIL_TO_PASS` / `PASS_TO_PASS` 测试集判分（Dev 集 **24/24 = 100%** 通过 Gold Patch 保真度校验；总计 132 次运行，0 基础设施异常）。

### 1. Dev 集受控消融（N = 24：12 SymPy + 12 Django）

| 对照组 | **官方 Pass@1** | 平均轮次 | Prompt Tokens | API 缓存 Tokens | **真实 API 缓存命中率** | 压缩次数 | Guard 触发 | **等价估算成本 (USD)\*** | **单题解出成本** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` *(同水位线 FIFO 滚动截断)* | 6/24 (25.0%) | 32.0 | 6,734,527 | 5,006,848 | 74.3% | 110 | 0 | \$0.6734 | \$0.1122 |
| `v1_prefix_opt` *(+前缀保护离散压缩 + ObservationPack)* | 6/24 (25.0%) | 32.0 | 5,362,659 | 4,466,176 | 83.3% | 30 | 0 | \$0.4205 (-37.6%) | \$0.0701 |
| `v2_full_harness` *(+静态 Loop/Verify/Rollback 守卫)* | 6/24 (25.0%) | 32.0 | 5,307,539 | 4,435,584 | 83.6% | 26 | 0 | \$0.4130 (-38.7%) | \$0.0688 |
| **`v3_phase_driven`** *(+阶段预算 & 通过即停守卫)* | **12/24 (50.0%)** | **29.8** | **4,701,060** | **4,163,968** | **88.6%** | **19** | **54** *(42 phase, 10 stop, 1 verify, 1 rollback)* | **\$0.3104 (-53.9%)** | **\$0.0259 (-77.0%)** |

### 2. Blind Held-Out 盲测验证与小模型帕累托边界（N = 12，`dev_overlap = 0`）

**未修改一行代码或超参**，直接在 12 道从未看过的官方真题上验证泛化性，并补充约 4 倍便宜的小模型（`Qwen/Qwen2.5-14B-Instruct`）做帕累托边界测试：

| 对照组（底座模型） | **官方 Pass@1** | 平均轮次 | Prompt Tokens | API 缓存 Tokens | **真实 API 缓存命中率** | 压缩次数 | Guard 触发 | **等价估算成本 (USD)\*** | **单题解出成本** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_naive` (`DeepSeek-V3.2`) | 4/12 (33.3%) | 32.0 | 3,131,558 | 2,264,320 | 72.3% | 58 | 0 | \$0.3332 | \$0.0833 |
| **`v3_phase_driven` (`DeepSeek-V3.2`)** | **8/12 (66.7%)** | **26.2** | **1,859,241** | **1,653,504** | **88.9%** | **6 (-89.7%)** | **34** | **\$0.1246 (-62.6%)** | **\$0.0156 (-81.3%)** |
| `v3_qwen14b` (`Qwen/Qwen2.5-14B-Instruct`) | 0/12 (0.0%) | 9.5 | 472,683 | 347,936 | 73.6% | 4 | 20 | \$0.0215 | — |

> \* **成本核算口径**：`Est. Cost (USD)` 基于 API 接口返回的真实计费 `prompt_tokens`、`cached_tokens` 与 `completion_tokens`，按 DeepSeek 官方缓存定价（未命中输入 `$0.28/M`、缓存命中 `$0.028/M`、输出 `$0.42/M`）与 `Qwen2.5-14B`（`$0.07/$0.007/$0.14` per M）统一折算。

### 核心结论
1. **36 题合并极显著泛化提点（`p = 0.00195`）**：合并 24 题 Dev + 12 题 Blind Held-Out，官方 Pass@1 从 **27.8%（10/36）翻倍至 55.6%（20/36）**，**净翻红 +10 题、0 题回退**（精确双侧 McNemar 检验 `p = 0.00195 < 0.002`；其中 Dev `+6/-0, p = 0.03125`，Blind Held-Out `+4/-0` 完美复现翻倍趋势）。
2. **真实 API 缓存命中飙升与 4.6× 性价比提升**：前缀保护离散压缩 + ObservationPack 将真实计费 KV-Cache 命中率从 **74.3% → 88.6%**（Dev）和 **72.3% → 88.9%**（Held-Out），破坏前缀的压缩次数骤降 **83%~90%**，总成本下降 **56.8%**（`\$1.0066 → \$0.4350`），**单题解出成本下降 78.4%**（`\$0.1007 → \$0.0218`）。
3. **错题归因驱动的闭环迭代**：针对 V0~V2 的轨迹归因（详见 [`docs/FAILURE_TAXONOMY.md`](docs/FAILURE_TAXONOMY.md)）发现，**83%~100% 的失败源于“分析瘫痪（Analysis Paralysis）”**——32 轮结束仍未调用 `edit_file`，而只要真的编辑了源码，条件通过率高达 67%~100%。据此设计的 `Phase-Budget Guard` + `Post-Green Stop Guard` 将空补丁失败率从 **75.0% 压低至 20.8%**。
4. **诚实的小模型帕累托边界**：`Qwen2.5-14B-Instruct + V3` 虽成本极低（`\$0.0215`），但在复杂多文件仓库上得分 `0/12`，实证表明 Harness 优化能大幅把具备基础推理能力的模型推向帕累托前沿左上方，但无法跨越 14B 小模型的多文件代码推理能力悬崖。

---

## 系统架构

```mermaid
flowchart LR
    U[任务指令] --> A[CodingAgent ReAct 微内核]
    A --> C[ContextManager<br/>Append-Only + 盈亏平衡离散压缩]
    C --> L[LLMClient + CostLedger<br/>精确计费 cached_tokens 账本]
    L --> T[ToolExecutor + ObservationPack<br/>6 工具接口 + 超大日志凭证外置]
    T --> S[宿主机驱动沙箱<br/>LocalSandbox / DockerSandbox / Harbor]
    T --> G[GuardSuite 守卫套件<br/>阶段预算 / 通过即停 / 验证 / 回归回滚 / 死循环]
    G --> A
```

```text
coding-agent-harness/
├── src/harness/
│   ├── config.py        # HarnessConfig、定价配置与 V0/V1/V2/V3 消融预设
│   ├── llm.py           # OpenAI 兼容客户端、真实 cached_tokens 解析与 CostLedger
│   ├── sandbox.py       # 宿主机驱动 LocalSandbox & DockerSandbox（CWD 保持、快照回滚）
│   ├── tools.py         # 6 工具编程接口 + ObservationPack 超大日志外置
│   ├── context.py       # 同水位线公平滚动截断 vs 前缀保护离散压缩 + reducer_model 摘要
│   ├── guards.py        # PhaseGuard、Post-Green StopGuard、VerifyGuard、测试回归 RollbackGuard、聚类 LoopGuard
│   └── agent.py         # 极简透明 ReAct 循环（支持每轮实时流式落盘与优雅取消）
├── eval/
│   ├── run_swebench.py  # 官方 SWE-bench Verified worktree 评测器、Gold Patch 校验与 --resume 续跑
│   ├── harbor_adapter.py# 原生 Harbor 0.28+ BaseAgent 适配器（Scheme 1 宿主机驱动 Docker 桥接）
│   ├── run_ablation.py  # 本地 8 题快速消融运行器
│   └── bench_tasks.py   # 自包含 8 题多文件调试基准（含隐藏测试）
├── scripts/
│   ├── prepare_swebench24.py  # 冻结 24 题分层 Dev 集
│   ├── prepare_heldout12.py   # 冻结 12 题严格互斥 Blind Held-Out 集
│   ├── analyze_swebench.py    # 自动化 Failure Taxonomy 与工具调用诊断
│   └── plot_pareto.py         # 自动绘制双面板消融与帕累托前沿图
├── tests/
│   └── test_harness_core.py   # 8 项离线架构不变式单元测试
└── docs/
    ├── FAILURE_TAXONOMY.md    # 详细 V0->V3 错题归因分析
    └── assets/ablation_pareto.png
```

---

## 快速开始

```bash
# 1. 创建虚拟环境并运行全部离线单元测试（8/8 通过，约 5 秒）
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
pytest -v

# 2. 配置 OpenAI 兼容 API Key（支持 SiliconFlow / DeepSeek / OpenAI）
cp .env.example .env

# 3. 校验官方 SWE-bench 判分器 Gold Patch 保真度（24/24 = 100%）
python -m eval.run_swebench --verify-gold --limit 24

# 4. 运行 Dev 24 题受控消融（支持 --resume 断点续跑）
python -m eval.run_swebench --variants v0_naive v1_prefix_opt v2_full_harness v3_phase_driven --limit 24 --resume

# 5. 运行 Blind Held-Out 12 题盲测并生成帕累托曲线图
python -m eval.run_swebench --tasks-file data/swebench_heldout_12.json --variants v0_naive v3_phase_driven --limit 12 --out-dir runs/swebench12_heldout --resume
python scripts/plot_pareto.py
```

---

## 局限性与透明声明

1. **评测范围与单次采样**：本文在 `SWE-bench Verified` 两个纯 Python 仓库（`sympy/sympy`、`django/django`）的 36 道官方真题（24 Dev + 12 Blind Held-Out）上使用本地隔离 `git worktree` 进行 `n=1`（`temperature=0.0`）评测（Dev 集 24/24 Gold Patch 校验通过），属于受控纯 Python 子集评测，不等同于官方全量 500 题 Docker 榜单。
2. **诚实的 Guard 归因**：在 `v2_full_harness` 中，3 个静态守卫（`loop_guard` / `verify_guard` / `rollback_guard`）触发次数均为 **0**；在 `v3_phase_driven`（Dev）的 54 次干预中，52 次来自错题驱动的 `phase_guard`（42 次）与 `post_green_stop_guard`（10 次），`verify_guard`（1 次）与 `rollback_guard`（1 次）主要作为低频兜底安全网。
3. **启发与引用**：极简工具循环范式受 `SWE-agent/mini-swe-agent` 启发；盈亏平衡前缀保护压缩与 `ObservationPack` 凭证外置思路受 NVIDIA Research `SoL-Pi` 与大模型 Prefix Caching 机制启发。本仓库所有代码均为独立从零编写。
