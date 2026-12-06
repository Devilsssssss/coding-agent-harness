"""Generate publication-grade Ablation & Cost-Accuracy Pareto Frontier chart."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _summarize(rows: list[dict]) -> dict:
    n = len(rows)
    passed = sum(1 for r in rows if r.get("passed"))
    pt = sum(r.get("prompt_tokens", 0) for r in rows)
    ct = sum(r.get("cached_tokens", 0) for r in rows)
    cost = sum(r.get("total_cost_usd", 0.0) for r in rows)
    comp = sum(r.get("compactions", 0) for r in rows)
    turns = sum(r.get("turns", 0) for r in rows) / max(1, n)
    return {
        "n": n,
        "passed": passed,
        "pass_rate": 100.0 * passed / max(1, n),
        "cache_hit": (100.0 * ct / pt) if pt > 0 else 0.0,
        "cost_total": cost,
        "cost_per_task": cost / max(1, n),
        "cost_per_solved": (cost / passed) if passed > 0 else float("inf"),
        "compactions": comp,
        "avg_turns": turns,
    }


def _mcnemar_exact(rows_a: list[dict], rows_b: list[dict]) -> tuple[int, int, float]:
    ma = {r["task_id"]: bool(r.get("passed")) for r in rows_a}
    mb = {r["task_id"]: bool(r.get("passed")) for r in rows_b}
    gained = sum(1 for k in ma if not ma[k] and mb.get(k, False))
    regressed = sum(1 for k in ma if ma[k] and not mb.get(k, False))
    n = gained + regressed
    if n == 0:
        return gained, regressed, 1.0
    k = min(gained, regressed)
    p = min(1.0, sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2)
    return gained, regressed, p


def main() -> None:
    dev = json.loads(Path("runs/swebench24_main/results.json").read_text(encoding="utf-8"))
    ho = json.loads(Path("runs/swebench12_heldout/results.json").read_text(encoding="utf-8"))

    dev_s = {k: _summarize(v) for k, v in dev.items()}
    ho_s = {k: _summarize(v) for k, v in ho.items()}

    # Combined 36-task exact McNemar (v0_naive vs v3_phase_driven)
    comb_v0 = dev["v0_naive"] + ho["v0_naive"]
    comb_v3 = dev["v3_phase_driven"] + ho["v3_phase_driven"]
    g_dev, r_dev, p_dev = _mcnemar_exact(dev["v0_naive"], dev["v3_phase_driven"])
    g_ho, r_ho, p_ho = _mcnemar_exact(ho["v0_naive"], ho["v3_phase_driven"])
    g_all, r_all, p_all = _mcnemar_exact(comb_v0, comb_v3)

    print("=== STATS SUMMARY ===")
    for k in ["v0_naive", "v1_prefix_opt", "v2_full_harness", "v3_phase_driven"]:
        s = dev_s[k]
        print(f"DEV  {k:16s}: {s['passed']:2d}/{s['n']} ({s['pass_rate']:5.1f}%) | cache={s['cache_hit']:5.1f}% | turns={s['avg_turns']:4.1f} | comp={s['compactions']:3d} | cost=${s['cost_total']:.4f}")
    for k in ["v0_naive", "v3_phase_driven", "v3_qwen14b"]:
        s = ho_s[k]
        print(f"HOLD {k:16s}: {s['passed']:2d}/{s['n']} ({s['pass_rate']:5.1f}%) | cache={s['cache_hit']:5.1f}% | turns={s['avg_turns']:4.1f} | comp={s['compactions']:3d} | cost=${s['cost_total']:.4f}")
    print(f"McNemar DEV  (N=24): +{g_dev}/-{r_dev}, p={p_dev:.5f}")
    print(f"McNemar HOLD (N=12): +{g_ho}/-{r_ho}, p={p_ho:.5f}")
    print(f"McNemar ALL  (N=36): +{g_all}/-{r_all}, p={p_all:.6f}")

    # Plot 2-panel figure
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel 1: Pass@1 & API Cache Hit on Dev (N=24) + Blind Held-Out (N=12)
    labels = ["V0\nNaive\n(Dev 24)", "V1\nPrefixOpt\n(Dev 24)", "V2\nStaticGuard\n(Dev 24)", "V3\nPhaseDriven\n(Dev 24)", "V0\nNaive\n(Held-Out 12)", "V3\nPhaseDriven\n(Held-Out 12)"]
    pass_vals = [
        dev_s["v0_naive"]["pass_rate"],
        dev_s["v1_prefix_opt"]["pass_rate"],
        dev_s["v2_full_harness"]["pass_rate"],
        dev_s["v3_phase_driven"]["pass_rate"],
        ho_s["v0_naive"]["pass_rate"],
        ho_s["v3_phase_driven"]["pass_rate"],
    ]
    cache_vals = [
        dev_s["v0_naive"]["cache_hit"],
        dev_s["v1_prefix_opt"]["cache_hit"],
        dev_s["v2_full_harness"]["cache_hit"],
        dev_s["v3_phase_driven"]["cache_hit"],
        ho_s["v0_naive"]["cache_hit"],
        ho_s["v3_phase_driven"]["cache_hit"],
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, pass_vals, width=w, label="Official Pass@1 (%)", color="#2563eb", alpha=0.9)
    b2 = ax1.bar(x + w / 2, cache_vals, width=w, label="Billed API KV-Cache Hit (%)", color="#10b981", alpha=0.85)
    ax1.axvline(3.5, color="#64748b", linestyle="--", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title(f"SWE-bench Verified: Dev (N=24) & Blind Held-Out (N=12)\nCombined N=36 McNemar p={p_all:.5f}")
    ax1.legend(loc="upper left", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Cost-Accuracy Pareto Frontier (Est. Cost per Task USD vs Pass@1 %)
    points = [
        ("Qwen2.5-14B + V3\n(Held-Out 12)", ho_s["v3_qwen14b"]["cost_per_task"], ho_s["v3_qwen14b"]["pass_rate"], "#94a3b8", "s"),
        ("DS-V3.2 + V0 Naive\n(Dev 24)", dev_s["v0_naive"]["cost_per_task"], dev_s["v0_naive"]["pass_rate"], "#ef4444", "o"),
        ("DS-V3.2 + V1 PrefixOpt\n(Dev 24)", dev_s["v1_prefix_opt"]["cost_per_task"], dev_s["v1_prefix_opt"]["pass_rate"], "#f59e0b", "o"),
        ("DS-V3.2 + V2 StaticGuard\n(Dev 24)", dev_s["v2_full_harness"]["cost_per_task"], dev_s["v2_full_harness"]["pass_rate"], "#8b5cf6", "o"),
        ("DS-V3.2 + V3 PhaseDriven\n(Dev 24)", dev_s["v3_phase_driven"]["cost_per_task"], dev_s["v3_phase_driven"]["pass_rate"], "#2563eb", "*"),
        ("DS-V3.2 + V0 Naive\n(Held-Out 12)", ho_s["v0_naive"]["cost_per_task"], ho_s["v0_naive"]["pass_rate"], "#fca5a5", "^"),
        ("DS-V3.2 + V3 PhaseDriven\n(Held-Out 12)", ho_s["v3_phase_driven"]["cost_per_task"], ho_s["v3_phase_driven"]["pass_rate"], "#059669", "*"),
    ]
    for name, cx, py, col, mk in points:
        sz = 220 if mk == "*" else 95
        ax2.scatter([cx], [py], color=col, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.7)
        dx = 0.0008 if cx < 0.022 else -0.0008
        ha = "left" if cx < 0.022 else "right"
        dy = 3.5 if py < 60 else -8.0
        ax2.annotate(name, (cx, py), xytext=(cx + dx, py + dy), fontsize=7.8, ha=ha, fontweight="bold" if mk == "*" else "normal")

    # Draw arrows showing Pareto improvement V0 -> V3 on both Dev and Held-Out
    ax2.annotate(
        "",
        xy=(dev_s["v3_phase_driven"]["cost_per_task"], dev_s["v3_phase_driven"]["pass_rate"]),
        xytext=(dev_s["v0_naive"]["cost_per_task"], dev_s["v0_naive"]["pass_rate"]),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.8, ls="--"),
    )
    ax2.annotate(
        "",
        xy=(ho_s["v3_phase_driven"]["cost_per_task"], ho_s["v3_phase_driven"]["pass_rate"]),
        xytext=(ho_s["v0_naive"]["cost_per_task"], ho_s["v0_naive"]["pass_rate"]),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8, ls="--"),
    )
    ax2.set_xlabel("Est. Cost per Task (USD, lower is better)")
    ax2.set_ylabel("Official SWE-bench Verified Pass@1 (%)")
    ax2.set_title("Cost-Accuracy Pareto Frontier (Upper-Left = Better)")
    ax2.set_xlim(0, max(p[1] for p in points) * 1.18)
    ax2.set_ylim(-5, 80)

    out_path = Path("docs/assets/ablation_pareto.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    print(f"Saved chart to {out_path}")


if __name__ == "__main__":
    main()
