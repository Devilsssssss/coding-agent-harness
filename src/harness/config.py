"""Core configuration and ablation presets for coding-agent-harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ContextPolicy = Literal["none", "rolling_truncate", "prefix_preserving_epoch"]


@dataclass
class PricingConfig:
    """Per-million-token pricing in USD (defaults match DeepSeek-V3/V3.2 API)."""

    input_per_m: float = 0.28
    cached_input_per_m: float = 0.028  # 90% prompt-cache discount
    output_per_m: float = 0.42

    def compute_cost(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int
    ) -> float:
        cached = max(0, min(cached_tokens, prompt_tokens))
        uncached = prompt_tokens - cached
        return (
            uncached * self.input_per_m
            + cached * self.cached_input_per_m
            + completion_tokens * self.output_per_m
        ) / 1_000_000.0


@dataclass
class HarnessConfig:
    """All toggleable knobs for controlled A/B ablation studies."""

    name: str = "v2_full_harness"
    model: str = "deepseek-ai/DeepSeek-V3.2"
    reducer_model: str | None = None
    temperature: float = 0.0
    max_turns: int = 25
    command_timeout_s: int = 60

    # --- Context & KV-Cache Engineering ---
    context_policy: ContextPolicy = "prefix_preserving_epoch"
    context_budget_tokens: int = 24_000
    compaction_watermark: float = 0.75  # trigger check at 75% budget
    keep_recent_turns: int = 4  # atomic recent turns kept verbatim
    expected_remaining_turns: int = 6  # break-even horizon (SoL-Pi inspired)
    cache_discount_ratio: float = 0.10  # cached read costs 10% of uncached prefill

    # --- ObservationPack (SoL-Pi inspired large-output offloading) ---
    observation_pack: bool = True
    max_inline_obs_chars: int = 3_500

    # --- Execution Guardrails ---
    loop_guard: bool = True
    loop_repeat_threshold: int = 3
    verify_guard: bool = True
    rollback_guard: bool = True
    # --- Failure-Driven Phase & Completion Guards (V3) ---
    phase_guard: bool = False
    phase_nudge_turns: tuple[int, ...] = (10, 18, 24)
    post_green_stop_guard: bool = False

    pricing: PricingConfig = field(default_factory=PricingConfig)

    @classmethod
    def v0_naive(cls, model: str = "deepseek-ai/DeepSeek-V3.2", **kwargs) -> "HarnessConfig":
        """V0 Baseline: naive ReAct with rolling truncation and no guardrails."""
        return cls(
            name="v0_naive",
            model=model,
            context_policy="rolling_truncate",
            observation_pack=False,
            loop_guard=False,
            verify_guard=False,
            rollback_guard=False,
            **kwargs,
        )

    @classmethod
    def v1_prefix_opt(cls, model: str = "deepseek-ai/DeepSeek-V3.2", **kwargs) -> "HarnessConfig":
        """V1: + Prefix-Preserving Epoch Compaction + ObservationPack (no guardrails)."""
        return cls(
            name="v1_prefix_opt",
            model=model,
            context_policy="prefix_preserving_epoch",
            observation_pack=True,
            loop_guard=False,
            verify_guard=False,
            rollback_guard=False,
            **kwargs,
        )

    @classmethod
    def v2_full_harness(cls, model: str = "deepseek-ai/DeepSeek-V3.2", **kwargs) -> "HarnessConfig":
        """V2: Static Guardrails (+ Loop Guard + Verify-before-Finish + Rollback Guard)."""
        return cls(
            name="v2_full_harness",
            model=model,
            context_policy="prefix_preserving_epoch",
            observation_pack=True,
            loop_guard=True,
            verify_guard=True,
            rollback_guard=True,
            phase_guard=False,
            post_green_stop_guard=False,
            **kwargs,
        )

    @classmethod
    def v3_phase_driven(cls, model: str = "deepseek-ai/DeepSeek-V3.2", **kwargs) -> "HarnessConfig":
        """V3: Failure-Driven Harness (+ Phase-Budget Guard to cure Analysis Paralysis + Post-Green Stop Guard)."""
        return cls(
            name="v3_phase_driven",
            model=model,
            context_policy="prefix_preserving_epoch",
            observation_pack=True,
            loop_guard=True,
            verify_guard=True,
            rollback_guard=True,
            phase_guard=True,
            post_green_stop_guard=True,
            **kwargs,
        )
