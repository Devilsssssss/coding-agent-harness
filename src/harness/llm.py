"""Lightweight OpenAI-compatible LLM client with exact token, cache, and cost accounting."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError, InternalServerError

from .config import PricingConfig


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class TurnUsage:
    turn: int
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    api_reported_cache: bool = False
    prefix_reuse_ratio: float = 0.0  # deterministic LCP reuse vs previous turn
    latency_s: float = 0.0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def effective_cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        if self.api_reported_cache:
            return self.cached_tokens / self.prompt_tokens
        return self.prefix_reuse_ratio


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall]
    usage: TurnUsage
    finish_reason: str = "stop"
    raw_assistant_message: dict[str, Any] = field(default_factory=dict)


@dataclass
class CostLedger:
    """Aggregates exact per-turn token, cache, and cost metrics for one task."""

    turns: list[TurnUsage] = field(default_factory=list)

    def add(self, usage: TurnUsage) -> None:
        self.turns.append(usage)

    @property
    def prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.turns)

    @property
    def completion_tokens(self) -> int:
        return sum(t.completion_tokens for t in self.turns)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cached_tokens(self) -> int:
        return sum(t.cached_tokens for t in self.turns)

    @property
    def api_cache_hit_rate(self) -> float | None:
        reported = [t for t in self.turns if t.api_reported_cache]
        if not reported:
            return None
        total_p = sum(t.prompt_tokens for t in reported)
        return (sum(t.cached_tokens for t in reported) / total_p) if total_p > 0 else 0.0

    @property
    def mean_prefix_reuse_ratio(self) -> float:
        """Mean deterministic prefix reuse across turns >= 2 (where reuse is possible)."""
        if len(self.turns) <= 1:
            return 0.0
        followup = self.turns[1:]
        return sum(t.prefix_reuse_ratio for t in followup) / len(followup)

    @property
    def total_cost_usd(self) -> float:
        return sum(t.cost_usd for t in self.turns)

    @property
    def total_latency_s(self) -> float:
        return sum(t.latency_s for t in self.turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": len(self.turns),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "api_cache_hit_rate": self.api_cache_hit_rate,
            "mean_prefix_reuse_ratio": round(self.mean_prefix_reuse_ratio, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_latency_s": round(self.total_latency_s, 3),
        }


class LLMProvider(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        turn: int = 0,
        prefix_reuse_ratio: float = 0.0,
    ) -> LLMResponse: ...


def _extract_cached_tokens(usage_obj: Any) -> tuple[int, bool]:
    """Extract cached prompt tokens across OpenAI, DeepSeek, and SiliconFlow schemas."""
    if usage_obj is None:
        return 0, False

    # DeepSeek native field: prompt_cache_hit_tokens
    hit = getattr(usage_obj, "prompt_cache_hit_tokens", None)
    if hit is not None:
        return int(hit), True

    # OpenAI standard field: prompt_tokens_details.cached_tokens
    details = getattr(usage_obj, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", None)
        if cached is not None:
            return int(cached), True
        if isinstance(details, dict) and "cached_tokens" in details and details["cached_tokens"] is not None:
            return int(details["cached_tokens"]), True

    # Dict fallback
    if isinstance(usage_obj, dict):
        if "prompt_cache_hit_tokens" in usage_obj:
            return int(usage_obj["prompt_cache_hit_tokens"]), True
        d = usage_obj.get("prompt_tokens_details") or {}
        if "cached_tokens" in d and d["cached_tokens"] is not None:
            return int(d["cached_tokens"]), True

    return 0, False


def _safe_parse_args(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"_raw": parsed}
    except json.JSONDecodeError:
        return {"_parse_error": raw}


class OpenAICompatibleClient:
    """Thin wrapper over OpenAI SDK with retry/backoff and exact cache accounting."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str = "deepseek-ai/DeepSeek-V3.2",
        pricing: PricingConfig | None = None,
        max_retries: int = 5,
        timeout_s: float = 120.0,
    ) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("SILICONFLOW_API_KEY") or ""
        self.base_url = base_url or os.getenv("LLM_BASE_URL") or os.getenv("SILICONFLOW_BASE_URL") or "https://api.siliconflow.cn/v1"
        self.default_model = default_model
        self.pricing = pricing or PricingConfig()
        self.max_retries = max_retries
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout_s)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        turn: int = 0,
        prefix_reuse_ratio: float = 0.0,
    ) -> LLMResponse:
        target_model = model or self.default_model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - t0
                break
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_err = exc
                sleep_s = min(30.0, (2.0 ** attempt) + 0.5)
                time.sleep(sleep_s)
        else:
            raise RuntimeError(f"LLM API failed after {self.max_retries} retries: {last_err}")

        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""

        parsed_calls: list[ToolCall] = []
        raw_tool_calls: list[dict[str, Any]] = []
        for tc in msg.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            parsed_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=_safe_parse_args(raw_args),
                    raw_arguments=raw_args,
                )
            )
            raw_tool_calls.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": raw_args},
                }
            )

        raw_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if raw_tool_calls:
            raw_msg["tool_calls"] = raw_tool_calls

        prompt_toks = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
        comp_toks = int(getattr(resp.usage, "completion_tokens", 0) or 0)
        cached_toks, api_reported = _extract_cached_tokens(resp.usage)

        # If API doesn't report cached tokens, estimate effective cached tokens via deterministic prefix reuse
        effective_cached = cached_toks if api_reported else int(prompt_toks * prefix_reuse_ratio)
        cost = self.pricing.compute_cost(prompt_toks, effective_cached, comp_toks)

        usage = TurnUsage(
            turn=turn,
            model=target_model,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            cached_tokens=cached_toks,
            api_reported_cache=api_reported,
            prefix_reuse_ratio=prefix_reuse_ratio,
            latency_s=latency,
            cost_usd=cost,
        )
        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            usage=usage,
            finish_reason=choice.finish_reason or "stop",
            raw_assistant_message=raw_msg,
        )
