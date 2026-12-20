from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from engine.two_clocks import TwoClocksEngine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Export optimized (fused + PLD + prefix cache + two-clock SRPT) and ablation (fused-only FIFO)."""
    if variant == "optimized":
        return TwoClocksEngine(
            context,
            enable_pld=True,
            enable_prefix_cache=True,
            srpt_prefill=True,
            chunk_active=128,
            chunk_idle=512,
            k_max_solo=12,
            k_max_mixed=12,
            margin_eps=0.06,
        )
    if variant == "ablation":
        return TwoClocksEngine(
            context,
            enable_pld=False,
            enable_prefix_cache=False,
            srpt_prefill=False,
            chunk_active=128,
            chunk_idle=128,
            margin_eps=0.06,
        )
    raise ValueError(f"Unknown variant: {variant}")