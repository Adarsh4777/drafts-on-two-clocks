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
    """Export optimized (batched decode + adaptive chunking) and ablation (fixed chunk=128) variants."""
    if variant == "optimized":
        return TwoClocksEngine(
            context,
            batch_decode=True,
            chunk_active=128,
            chunk_idle=512,
            margin_eps=0.05,
        )
    if variant == "ablation":
        return TwoClocksEngine(
            context,
            batch_decode=True,
            chunk_active=128,
            chunk_idle=128,
            margin_eps=0.05,
        )
    raise ValueError(f"Unknown variant: {variant}")