from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch
from transformers.cache_utils import DynamicCache


def greedy_argmax_lowest_tie(logits_1d: torch.Tensor) -> int:
    """Return argmax with guaranteed lowest-index tie breaking."""
    max_val = logits_1d.max()
    return int((logits_1d == max_val).nonzero(as_tuple=False)[0].item())


@dataclass
class _ReqState:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    prefill_pos: int = 0
    emitted: int = 0
    last_token: int | None = None
    kv: DynamicCache | None = None

    @property
    def is_decoding(self) -> bool:
        return self.prefill_pos >= len(self.prompt_ids)

    @property
    def is_done(self) -> bool:
        return self.emitted >= self.output_tokens


class ReferenceBaselineEngine:
    """Exact target-only reference engine specified in problem-statement.md."""

    def __init__(self, context, chunk_size: int = 128):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.chunk_size = chunk_size
        self.waiting: deque[dict] = deque()
        self.active: list[_ReqState] = []

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.popleft()
            self.active.append(
                _ReqState(
                    request_id=req["request_id"],
                    prompt_ids=req["prompt_ids"],
                    output_tokens=req["output_tokens"],
                    kv=DynamicCache(config=self.model.config),
                )
            )

    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            self.waiting.append(req)
        self._admit()

        # 1. Decode 1 token for each already-decoding request in admission order.
        already_decoding = [r for r in self.active if r.is_decoding and not r.is_done]
        for r in already_decoding:
            inp = torch.tensor([[r.last_token]], dtype=torch.long, device=self.device)
            out = self.model(
                input_ids=inp,
                past_key_values=r.kv,
                use_cache=True,
                logits_to_keep=1,
            )
            r.kv = out.past_key_values
            tok = greedy_argmax_lowest_tie(out.logits[0, -1])
            r.last_token = tok
            r.emitted += 1
            emit(r.request_id, tok)

        # 2. Run one 128-token prefill chunk for the oldest request still in prefill.
        prefilling = [r for r in self.active if not r.is_decoding and not r.is_done]
        if prefilling:
            r = prefilling[0]
            end = min(r.prefill_pos + self.chunk_size, len(r.prompt_ids))
            chunk = r.prompt_ids[r.prefill_pos:end]
            inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
            is_final_chunk = end == len(r.prompt_ids)
            out = self.model(
                input_ids=inp,
                past_key_values=r.kv,
                use_cache=True,
                logits_to_keep=1,
            )
            r.kv = out.past_key_values
            r.prefill_pos = end
            if is_final_chunk:
                tok = greedy_argmax_lowest_tie(out.logits[0, -1])
                r.last_token = tok
                r.emitted += 1
                emit(r.request_id, tok)

        # 3. Evict finished requests and free KV state.
        self.active = [r for r in self.active if not r.is_done]


@torch.inference_mode()
def run_oracle(model, device: str, requests: list[dict], chunk_size: int = 128) -> dict[str, list[int]]:
    """Independent oracle: run each request alone with chunk_size chunks and greedy argmax."""
    outputs: dict[str, list[int]] = {}
    for req in requests:
        kv = DynamicCache(config=model.config)
        prompt = req["prompt_ids"]
        tok = None
        for start in range(0, len(prompt), chunk_size):
            end = min(start + chunk_size, len(prompt))
            inp = torch.tensor([prompt[start:end]], dtype=torch.long, device=device)
            is_final = end == len(prompt)
            out = model(
                input_ids=inp,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            kv = out.past_key_values
            if is_final:
                tok = greedy_argmax_lowest_tie(out.logits[0, -1])

        emitted = [tok]
        for _ in range(req["output_tokens"] - 1):
            inp = torch.tensor([[tok]], dtype=torch.long, device=device)
            out = model(
                input_ids=inp,
                past_key_values=kv,
                use_cache=True,
                logits_to_keep=1,
            )
            kv = out.past_key_values
            tok = greedy_argmax_lowest_tie(out.logits[0, -1])
            emitted.append(tok)
        outputs[req["request_id"]] = emitted
    return outputs
