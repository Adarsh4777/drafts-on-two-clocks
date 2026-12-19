from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch
from transformers.cache_utils import Cache

from engine.baseline import greedy_argmax_lowest_tie


class _PoolLayerShim:
    """Minimal layer adapter for Transformers v5 Cache inspection."""

    is_initialized = True
    is_sliding = False

    def __init__(self, parent: SlotPoolCache, layer_idx: int):
        self._parent = parent
        self._layer_idx = layer_idx

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None):
        return self._parent.update(key_states, value_states, self._layer_idx, cache_kwargs)

    def get_seq_length(self) -> int:
        return self._parent.get_seq_length(self._layer_idx)

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self._parent.get_mask_sizes(cache_position, self._layer_idx)


class SlotPoolCache(Cache):
    """Pre-allocated static KV slot pool supporting both single-slot prefill and mixed-length batched decode."""

    def __init__(self, config, max_active: int, max_seq_len: int, device: str, dtype: torch.dtype):
        self.num_layers = int(config.num_hidden_layers)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        self.max_active = max_active
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype

        self.pool_k = [
            torch.empty((max_active, self.num_kv_heads, max_seq_len, self.head_dim), dtype=dtype, device=device)
            for _ in range(self.num_layers)
        ]
        self.pool_v = [
            torch.empty((max_active, self.num_kv_heads, max_seq_len, self.head_dim), dtype=dtype, device=device)
            for _ in range(self.num_layers)
        ]
        self.layers = [_PoolLayerShim(self, i) for i in range(self.num_layers)]

        # Active step execution mode configured before each forward pass
        self._mode = "single"
        self._slot = 0
        self._pos = 0
        self._slot_idx: torch.Tensor | None = None
        self._write_pos: torch.Tensor | None = None
        self._max_kv = 0

    def configure_single(self, slot: int, past_len: int) -> None:
        self._mode = "single"
        self._slot = slot
        self._pos = past_len

    def configure_batched_decode(self, slot_idx: torch.Tensor, write_pos: torch.Tensor, max_kv: int) -> None:
        self._mode = "batched"
        self._slot_idx = slot_idx
        self._write_pos = write_pos
        self._max_kv = max_kv

    def __len__(self) -> int:
        return self.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._mode == "single":
            return self._pos
        return self._max_kv - 1

    def get_max_cache_shape(self) -> int:
        return self.max_seq_len

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0) -> tuple[int, int]:
        if self._mode == "single":
            return self._pos + (cache_position if isinstance(cache_position, int) else int(cache_position.shape[0])), 0
        return self._max_kv, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._mode == "single":
            q_len = key_states.shape[2]
            end = self._pos + q_len
            s = self._slot
            self.pool_k[layer_idx][s : s + 1, :, self._pos : end] = key_states
            self.pool_v[layer_idx][s : s + 1, :, self._pos : end] = value_states
            return (
                self.pool_k[layer_idx][s : s + 1, :, :end],
                self.pool_v[layer_idx][s : s + 1, :, :end],
            )
        else:
            self.pool_k[layer_idx][self._slot_idx, :, self._write_pos] = key_states.squeeze(2)
            self.pool_v[layer_idx][self._slot_idx, :, self._write_pos] = value_states.squeeze(2)
            return (
                self.pool_k[layer_idx][self._slot_idx, :, : self._max_kv],
                self.pool_v[layer_idx][self._slot_idx, :, : self._max_kv],
            )


@dataclass
class _SlotReq:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    slot: int
    prefill_pos: int = 0
    seq_len: int = 0
    emitted: int = 0
    last_token: int | None = None

    @property
    def is_decoding(self) -> bool:
        return self.prefill_pos >= len(self.prompt_ids)

    @property
    def is_done(self) -> bool:
        return self.emitted >= self.output_tokens


class TwoClocksEngine:
    """Static-pool batched decode + roofline-guided adaptive prefill engine."""

    def __init__(
        self,
        context,
        batch_decode: bool = True,
        chunk_active: int = 128,
        chunk_idle: int = 512,
        margin_eps: float = 0.05,
        max_seq_len: int = 2048,
    ):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.batch_decode = batch_decode
        self.chunk_active = chunk_active
        self.chunk_idle = chunk_idle
        self.margin_eps = margin_eps

        self.dtype = next(self.model.parameters()).dtype
        self.mask_min = torch.finfo(self.dtype).min
        self.pool = SlotPoolCache(
            config=self.model.config,
            max_active=self.max_active,
            max_seq_len=max_seq_len,
            device=self.device,
            dtype=self.dtype,
        )
        self.free_slots: deque[int] = deque(range(self.max_active))
        self.waiting: deque[dict] = deque()
        self.active: list[_SlotReq] = []

        # Internal counters for report & live technical walkthrough
        self.stats = {
            "steps": 0,
            "decode_forwards": 0,
            "decode_tokens": 0,
            "prefill_chunks": 0,
            "prefill_tokens": 0,
            "margin_fallbacks": 0,
        }

    def _admit(self) -> None:
        while self.waiting and self.free_slots:
            req = self.waiting.popleft()
            slot = self.free_slots.popleft()
            self.active.append(
                _SlotReq(
                    request_id=req["request_id"],
                    prompt_ids=req["prompt_ids"],
                    output_tokens=req["output_tokens"],
                    slot=slot,
                )
            )

    def _decode_single(self, r: _SlotReq) -> int:
        pos = r.seq_len
        self.pool.configure_single(r.slot, pos)
        inp = torch.tensor([[r.last_token]], dtype=torch.long, device=self.device)
        cache_pos = torch.tensor([pos], dtype=torch.long, device=self.device)
        pos_ids = cache_pos.unsqueeze(0)
        out = self.model(
            input_ids=inp,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=self.pool,
            use_cache=True,
            logits_to_keep=1,
        )
        self.stats["decode_forwards"] += 1
        return greedy_argmax_lowest_tie(out.logits[0, -1])

    def _decode_batch(self, reqs: list[_SlotReq]) -> list[int]:
        if len(reqs) == 1 or not self.batch_decode:
            return [self._decode_single(r) for r in reqs]

        B = len(reqs)
        slots = [r.slot for r in reqs]
        lens = [r.seq_len for r in reqs]
        max_kv = max(lens) + 1

        slot_idx = torch.tensor(slots, dtype=torch.long, device=self.device)
        write_pos = torch.tensor(lens, dtype=torch.long, device=self.device)
        inp = torch.tensor([[r.last_token] for r in reqs], dtype=torch.long, device=self.device)
        pos_ids = write_pos.unsqueeze(1)
        cache_pos = torch.tensor([max_kv - 1], dtype=torch.long, device=self.device)

        # 4D additive mask: 0.0 for valid positions [0..seq_len], -inf for padding [seq_len+1..max_kv-1]
        ar = torch.arange(max_kv, device=self.device).unsqueeze(0)
        valid = ar <= write_pos.unsqueeze(1)
        attn_mask = torch.zeros((B, 1, 1, max_kv), dtype=self.dtype, device=self.device)
        attn_mask.masked_fill_(~valid[:, None, None, :], self.mask_min)

        self.pool.configure_batched_decode(slot_idx, write_pos, max_kv)
        out = self.model(
            input_ids=inp,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=self.pool,
            use_cache=True,
            logits_to_keep=1,
        )
        self.stats["decode_forwards"] += 1

        logits_2d = out.logits[:, -1, :]
        top2 = torch.topk(logits_2d, 2, dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).tolist()

        toks: list[int] = []
        for b, r in enumerate(reqs):
            if margins[b] < self.margin_eps:
                # Re-verify at batch=1 to eliminate any FP16 GEMM tie-flip risk
                self.stats["margin_fallbacks"] += 1
                tok = self._decode_single(r)
            else:
                tok = greedy_argmax_lowest_tie(logits_2d[b])
            toks.append(tok)
        return toks

    def _prefill_chunk(self, r: _SlotReq, chunk_size: int) -> int | None:
        start = r.prefill_pos
        end = min(start + chunk_size, len(r.prompt_ids))
        chunk = r.prompt_ids[start:end]
        chunk_len = len(chunk)

        self.pool.configure_single(r.slot, start)
        inp = torch.tensor([chunk], dtype=torch.long, device=self.device)
        cache_pos = torch.arange(start, end, dtype=torch.long, device=self.device)
        pos_ids = cache_pos.unsqueeze(0)
        out = self.model(
            input_ids=inp,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=self.pool,
            use_cache=True,
            logits_to_keep=1,
        )
        r.prefill_pos = end
        r.seq_len = end
        self.stats["prefill_chunks"] += 1
        self.stats["prefill_tokens"] += chunk_len

        if end == len(r.prompt_ids):
            return greedy_argmax_lowest_tie(out.logits[0, -1])
        return None

    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.stats["steps"] += 1
        for req in arrivals:
            self.waiting.append(req)
        self._admit()

        # 1. Batched decode for all already-decoding active requests (Clock 2 priority)
        decoding = [r for r in self.active if r.is_decoding and not r.is_done]
        if decoding:
            toks = self._decode_batch(decoding)
            for r, tok in zip(decoding, toks):
                r.seq_len += 1
                r.last_token = tok
                r.emitted += 1
                self.stats["decode_tokens"] += 1
                emit(r.request_id, tok)

        # 2. Roofline-guided prefill chunk for oldest prefilling request (Clock 1)
        prefilling = [r for r in self.active if not r.is_decoding and not r.is_done]
        if prefilling:
            r = prefilling[0]
            chunk_size = self.chunk_active if decoding else self.chunk_idle
            first_tok = self._prefill_chunk(r, chunk_size)
            if first_tok is not None:
                r.last_token = first_tok
                r.emitted += 1
                emit(r.request_id, first_tok)

        # 3. Free slots of completed requests and immediately admit queued requests
        still_active: list[_SlotReq] = []
        for r in self.active:
            if r.is_done:
                self.free_slots.append(r.slot)
            else:
                still_active.append(r)
        self.active = still_active
        self._admit()
