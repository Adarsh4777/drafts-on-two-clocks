from __future__ import annotations

import weakref
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable

import torch
from transformers.cache_utils import Cache

from engine.baseline import greedy_argmax_lowest_tie


class _FlatLayerShim:
    """Weak-referenced Transformers v5 Cache layer shim (prevents VRAM leak across trials)."""

    is_initialized = True
    is_sliding = False

    def __init__(self, parent: FlatPoolCache, layer_idx: int):
        self._parent_ref = weakref.ref(parent)
        self._layer_idx = layer_idx

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None):
        return self._parent_ref().update(key_states, value_states, self._layer_idx, cache_kwargs)

    def get_seq_length(self) -> int:
        return self._parent_ref().get_seq_length(self._layer_idx)

    def get_mask_sizes(self, cache_position) -> tuple[int, int]:
        return self._parent_ref().get_mask_sizes(cache_position, self._layer_idx)


class FlatPoolCache(Cache):
    """Zero-copy 1D flat KV slot pool supporting fused decode+verify+prefill and B=1 exact fallback."""

    def __init__(self, config, max_active: int, slot_cap: int, device: str, dtype: torch.dtype):
        self.num_layers = int(config.num_hidden_layers)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        self.max_active = max_active
        self.slot_cap = slot_cap
        self.total_cap = max_active * slot_cap
        self.device = device
        self.dtype = dtype

        # Zero-initialized so masked-out positions never contain garbage NaNs in SDPA
        self.pool_k = [
            torch.zeros((1, self.num_kv_heads, self.total_cap, self.head_dim), dtype=dtype, device=device)
            for _ in range(self.num_layers)
        ]
        self.pool_v = [
            torch.zeros((1, self.num_kv_heads, self.total_cap, self.head_dim), dtype=dtype, device=device)
            for _ in range(self.num_layers)
        ]
        self.layers = [_FlatLayerShim(self, i) for i in range(self.num_layers)]

        self._mode = "fused"
        self._span = slot_cap
        self._write_idx: torch.Tensor | None = None
        self._single_slot = 0
        self._single_pos = 0

    def configure_fused(self, write_idx: torch.Tensor, span: int) -> None:
        self._mode = "fused"
        self._write_idx = write_idx
        self._span = span

    def configure_single(self, slot: int, pos: int) -> None:
        self._mode = "single"
        self._single_slot = slot
        self._single_pos = pos

    def copy_block_out(self, slot: int, start: int, length: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        base = slot * self.slot_cap + start
        ks = [self.pool_k[i][:, :, base : base + length, :].clone() for i in range(self.num_layers)]
        vs = [self.pool_v[i][:, :, base : base + length, :].clone() for i in range(self.num_layers)]
        return ks, vs

    def copy_block_in(self, slot: int, start: int, ks: list[torch.Tensor], vs: list[torch.Tensor]) -> None:
        length = ks[0].shape[2]
        base = slot * self.slot_cap + start
        for i in range(self.num_layers):
            self.pool_k[i][:, :, base : base + length, :] = ks[i]
            self.pool_v[i][:, :, base : base + length, :] = vs[i]

    def __len__(self) -> int:
        return self.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._mode == "single":
            return self._single_pos
        return self._span

    def get_max_cache_shape(self) -> int:
        return self.total_cap

    def get_mask_sizes(self, cache_position, layer_idx: int = 0) -> tuple[int, int]:
        if self._mode == "single":
            q_len = cache_position if isinstance(cache_position, int) else int(cache_position.shape[0])
            return self._single_pos + q_len, 0
        return self._span, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._mode == "single":
            q_len = key_states.shape[2]
            base = self._single_slot * self.slot_cap
            pos = self._single_pos
            self.pool_k[layer_idx][:, :, base + pos : base + pos + q_len, :] = key_states
            self.pool_v[layer_idx][:, :, base + pos : base + pos + q_len, :] = value_states
            return (
                self.pool_k[layer_idx][:, :, base : base + pos + q_len, :],
                self.pool_v[layer_idx][:, :, base : base + pos + q_len, :],
            )
        else:
            self.pool_k[layer_idx].index_copy_(2, self._write_idx, key_states)
            self.pool_v[layer_idx].index_copy_(2, self._write_idx, value_states)
            return (
                self.pool_k[layer_idx][:, :, : self._span, :],
                self.pool_v[layer_idx][:, :, : self._span, :],
            )


@dataclass
class _SlotReq:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    slot: int
    prefill_pos: int = 0
    seq_len: int = 0
    pld_k: int = 4
    emitted: int = 0
    last_token: int | None = None
    cached_blocks: int = 0
    context: list[int] = field(default_factory=list)
    trigrams: dict[tuple[int, int, int], int] = field(default_factory=dict)
    bigrams: dict[tuple[int, int], int] = field(default_factory=dict)

    @property
    def remaining_prefill(self) -> int:
        return len(self.prompt_ids) - self.prefill_pos

    @property
    def remaining_output(self) -> int:
        return self.output_tokens - self.emitted

    @property
    def is_decoding(self) -> bool:
        return self.prefill_pos >= len(self.prompt_ids)

    @property
    def is_done(self) -> bool:
        return self.emitted >= self.output_tokens

    def init_ngrams(self) -> None:
        self.context = list(self.prompt_ids)
        p = self.context
        n = len(p)
        tri = self.trigrams
        bi = self.bigrams
        for i in range(n - 2):
            bi[(p[i], p[i + 1])] = i + 2
        for i in range(n - 3):
            tri[(p[i], p[i + 1], p[i + 2])] = i + 3

    def append_committed(self, tok: int) -> None:
        c = self.context
        n = len(c)
        if n >= 2:
            self.bigrams[(c[n - 2], c[n - 1])] = n
        if n >= 3:
            self.trigrams[(c[n - 3], c[n - 2], c[n - 1])] = n
        c.append(tok)

    def propose_pld(self, k_max: int) -> list[int]:
        if k_max <= 0:
            return []
        c = self.context
        n = len(c)
        if n < 2:
            return []
        start = None
        if n >= 3:
            start = self.trigrams.get((c[-3], c[-2], c[-1]))
        if start is None:
            start = self.bigrams.get((c[-2], c[-1]))
        if start is None or start >= n:
            return []
        draft: list[int] = []
        for i in range(k_max):
            idx = start + i
            if idx < n:
                draft.append(c[idx])
            else:
                draft.append(draft[idx - n])
        return draft


class TwoClocksEngine:
    """Fused 1D FlatPool continuous-batching engine with PLD speculation, prefix caching, and two-clock scheduling."""

    def __init__(
        self,
        context,
        enable_pld: bool = True,
        enable_prefix_cache: bool = True,
        srpt_prefill: bool = True,
        chunk_active: int = 128,
        chunk_idle: int = 512,
        k_max_solo: int = 12,
        k_max_mixed: int = 12,
        margin_eps: float = 0.06,
        slot_cap: int = 1024,
        prefix_block_size: int = 128,
        max_prefix_blocks: int = 64,
    ):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active

        self.enable_pld = enable_pld
        self.enable_prefix_cache = enable_prefix_cache
        self.srpt_prefill = srpt_prefill
        self.chunk_active = chunk_active
        self.chunk_idle = chunk_idle
        self.k_max_solo = min(k_max_solo, 12)
        self.k_max_mixed = min(k_max_mixed, 12)
        self.margin_eps = margin_eps
        self.slot_cap = slot_cap
        self.prefix_block_size = prefix_block_size
        self.max_prefix_blocks = max_prefix_blocks

        self.dtype = next(self.model.parameters()).dtype
        self.mask_min = torch.finfo(self.dtype).min
        self.pool = FlatPoolCache(
            config=self.model.config,
            max_active=self.max_active,
            slot_cap=slot_cap,
            device=self.device,
            dtype=self.dtype,
        )

        # Keep free slots sorted so lowest slot indices are reused first (minimizes SDPA span)
        self.free_slots: list[int] = list(range(self.max_active))
        self.waiting: deque[dict] = deque()
        self.active: list[_SlotReq] = []

        # Per-engine 128-block exact prefix cache: key -> (ks, vs); starts empty per judge rules
        self.prefix_cache: OrderedDict[tuple[int, ...], tuple[list[torch.Tensor], list[torch.Tensor]]] = OrderedDict()

        self.stats = {
            "steps": 0,
            "fused_forwards": 0,
            "decode_tokens": 0,
            "pld_proposed": 0,
            "pld_accepted": 0,
            "prefill_tokens": 0,
            "prefix_reused_tokens": 0,
            "margin_fallbacks": 0,
        }

    def _prefix_key(self, prompt_ids: list[int], end: int) -> tuple[int, ...]:
        return tuple(prompt_ids[:end])

    def _apply_prefix_cache(self, r: _SlotReq) -> None:
        if not self.enable_prefix_cache:
            return
        bs = self.prefix_block_size
        # Always leave at least 1 token to prefill so final logits are produced cleanly
        max_blocks = (len(r.prompt_ids) - 1) // bs
        reused = 0
        for b in range(1, max_blocks + 1):
            end = b * bs
            key = self._prefix_key(r.prompt_ids, end)
            entry = self.prefix_cache.get(key)
            if entry is None:
                break
            self.prefix_cache.move_to_end(key)
            ks, vs = entry
            self.pool.copy_block_in(r.slot, (b - 1) * bs, ks, vs)
            reused = end
            r.cached_blocks = b
        if reused > 0:
            r.prefill_pos = reused
            r.seq_len = reused
            self.stats["prefix_reused_tokens"] += reused

    def _store_prefix_blocks(self, r: _SlotReq) -> None:
        if not self.enable_prefix_cache:
            return
        bs = self.prefix_block_size
        completed_blocks = r.prefill_pos // bs
        while r.cached_blocks < completed_blocks:
            b = r.cached_blocks + 1
            end = b * bs
            key = self._prefix_key(r.prompt_ids, end)
            if key not in self.prefix_cache:
                ks, vs = self.pool.copy_block_out(r.slot, (b - 1) * bs, bs)
                self.prefix_cache[key] = (ks, vs)
                if len(self.prefix_cache) > self.max_prefix_blocks:
                    self.prefix_cache.popitem(last=False)
            else:
                self.prefix_cache.move_to_end(key)
            r.cached_blocks = b

    def _admit(self) -> None:
        while self.waiting and self.free_slots:
            self.free_slots.sort()
            slot = self.free_slots.pop(0)
            req = self.waiting.popleft()
            r = _SlotReq(
                request_id=req["request_id"],
                prompt_ids=req["prompt_ids"],
                output_tokens=req["output_tokens"],
                slot=slot,
            )
            if self.enable_pld:
                r.init_ngrams()
            self._apply_prefix_cache(r)
            self.active.append(r)

    def _exact_single_token(self, slot: int, pos: int, tok_id: int) -> int:
        """Exact B=1, zero-padding re-verification used only when top-2 logit margin < margin_eps."""
        self.pool.configure_single(slot, pos)
        inp = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
        cpos = torch.tensor([pos], dtype=torch.long, device=self.device)
        out = self.model(
            input_ids=inp,
            position_ids=cpos.unsqueeze(0),
            cache_position=cpos,
            past_key_values=self.pool,
            use_cache=True,
            logits_to_keep=1,
        )
        return greedy_argmax_lowest_tie(out.logits[0, -1])

    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.stats["steps"] += 1
        for req in arrivals:
            self.waiting.append(req)
        self._admit()

        if not self.active:
            return

        decoding = [r for r in self.active if r.is_decoding and not r.is_done]
        prefilling = [r for r in self.active if not r.is_decoding and not r.is_done]
        if self.srpt_prefill and len(prefilling) > 1:
            prefilling.sort(key=lambda r: r.remaining_prefill)

        # Build packed single-forward batch: all decoding/speculative streams + bounded prefill chunk(s)
        token_ids: list[int] = []
        pos_ids: list[int] = []
        write_idx: list[int] = []
        segments: list[tuple[int, int, int]] = []  # (slot, start_pos, length)
        logits_keep: list[int] = []

        dec_plans: list[tuple[_SlotReq, list[int], int, int]] = []  # (req, drafts, logit_offset, count)
        pre_plans: list[tuple[_SlotReq, int, int, int | None]] = []  # (req, start, end, logit_offset_or_None)

        k_cap = self.k_max_mixed if prefilling else self.k_max_solo

        # 1. Schedule decoding streams (with optional PLD speculative drafts)
        for r in decoding:
            max_k = min(r.pld_k, k_cap, r.remaining_output - 1, 12, self.slot_cap - 1 - r.seq_len)
            drafts = r.propose_pld(max_k) if (self.enable_pld and max_k > 0) else []
            self.stats["pld_proposed"] += len(drafts)

            seq = [r.last_token] + drafts
            m = len(seq)
            q_start = len(token_ids)
            base = r.slot * self.slot_cap
            token_ids.extend(seq)
            pos_ids.extend(range(r.seq_len, r.seq_len + m))
            write_idx.extend(range(base + r.seq_len, base + r.seq_len + m))
            segments.append((r.slot, r.seq_len, m))

            l_off = len(logits_keep)
            logits_keep.extend(range(q_start, q_start + m))
            dec_plans.append((r, drafts, l_off, m))

        # 2. Schedule prefill chunk(s) within two-clock token budget
        if prefilling:
            budget = max(32, self.chunk_active - len(token_ids)) if decoding else self.chunk_idle
            # Pack multiple short prefills into one budget when SRPT/adaptive is enabled
            targets = prefilling if self.srpt_prefill else prefilling[:1]
            for r in targets:
                if budget <= 0:
                    break
                start = r.prefill_pos
                take = min(budget, r.remaining_prefill, self.slot_cap - start)
                if take <= 0:
                    continue
                end = start + take
                chunk = r.prompt_ids[start:end]
                q_start = len(token_ids)
                base = r.slot * self.slot_cap
                token_ids.extend(chunk)
                pos_ids.extend(range(start, end))
                write_idx.extend(range(base + start, base + end))
                segments.append((r.slot, start, take))

                l_off = None
                if end == len(r.prompt_ids):
                    l_off = len(logits_keep)
                    logits_keep.append(q_start + take - 1)
                pre_plans.append((r, start, end, l_off))
                budget -= take
                self.stats["prefill_tokens"] += take

        Q = len(token_ids)
        if Q == 0:
            return

        max_slot = max(s for s, _, _ in segments)
        span = (max_slot + 1) * self.slot_cap

        # Build 4D additive causal mask isolating each request's slot
        attn_mask = torch.full((1, 1, Q, span), self.mask_min, dtype=self.dtype, device=self.device)
        q_off = 0
        for slot, start_pos, length in segments:
            base = slot * self.slot_cap
            if start_pos > 0:
                attn_mask[0, 0, q_off : q_off + length, base : base + start_pos] = 0.0
            if length == 1:
                attn_mask[0, 0, q_off, base + start_pos] = 0.0
            else:
                causal = torch.tril(torch.ones((length, length), dtype=torch.bool, device=self.device))
                attn_mask[0, 0, q_off : q_off + length, base + start_pos : base + start_pos + length].masked_fill_(
                    causal, 0.0
                )
            q_off += length

        inp_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        pos_t = torch.tensor([pos_ids], dtype=torch.long, device=self.device)
        cpos_t = torch.arange(Q, dtype=torch.long, device=self.device)
        widx_t = torch.tensor(write_idx, dtype=torch.long, device=self.device)
        lkeep = (
            torch.tensor(logits_keep, dtype=torch.long, device=self.device)
            if logits_keep
            else 1
        )

        self.pool.configure_fused(widx_t, span)
        out = self.model(
            input_ids=inp_t,
            attention_mask=attn_mask,
            position_ids=pos_t,
            cache_position=cpos_t,
            past_key_values=self.pool,
            use_cache=True,
            logits_to_keep=lkeep,
        )
        self.stats["fused_forwards"] += 1

        # Compute top-2 margins in one vectorized GPU call
        logits_kept = out.logits[0]  # (K_kept, vocab)
        top2 = torch.topk(logits_kept, 2, dim=-1)
        top1_ids = top2.indices[:, 0].tolist()
        margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()

        # 3. Verify & commit decoding/speculative tokens (with instant KV rollback on mismatch)
        for r, drafts, l_off, m in dec_plans:
            base_pos = r.seq_len
            fed = [r.last_token] + drafts
            accepted = 0
            last_committed = None

            for j in range(m):
                idx = l_off + j
                if margins[idx] < self.margin_eps:
                    self.stats["margin_fallbacks"] += 1
                    tok = self._exact_single_token(r.slot, base_pos + j, fed[j])
                else:
                    tok = int(top1_ids[idx])

                emit(r.request_id, tok)
                r.emitted += 1
                self.stats["decode_tokens"] += 1
                if self.enable_pld:
                    r.append_committed(tok)
                last_committed = tok

                if j < len(drafts):
                    if tok == drafts[j]:
                        accepted += 1
                    else:
                        break

            self.stats["pld_accepted"] += accepted
            if drafts:
                r.pld_k = min(r.pld_k + 4, 12) if accepted == len(drafts) else 4
            # KV entries [base_pos .. base_pos + accepted] are exact; rejected tail is overwritten next step
            r.seq_len = base_pos + 1 + accepted
            r.last_token = last_committed

        # 4. Advance prefill state, store 128-aligned prefix blocks, emit first token on prompt completion
        for r, start, end, l_off in pre_plans:
            r.prefill_pos = end
            r.seq_len = end
            self._store_prefix_blocks(r)
            if l_off is not None:
                if margins[l_off] < self.margin_eps:
                    self.stats["margin_fallbacks"] += 1
                    tok = self._exact_single_token(r.slot, end - 1, r.prompt_ids[end - 1])
                else:
                    tok = int(top1_ids[l_off])
                r.last_token = tok
                r.emitted += 1
                if self.enable_pld:
                    r.append_committed(tok)
                emit(r.request_id, tok)

        # 5. Free slots of completed requests and immediately admit queued work
        still_active: list[_SlotReq] = []
        for r in self.active:
            if r.is_done:
                self.free_slots.append(r.slot)
            else:
                still_active.append(r)
        self.active = still_active
        self._admit()