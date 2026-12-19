from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

from engine.baseline import greedy_argmax_lowest_tie, run_oracle

TARGET_MODEL = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def extract_kv_pairs(kv: DynamicCache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Version-safe KV extraction for Transformers v5 DynamicCache."""
    if hasattr(kv, "layers"):
        return [(layer.keys, layer.values) for layer in kv.layers]
    return list(zip(kv.key_cache, kv.value_cache))


def build_cache_from_pairs(config, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache(config=config)
    for idx, (k, v) in enumerate(pairs):
        cache.update(k.clone(), v.clone(), idx)
    return cache


@torch.inference_mode()
def bench_forward(model, batch_size: int, seq_len: int, past_len: int, iters: int = 20) -> float:
    base_pairs = None
    if past_len > 0:
        kv = DynamicCache(config=model.config)
        dummy_past = torch.full((batch_size, past_len), 17, dtype=torch.long, device="cuda")
        kv = model(input_ids=dummy_past, past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
        base_pairs = extract_kv_pairs(kv)

    inp = torch.full((batch_size, seq_len), 21, dtype=torch.long, device="cuda")
    for _ in range(3):
        test_kv = build_cache_from_pairs(model.config, base_pairs) if base_pairs else DynamicCache(config=model.config)
        _ = model(input_ids=inp, past_key_values=test_kv, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        test_kv = build_cache_from_pairs(model.config, base_pairs) if base_pairs else DynamicCache(config=model.config)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(input_ids=inp, past_key_values=test_kv, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


@torch.inference_mode()
def check_chunk_exactness(model, reqs: list[dict], oracle: dict[str, list[int]], chunk_sizes=(32, 64, 128, 256, 512, 768)):
    print("\n=== FP16 Exactness vs 128-chunk Oracle (by chunk_size) ===")
    for cs in chunk_sizes:
        out = run_oracle(model, "cuda", reqs, chunk_size=cs)
        exact = sum(1 for r in oracle if out[r] == oracle[r])
        first_diff = None
        for r in oracle:
            if out[r] != oracle[r]:
                for pos, (a, b) in enumerate(zip(out[r], oracle[r])):
                    if a != b:
                        first_diff = (r, pos, a, b)
                        break
                break
        extra = f" (e.g. req={first_diff[0]} pos={first_diff[1]}: got {first_diff[2]} vs {first_diff[3]})" if first_diff else ""
        print(f"  chunk_size={cs:3d}: {exact}/{len(oracle)} exact{extra}")


@torch.inference_mode()
def check_batched_decode_exactness(model, reqs: list[dict], oracle: dict[str, list[int]]):
    """Test 4 same-length steady streams in batched decode."""
    print("\n=== FP16 Exactness: Batched Decode (B=4, same prompt length=128) ===")
    batch = reqs[:4]
    B = len(batch)
    prompt_len = len(batch[0]["prompt_ids"])

    kvs = []
    first_toks = []
    for r in batch:
        kv = DynamicCache(config=model.config)
        for s in range(0, prompt_len, 128):
            e = min(s + 128, prompt_len)
            inp = torch.tensor([r["prompt_ids"][s:e]], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, past_key_values=kv, use_cache=True, logits_to_keep=1)
            kv = out.past_key_values
            if e == prompt_len:
                first_toks.append(greedy_argmax_lowest_tie(out.logits[0, -1]))
        kvs.append(extract_kv_pairs(kv))

    n_layers = len(kvs[0])
    stacked_pairs = [
        (
            torch.cat([kvs[b][i][0] for b in range(B)], dim=0),
            torch.cat([kvs[b][i][1] for b in range(B)], dim=0),
        )
        for i in range(n_layers)
    ]
    batched_kv = build_cache_from_pairs(model.config, stacked_pairs)

    emitted = [[t] for t in first_toks]
    cur = torch.tensor([[t] for t in first_toks], dtype=torch.long, device="cuda")
    min_margin_match = 1e9
    max_margin_mismatch = -1.0
    mismatches = 0

    for step_idx in range(1, batch[0]["output_tokens"]):
        out = model(input_ids=cur, past_key_values=batched_kv, use_cache=True, logits_to_keep=1)
        batched_kv = out.past_key_values
        next_toks = []
        for b in range(B):
            logits = out.logits[b, -1]
            top2 = torch.topk(logits, 2).values
            margin = float((top2[0] - top2[1]).item())
            tok = greedy_argmax_lowest_tie(logits)
            exp = oracle[batch[b]["request_id"]][step_idx]
            if tok != exp:
                mismatches += 1
                max_margin_mismatch = max(max_margin_mismatch, margin)
            else:
                min_margin_match = min(min_margin_match, margin)
            emitted[b].append(tok)
            next_toks.append(tok)
        cur = torch.tensor([[t] for t in next_toks], dtype=torch.long, device="cuda")

    exact_reqs = sum(1 for b in range(B) if emitted[b] == oracle[batch[b]["request_id"]])
    print(
        f"  B=4 unpadded exact: {exact_reqs}/{B}, token mismatches={mismatches}, "
        f"max_margin_on_mismatch={max_margin_mismatch:.5f}, min_margin_on_match={min_margin_match:.5f}"
    )


@torch.inference_mode()
def check_prefix_reuse_exactness(model, reqs: list[dict], oracle: dict[str, list[int]]):
    """Verify 128-aligned prefix cache reuse (b0->b8, b1->b9, b2->b10)."""
    print("\n=== FP16 Exactness: 128-Block Prefix Cache Reuse ===")
    by_id = {r["request_id"]: r for r in reqs}
    for src_id, dst_id in [("b0", "b8"), ("b1", "b9"), ("b2", "b10")]:
        if src_id not in by_id or dst_id not in by_id:
            continue
        src, dst = by_id[src_id], by_id[dst_id]
        lcp = 0
        for a, b in zip(src["prompt_ids"], dst["prompt_ids"]):
            if a != b:
                break
            lcp += 1
        block_lcp = (lcp // 128) * 128
        prompt = dst["prompt_ids"]
        if block_lcp == len(prompt):
            block_lcp = max(0, block_lcp - 128)

        kv = DynamicCache(config=model.config)
        for s in range(0, block_lcp, 128):
            inp = torch.tensor([src["prompt_ids"][s:s + 128]], dtype=torch.long, device="cuda")
            kv = model(input_ids=inp, past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values

        dst_kv = build_cache_from_pairs(model.config, extract_kv_pairs(kv))
        tok = None
        for s in range(block_lcp, len(prompt), 128):
            e = min(s + 128, len(prompt))
            inp = torch.tensor([prompt[s:e]], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, past_key_values=dst_kv, use_cache=True, logits_to_keep=1)
            dst_kv = out.past_key_values
            if e == len(prompt):
                tok = greedy_argmax_lowest_tie(out.logits[0, -1])

        emitted = [tok]
        for _ in range(dst["output_tokens"] - 1):
            inp = torch.tensor([[tok]], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, past_key_values=dst_kv, use_cache=True, logits_to_keep=1)
            dst_kv = out.past_key_values
            tok = greedy_argmax_lowest_tie(out.logits[0, -1])
            emitted.append(tok)

        ok = emitted == oracle[dst_id]
        print(f"  {src_id}->{dst_id} (lcp={lcp}, reused={block_lcp}/{len(prompt)}): exact={ok}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--strict-fp16", action="store_true")
    args = parser.parse_args()

    if args.strict_fp16:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        print("MODE: allow_fp16_reduced_precision_reduction = False")
    else:
        print("MODE: default PyTorch FP16 reduction")

    model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()

    data = json.loads(args.inputs.read_text(encoding="utf-8"))

    print("\n=== T4 Decode Latency (seq_len=1, past_len=256) ===")
    for b in (1, 2, 4, 6, 8):
        ms = bench_forward(model, batch_size=b, seq_len=1, past_len=256)
        print(f"  B={b}: {ms:6.2f} ms ({ms/b:5.2f} ms/req)")

    print("\n=== T4 Prefill Chunk Latency (B=1, past_len=256) ===")
    for c in (32, 64, 128, 256, 512):
        ms = bench_forward(model, batch_size=1, seq_len=c, past_len=256)
        print(f"  C={c:3d}: {ms:6.2f} ms ({ms/c*100:5.2f} ms/100tok)")

    print("\n=== T4 Full Prompt Prefill (B=1, past_len=0) ===")
    for c in (128, 256, 512, 768):
        ms = bench_forward(model, batch_size=1, seq_len=c, past_len=0)
        print(f"  L={c:3d}: {ms:6.2f} ms")

    burst_oracle = run_oracle(model, "cuda", data["burst"], chunk_size=128)
    pressure_oracle = run_oracle(model, "cuda", data["pressure"], chunk_size=128)

    check_chunk_exactness(model, data["burst"], burst_oracle)
    check_batched_decode_exactness(model, data["pressure"], pressure_oracle)
    check_prefix_reuse_exactness(model, data["burst"], burst_oracle)


if __name__ == "__main__":
    main()
