# Drafts on Two Clocks

Zero-copy 1D fused continuous batching, prompt-lookup speculative verification (PLD), 128-block prefix caching, and exactness-guarded two-clock serving for `Qwen/Qwen2.5-1.5B` (FP16, PyTorch SDPA) on a single NVIDIA Tesla T4.

## Key Results (Colab T4, 3-Trial Medians)
* **Exactness:** 1.000 (18/18 trials exact greedy parity against the independent 128-chunk oracle)
* **Burst (`p95_ttft`):** 1,665.0 ms vs. 7,927.6 ms baseline (**4.76x speedup**, makespan 2,315.6 ms)
* **Streaming Pressure (`p95_gap`):** 112.3 ms vs. 366.8 ms baseline (**3.27x speedup**, makespan 3,715.7 ms)
* **Peak VRAM:** 3,303.1 MiB (Burst) / 3,394.0 MiB (Pressure)

## Repository Structure
* `submission.py` - Judge adapter exporting `make_engine(context, variant)` for `optimized` and `ablation`.
* `engine/two_clocks.py` - `FlatPoolCache` (224.0 MiB zero-initialized 1D KV pool) and `TwoClocksEngine`.
* `engine/baseline.py` - Reference FIFO baseline, lowest-ID tie-breaking argmax, and independent 128-chunk oracle.
* `scripts/run_practice.py` - Deterministic practice benchmark driver, adapter canary check, and JSON logger.
* `results/practice.json` - Raw 3-variant T4 timestamps, emitted token IDs, and environment metadata.
* `report.pdf` - Technical report detailing roofline analysis, architecture, trace forensics, and failure modes.

## Environment & Reproduction (Colab T4)
Requires the pinned T4 stack (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B` revision `8faed761d45a263340a0528343f099c05c9a4323`, FP16, SDPA). No extra packages are required beyond `requirements.txt`.

Single command to reproduce `results/practice.json`:
```bash
PYTHONPATH=. python scripts/run_practice.py \
  --inputs /content/public-inputs.json \
  --canary /content/drafts-on-two-clocks/adapter-canary.json \
  --variants baseline optimized ablation \
  --trials 3 \
  --out results/practice.json
```
