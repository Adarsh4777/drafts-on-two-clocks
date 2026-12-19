from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM

from engine.baseline import ReferenceBaselineEngine, greedy_argmax_lowest_tie, run_oracle

TARGET_MODEL = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


@dataclass
class Context:
    target: AutoModelForCausalLM
    device: str
    eos_id: int
    max_active: int = 8


def check_canary(canary_path: Path) -> None:
    data = json.loads(canary_path.read_text(encoding="utf-8"))
    logits = torch.tensor(data["next_token_logits"], dtype=torch.float16, device="cuda")
    got = [greedy_argmax_lowest_tie(logits[i]) for i in range(logits.shape[0])]
    assert got == data["expected_token_ids"], f"Canary mismatch: {got} != {data['expected_token_ids']}"
    print(f"[OK] adapter-canary passed on CUDA: {got}")


def warmup_engine(engine) -> None:
    reqs = [
        {"request_id": "__warm0", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "__warm1", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    counts = {"__warm0": 0, "__warm1": 0}

    def emit(rid: str, tok: int) -> None:
        assert isinstance(rid, str) and type(tok) is int
        counts[rid] += 1

    first = True
    while any(v < 3 for v in counts.values()):
        engine.step(reqs if first else [], emit)
        first = False
    torch.cuda.synchronize()


def replay_workload(engine, workload_name: str, fixture_reqs: list[dict], timeout_s: float = 90.0) -> dict:
    is_pressure = workload_name == "pressure"
    steady_ids = {r["request_id"] for r in fixture_reqs if r.get("steady", False)}

    pending: list[tuple[float, int, dict]] = []
    held_back: list[tuple[int, dict]] = []
    for idx, r in enumerate(fixture_reqs):
        if is_pressure and not r.get("steady", False):
            held_back.append((idx, r))
        else:
            pending.append((float(r["arrival_ms"]), idx, r))
    pending.sort(key=lambda x: (x[0], x[1]))

    expected_len = {r["request_id"]: r["output_tokens"] for r in fixture_reqs}
    token_ids: dict[str, list[int]] = {r["request_id"]: [] for r in fixture_reqs}
    commit_ms: dict[str, list[float]] = {r["request_id"]: [] for r in fixture_reqs}
    scheduled_arrival_ms: dict[str, float] = {}

    released_active: set[str] = set()
    finished: set[str] = set()
    triggered = False

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    while len(finished) < len(fixture_reqs):
        now_ms = (time.perf_counter() - t0) * 1000.0
        if now_ms > timeout_s * 1000.0:
            raise TimeoutError(f"Replay exceeded {timeout_s}s limit.")

        due: list[dict] = []
        while pending and pending[0][0] <= now_ms:
            sched_ms, _, raw = pending.pop(0)
            rid = raw["request_id"]
            scheduled_arrival_ms[rid] = sched_ms
            released_active.add(rid)
            due.append({
                "request_id": rid,
                "arrival_ms": sched_ms,
                "prompt_ids": raw["prompt_ids"],
                "output_tokens": raw["output_tokens"],
            })

        if not due and not released_active and pending:
            wait_s = (pending[0][0] - now_ms) / 1000.0
            if wait_s > 0.002:
                time.sleep(wait_s - 0.001)
            continue

        step_commits: dict[str, int] = {}

        def emit(rid: str, tok: int) -> None:
            nonlocal triggered
            assert isinstance(rid, str), f"request_id must be str, got {type(rid)}"
            assert type(tok) is int, f"token_id must be Python int, got {type(tok)}"
            step_commits[rid] = step_commits.get(rid, 0) + 1
            assert step_commits[rid] <= 8, f"Exceeded 8 commits/step for {rid}"

            ts_ms = (time.perf_counter() - t0) * 1000.0
            token_ids[rid].append(tok)
            commit_ms[rid].append(ts_ms)
            assert len(token_ids[rid]) <= expected_len[rid], f"Over-emitted for {rid}"

            if len(token_ids[rid]) == expected_len[rid]:
                released_active.discard(rid)
                finished.add(rid)

            if is_pressure and not triggered and rid in steady_ids and len(token_ids[rid]) == 4:
                triggered = True
                for h_idx, h_req in held_back:
                    pending.append((ts_ms + float(h_req["arrival_ms"]), h_idx, h_req))
                pending.sort(key=lambda x: (x[0], x[1]))

        engine.step(due, emit)

    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (2**20)
    return {
        "peak_allocated_mib": round(peak_mib, 2),
        "token_ids": token_ids,
        "scheduled_arrival_ms": scheduled_arrival_ms,
        "commit_ms": commit_ms,
    }


def nearest_rank_p95(values: list[float]) -> float:
    s = sorted(values)
    idx = math.ceil(0.95 * len(s)) - 1
    return s[idx]


def summarize_trial(trial: dict, oracle: dict[str, list[int]], steady_ids: set[str]) -> dict:
    rids = list(oracle.keys())
    exact = sum(1 for r in rids if trial["token_ids"][r] == oracle[r]) / len(rids)
    ttfts = [trial["commit_ms"][r][0] - trial["scheduled_arrival_ms"][r] for r in rids]
    p95_ttft = nearest_rank_p95(ttfts)
    earliest = min(trial["scheduled_arrival_ms"][r] for r in rids)
    latest = max(trial["commit_ms"][r][-1] for r in rids)
    makespan = latest - earliest

    out = {
        "exact_fraction": exact,
        "p95_ttft_ms": p95_ttft,
        "makespan_ms": makespan,
        "peak_allocated_mib": trial["peak_allocated_mib"],
    }
    if steady_ids:
        max_gaps = []
        for r in steady_ids:
            cs = trial["commit_ms"][r]
            max_gaps.append(max(cs[i + 1] - cs[i] for i in range(len(cs) - 1)))
        out["p95_worst_gap_ms"] = nearest_rank_p95(max_gaps)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--canary", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--variants", nargs="+", default=["baseline"])
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    check_canary(args.canary)

    print(f"Loading {TARGET_MODEL}@{TARGET_REVISION} in FP16 on CUDA...")
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision=TARGET_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to("cuda").eval()

    ctx = Context(target=model, device="cuda", eos_id=int(model.config.eos_token_id), max_active=8)
    data = json.loads(args.inputs.read_text(encoding="utf-8"))

    make_engine = None
    if any(v != "baseline" for v in args.variants):
        import submission
        make_engine = submission.make_engine

    result = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {},
    }

    for wl in ("burst", "pressure"):
        reqs = data[wl]
        steady_ids = {r["request_id"] for r in reqs if r.get("steady", False)}
        print(f"\n=== Computing independent oracle for {wl} ({len(reqs)} reqs) ===")
        oracle = run_oracle(model, "cuda", reqs, chunk_size=128)
        result["workloads"][wl] = {}

        for variant in args.variants:
            factory = (
                (lambda: ReferenceBaselineEngine(ctx, chunk_size=128))
                if variant == "baseline"
                else (lambda v=variant: make_engine(ctx, v))
            )
            warmup_engine(factory())

            trials = []
            summaries = []
            for t in range(args.trials):
                tr = replay_workload(factory(), wl, reqs)
                sm = summarize_trial(tr, oracle, steady_ids)
                trials.append(tr)
                summaries.append(sm)
                gap_str = f", p95_gap={sm['p95_worst_gap_ms']:.1f}ms" if "p95_worst_gap_ms" in sm else ""
                print(
                    f"[{wl} | {variant} | trial {t+1}] exact={sm['exact_fraction']:.3f}, "
                    f"p95_ttft={sm['p95_ttft_ms']:.1f}ms{gap_str}, "
                    f"makespan={sm['makespan_ms']:.1f}ms, peak={sm['peak_allocated_mib']:.1f}MiB"
                )

            result["workloads"][wl][variant] = {"trials": trials}
            med_ttft = statistics.median(s["p95_ttft_ms"] for s in summaries)
            med_ms = statistics.median(s["makespan_ms"] for s in summaries)
            med_peak = statistics.median(s["peak_allocated_mib"] for s in summaries)
            extra = (
                f", MED p95_gap={statistics.median(s['p95_worst_gap_ms'] for s in summaries):.1f}ms"
                if steady_ids else ""
            )
            print(f"--> {wl}/{variant} MEDIAN: p95_ttft={med_ttft:.1f}ms{extra}, makespan={med_ms:.1f}ms, peak={med_peak:.1f}MiB")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved raw results to {args.out}")


if __name__ == "__main__":
    main()
