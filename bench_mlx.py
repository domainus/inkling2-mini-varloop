"""
Benchmark Inkling-2-Mini-Heretic-VarLoop-NVFP4 natively on Apple M5 Max Metal 4
via mlx-lm (jundot/mlx-lm PR #2086):
  1. Batch=1 Prefill (256 & 1024 tok) and Decode (128 tok) across L = 1..6
  2. Batched Decode throughput (B = 4, 8, 16, 32) across L = 1, 2, 3
  3. Exact 90-Q STEM/CS/Physics/Logic MCQ verification across L = 1..6 (zero intelligence loss check)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
DATA_DIR = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b/data")
OUT_JSON = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b/results/mlx_nvfp4_bench.json")

PROMPT_TEXT = (
    "Explain the difference between a fixed-point attractor and a limit cycle in a "
    "recurrent neural network, and give a brief mathematical example of each."
)


def bench_decode_batch(model, prompt_ids: list[int], L: int, batch_size: int = 1, n_tokens: int = 128) -> tuple[float, float]:
    model.args.text.loop_config["num_passes"] = L
    cache = model.make_cache()
    x = mx.array([prompt_ids] * batch_size, dtype=mx.int32)

    # Prefill
    t0 = time.perf_counter()
    logits = model(x, cache=cache)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(next_tok, [c.state for c in cache])
    t_prefill = time.perf_counter() - t0
    prefill_tps = (len(prompt_ids) * batch_size) / t_prefill

    # Decode n_tokens (async pipeline: overlap next GPU graph with current eval)
    t1 = time.perf_counter()
    y = next_tok
    for _ in range(n_tokens - 1):
        logits = model(y, cache=cache)
        y = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.async_eval(y)
    mx.eval(y)
    t_decode = time.perf_counter() - t1
    decode_tps = (n_tokens * batch_size) / t_decode
    return prefill_tps, decode_tps


def eval_mcqs_mlx(model, tok, mcqs: list[dict], depths=(1, 2, 3, 4, 5, 6)) -> dict:
    letter_ids = mx.array([tok.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")], dtype=mx.int32)
    res = {}
    for L in depths:
        model.args.text.loop_config["num_passes"] = L
        correct = 0
        for q in mcqs:
            opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(q["choices"]))
            user_msg = (
                f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n"
                f"{q['question']}\n\n{opts}"
            )
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt = prompt + "<|content_thinking|><|end_message|><|message_model|><|content_text|>The correct answer is "
            ids = tok.encode(prompt, add_special_tokens=False)
            x = mx.array([ids], dtype=mx.int32)
            logits = model(x)
            scores = logits[0, -1, letter_ids]
            mx.eval(scores)
            pred = int(mx.argmax(scores).item())
            if pred == q["answer_idx"]:
                correct += 1
        acc = correct / len(mcqs)
        res[str(L)] = {"correct": correct, "total": len(mcqs), "accuracy": round(acc, 4)}
        print(f"  [MLX MCQ] L={L}: {correct}/{len(mcqs)} ({acc*100:.1f}%)", flush=True)
    return res


def main():
    t0 = time.perf_counter()
    print(f"Loading {MODEL_PATH} in MLX Metal 4...", flush=True)
    model, tok = load(MODEL_PATH)
    load_s = time.perf_counter() - t0
    print(f"Loaded in {load_s:.2f}s | MLX active mem: {mx.get_active_memory()/1e9:.2f} GB", flush=True)

    # Warmup
    prompt_256 = tok.encode(PROMPT_TEXT * 16, add_special_tokens=False)[:256]
    prompt_1024 = tok.encode(PROMPT_TEXT * 64, add_special_tokens=False)[:1024]
    chat_prompt = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT_TEXT}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="none",
    )
    print("Warming up Metal 4 shaders...", flush=True)
    bench_decode_batch(model, chat_prompt, L=3, batch_size=1, n_tokens=16)

    print("\n=== 1. Batch=1 Speed Across L = 1..6 (vs PyTorch MPS L=3 16.85 tok/s) ===", flush=True)
    b1_res = {}
    for L in (1, 2, 3, 4, 5, 6):
        pf256, _ = bench_decode_batch(model, prompt_256, L=L, batch_size=1, n_tokens=4)
        pf1024, _ = bench_decode_batch(model, prompt_1024, L=L, batch_size=1, n_tokens=4)
        _, dec = bench_decode_batch(model, chat_prompt, L=L, batch_size=1, n_tokens=128)
        b1_res[str(L)] = {
            "prefill_256_tps": round(pf256, 1),
            "prefill_1024_tps": round(pf1024, 1),
            "decode_tps": round(dec, 2),
            "ms_per_tok": round(1000.0 / dec, 2),
            "speedup_vs_pt_L3": round(dec / 16.85, 2),
        }
        print(
            f"  L={L}: decode={dec:6.2f} tok/s ({1000/dec:5.2f} ms/tok, {dec/16.85:4.1f}x vs PT L=3) | "
            f"prefill256={pf256:7.1f} tok/s | prefill1024={pf1024:7.1f} tok/s",
            flush=True,
        )

    print("\n=== 2. Batched Decode Throughput (B = 4, 8, 16, 32) ===", flush=True)
    batched_res = {}
    for L in (1, 2, 3):
        batched_res[str(L)] = {}
        for B in (4, 8, 16, 32):
            pf, dec = bench_decode_batch(model, chat_prompt, L=L, batch_size=B, n_tokens=64)
            batched_res[str(L)][str(B)] = {
                "prefill_tps": round(pf, 1),
                "decode_tps": round(dec, 1),
                "speedup_vs_pt_L3": round(dec / 16.85, 1),
            }
            print(
                f"  L={L} B={B:2d}: agg_decode={dec:7.1f} tok/s ({dec/16.85:5.1f}x vs PT L=3) | agg_prefill={pf:8.1f} tok/s",
                flush=True,
            )

    print("\n=== 3. Verifying 90-Q MCQ Intelligence Parity in MLX NVFP4 ===", flush=True)
    suite = json.loads((DATA_DIR / "eval_suite.json").read_text())
    mcq_res = eval_mcqs_mlx(model, tok, suite["mcqs"], depths=(1, 2, 3, 4, 5, 6))

    payload = {
        "model_path": MODEL_PATH,
        "load_sec": round(load_s, 2),
        "active_mem_gb": round(mx.get_active_memory() / 1e9, 2),
        "batch1": b1_res,
        "batched": batched_res,
        "mcq": mcq_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
