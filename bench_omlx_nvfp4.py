"""Benchmark oMLX M5 Max NAX Metal 4 kernels + bundled DSpark on Inkling-2-Mini-Heretic-VarLoop-NVFP4."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
from omlx.patches.inkling2 import apply_inkling2_patch
from omlx.patches.inkling2.dspark import (
    bundled_inkling2_dspark_path,
    load_inkling2_dspark_drafter,
)
from omlx.custom_kernels.nax import is_nax_available

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
OUT_PATH = Path("results/omlx_nvfp4_bench.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def set_loop_passes(model, num_passes: int):
    model.args.text.loop_config["num_passes"] = int(num_passes)
    model.model.args.loop_config["num_passes"] = int(num_passes)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def bench_raw_omlx():
    from omlx.utils.model_loading import load_text_model

    print(f"NAX available: {is_nax_available()}")
    t0 = time.perf_counter()
    model, tokenizer = load_text_model(MODEL_PATH)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded oMLX Inkling2 NVFP4 in {load_sec:.2f}s | active_mem={active_gb:.2f} GB")

    prompt_text = (
        "Explain the physical and algorithmic reasons why sparse Mixture-of-Experts "
        "transformers with recurrent depth loops exhibit different memory bandwidth "
        "profiles during prefill versus autoregressive decode on Apple Silicon."
    )
    prompt_ids = tokenizer.encode(prompt_text)

    results = {
        "nax_available": bool(is_nax_available()),
        "load_sec": round(load_sec, 3),
        "active_mem_gb": round(active_gb, 3),
        "decode_b1": {},
        "prefill": {},
        "batched_decode": {},
    }

    # 1. Batch=1 decode across L=1..6
    print("\n--- oMLX NAX Batch=1 Decode (128 tokens) ---")
    for L in [1, 2, 3, 4, 5, 6]:
        set_loop_passes(model, L)
        cache = model.make_cache()
        x = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(x, cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(tok)

        # Warmup 8 tokens
        for _ in range(8):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)

        n_gen = 128
        t_start = time.perf_counter()
        for _ in range(n_gen):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
        dt = time.perf_counter() - t_start
        tps = n_gen / dt
        ms = 1000.0 * dt / n_gen
        results["decode_b1"][f"L{L}"] = {
            "tok_s": round(tps, 2),
            "ms_per_tok": round(ms, 2),
            "speedup_vs_mps_L3": round(tps / 16.85, 2),
        }
        print(f"  L={L}: {tps:6.2f} tok/s ({ms:5.2f} ms/tok) | {tps/16.85:5.2f}x vs MPS BF16 L=3")
        del cache
        mx.clear_cache()

    # 2. Prefill 256 & 1024 tokens at L=1, 2, 3
    print("\n--- oMLX NAX Prefill ---")
    for L in [1, 2, 3]:
        set_loop_passes(model, L)
        results["prefill"][f"L{L}"] = {}
        for seq_len in [256, 1024]:
            ids = (prompt_ids * ((seq_len // len(prompt_ids)) + 2))[:seq_len]
            x = mx.array([ids], dtype=mx.int32)
            # warmup
            cache = model.make_cache()
            out = model(x, cache=cache)
            mx.eval(out)
            del cache
            mx.clear_cache()

            times = []
            for _ in range(3):
                cache = model.make_cache()
                t0 = time.perf_counter()
                out = model(x, cache=cache)
                mx.eval(out)
                times.append(time.perf_counter() - t0)
                del cache
                mx.clear_cache()
            med = sorted(times)[1]
            tps = seq_len / med
            results["prefill"][f"L{L}"][str(seq_len)] = {
                "tok_s": round(tps, 1),
                "ms": round(med * 1000, 1),
            }
            print(f"  L={L} seq={seq_len}: {tps:8.1f} tok/s ({med*1000:6.1f} ms)")

    # 3. Batched decode B=16, 32, 64 at L=1, 2, 3
    print("\n--- oMLX NAX Batched Decode (64 steps) ---")
    for L in [1, 2, 3]:
        set_loop_passes(model, L)
        results["batched_decode"][f"L{L}"] = {}
        for B in [8, 16, 32, 64]:
            try:
                cache = model.make_cache()
                x = mx.array([prompt_ids[:32]] * B, dtype=mx.int32)
                logits = model(x, cache=cache)
                tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                mx.eval(tok)

                for _ in range(4):
                    logits = model(tok, cache=cache)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)

                n_steps = 48
                t0 = time.perf_counter()
                for _ in range(n_steps):
                    logits = model(tok, cache=cache)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)
                dt = time.perf_counter() - t0
                agg_tps = (B * n_steps) / dt
                per_seq = n_steps / dt
                results["batched_decode"][f"L{L}"][f"B{B}"] = {
                    "agg_tok_s": round(agg_tps, 1),
                    "per_seq_tok_s": round(per_seq, 2),
                    "speedup_vs_mps_L3": round(agg_tps / 16.85, 2),
                }
                print(
                    f"  L={L} B={B:2d}: {agg_tps:7.1f} agg tok/s ({per_seq:5.2f}/seq) "
                    f"| {agg_tps/16.85:5.1f}x vs MPS BF16 L=3"
                )
                del cache
                mx.clear_cache()
            except Exception as e:
                print(f"  L={L} B={B:2d}: FAILED ({e})")
                results["batched_decode"][f"L{L}"][f"B{B}"] = {"error": str(e)}

    del model
    mx.clear_cache()
    return results


async def bench_dspark_engine():
    from omlx.engine.batched import BatchedEngine
    from omlx.scheduler import SchedulerConfig

    print("\n=== BatchedEngine + Bundled DSpark (mtp.safetensors) ===")
    dspark_path = bundled_inkling2_dspark_path(MODEL_PATH)
    print(f"Bundled DSpark path: {dspark_path}")

    prompts = {
        "math_gsm8k": (
            "Solve step by step: A store sells notebooks for $4 each and pens for $1.50 each. "
            "Maya buys 7 notebooks and 12 pens. She pays with a $50 bill. How much change does she get?"
        ),
        "code_python": (
            "Write a clean, well-documented Python implementation of an LRU cache with O(1) get "
            "and put operations using a doubly linked list and dictionary, without using OrderedDict."
        ),
        "prose_tech": (
            "Write a concise technical explanation of how speculative decoding guarantees exact "
            "lossless output equivalence with the target autoregressive language model."
        ),
    }

    res = {"parity": {}, "b1_no_dspark": {}, "b1_dspark": {}, "batched_dspark": {}}

    # Engine WITHOUT DSpark first
    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(MODEL_PATH, scheduler_config=cfg)
    await eng.start()
    print("Engine started (no DSpark). Warming up...")
    _ = await eng.generate("Hello!", max_tokens=16, temperature=0.0)

    baseline_outputs = {}
    for name, prompt in prompts.items():
        t0 = time.perf_counter()
        out = await eng.generate(prompt, max_tokens=200, temperature=0.0)
        dt = time.perf_counter() - t0
        n_tok = out.completion_tokens
        tps = n_tok / dt
        baseline_outputs[name] = out.text
        res["b1_no_dspark"][name] = {
            "tokens": n_tok,
            "sec": round(dt, 3),
            "tok_s": round(tps, 2),
        }
        print(f"  [No DSpark] {name:12s}: {n_tok:3d} tok in {dt:.2f}s = {tps:6.2f} tok/s")

    # Attach DSpark drafter dynamically to the same running engine!
    target_model = eng.prepare_dflash_target()
    drafter = load_inkling2_dspark_drafter(MODEL_PATH, target_model)
    eng.set_dflash_drafter(drafter)
    print("DSpark drafter attached! Warming up...")
    _ = await eng.generate("Hello!", max_tokens=32, temperature=0.0)

    for name, prompt in prompts.items():
        # Reset drafter stats if available
        t0 = time.perf_counter()
        out = await eng.generate(prompt, max_tokens=200, temperature=0.0)
        dt = time.perf_counter() - t0
        n_tok = out.completion_tokens
        tps = n_tok / dt
        exact_match = out.text == baseline_outputs[name]
        # Compute prefix match ratio if slightly different
        common = 0
        for a, b in zip(out.text, baseline_outputs[name]):
            if a == b:
                common += 1
            else:
                break
        res["b1_dspark"][name] = {
            "tokens": n_tok,
            "sec": round(dt, 3),
            "tok_s": round(tps, 2),
            "speedup_vs_no_dspark": round(tps / max(res["b1_no_dspark"][name]["tok_s"], 1e-6), 2),
            "speedup_vs_mps_L3": round(tps / 16.85, 2),
        }
        res["parity"][name] = {
            "exact_match": exact_match,
            "common_prefix_chars": common,
            "baseline_len": len(baseline_outputs[name]),
            "dspark_len": len(out.text),
        }
        print(
            f"  [DSpark   ] {name:12s}: {n_tok:3d} tok in {dt:.2f}s = {tps:6.2f} tok/s "
            f"({tps/res['b1_no_dspark'][name]['tok_s']:.2f}x vs no-DSpark, {tps/16.85:.2f}x vs MPS) "
            f"| exact_parity={exact_match} ({common}/{len(baseline_outputs[name])} chars)"
        )

    # Batched concurrent requests WITH DSpark!
    print("\n--- BatchedEngine + DSpark Concurrent Throughput ---")
    prompt_list = list(prompts.values())
    for B in [4, 8, 16, 32]:
        batch_prompts = [
            f"[Req {i}] " + prompt_list[i % len(prompt_list)] for i in range(B)
        ]
        t0 = time.perf_counter()
        outs = await asyncio.gather(
            *[eng.generate(p, max_tokens=128, temperature=0.0) for p in batch_prompts]
        )
        dt = time.perf_counter() - t0
        total_tok = sum(o.completion_tokens for o in outs)
        agg_tps = total_tok / dt
        res["batched_dspark"][f"B{B}"] = {
            "total_tokens": total_tok,
            "sec": round(dt, 3),
            "agg_tok_s": round(agg_tps, 1),
            "per_seq_tok_s": round(agg_tps / B, 2),
            "speedup_vs_mps_L3": round(agg_tps / 16.85, 2),
        }
        print(
            f"  DSpark B={B:2d}: {total_tok:5d} tok in {dt:.2f}s = {agg_tps:7.1f} agg tok/s "
            f"({agg_tps/B:5.2f}/seq) | {agg_tps/16.85:5.1f}x vs MPS BF16 L=3"
        )

    await eng.stop()
    return res


def main():
    raw_res = bench_raw_omlx()
    dspark_res = asyncio.run(bench_dspark_engine())
    full = {"raw_omlx_nax": raw_res, "dspark_engine": dspark_res}
    OUT_PATH.write_text(json.dumps(full, indent=2))
    print(f"\nSaved full benchmark to {OUT_PATH}")


if __name__ == "__main__":
    main()
