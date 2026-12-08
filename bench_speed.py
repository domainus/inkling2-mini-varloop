"""
Rigorous Prefill & Decode Speed / tok/s Regression Benchmark across L = 1..6:
compares untouched stock Inkling-2-Mini-Heretic-BF16 vs exported
Inkling-2-Mini-Heretic-VarLoop-BF16 on M5 Max MPS with identical prompts,
warmup, and synchronized Metal timing.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

STOCK_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16"
VARLOOP_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-BF16"
OUT_JSON = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b/results/speed_bench.json")

PROMPT_TEXT = (
    "Explain the difference between a fixed-point attractor and a limit cycle in a "
    "recurrent neural network, and give a brief mathematical example of each."
)
GEN_TOKENS = 64
PREFILL_LEN = 256
REPEATS = 3


@torch.no_grad()
def bench_one_model(model_path: str, label: str) -> dict:
    print(f"\n=== Benchmarking {label} ({model_path}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    t_load = time.time()
    model = Inkling2LoopForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "mps"}, low_cpu_mem_usage=True
    )
    model.eval()
    load_s = time.time() - t_load
    print(f"  Loaded in {load_s:.2f}s", flush=True)

    # Fixed 256-token prefill input
    prefill_ids = tok.encode(PROMPT_TEXT * 16, add_special_tokens=False)[:PREFILL_LEN]
    prefill_x = torch.tensor([prefill_ids], dtype=torch.long, device="mps")

    # Chat prompt for decode benchmark
    chat_inputs = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT_TEXT}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="none",
        return_dict=True,
        return_tensors="pt",
    ).to("mps")
    plen = chat_inputs["input_ids"].shape[-1]

    # Warmup MPS kernels
    model.config.loop_num_passes = 3
    _ = model(input_ids=prefill_x, use_cache=False)
    _ = model.generate(**chat_inputs, max_new_tokens=8, min_new_tokens=8, do_sample=False, use_cache=True)
    torch.mps.synchronize()

    by_L = {}
    for L in (1, 2, 3, 4, 5, 6):
        model.config.loop_num_passes = L

        # 1. Prefill timing (256 tokens, use_cache=False)
        prefill_times = []
        for _ in range(REPEATS):
            torch.mps.synchronize()
            ts = time.time()
            _ = model(input_ids=prefill_x, use_cache=False)
            torch.mps.synchronize()
            prefill_times.append(time.time() - ts)
        med_prefill = sorted(prefill_times)[len(prefill_times) // 2]
        prefill_tps = PREFILL_LEN / med_prefill

        # 2. Decode timing (exact GEN_TOKENS tokens, min_new_tokens=max_new_tokens so EOS never skews count)
        decode_times = []
        for _ in range(2):
            torch.mps.synchronize()
            ts = time.time()
            out = model.generate(
                **chat_inputs,
                max_new_tokens=GEN_TOKENS,
                min_new_tokens=GEN_TOKENS,
                do_sample=False,
                use_cache=True,
            )
            torch.mps.synchronize()
            dt = time.time() - ts
            actual_new = out.shape[-1] - plen
            assert actual_new == GEN_TOKENS, f"Expected {GEN_TOKENS}, got {actual_new}"
            decode_times.append(dt)
        med_decode = sorted(decode_times)[0]  # best/clean run without OS jitter
        decode_tps = GEN_TOKENS / med_decode
        ms_per_tok = (med_decode / GEN_TOKENS) * 1000.0

        by_L[str(L)] = {
            "prefill_tokens": PREFILL_LEN,
            "prefill_sec": round(med_prefill, 4),
            "prefill_tok_s": round(prefill_tps, 2),
            "decode_tokens": GEN_TOKENS,
            "decode_sec": round(med_decode, 4),
            "decode_tok_s": round(decode_tps, 2),
            "ms_per_tok": round(ms_per_tok, 2),
        }
        print(
            f"  L={L}: prefill={prefill_tps:6.1f} tok/s ({med_prefill*1000:5.1f} ms) | "
            f"decode={decode_tps:5.2f} tok/s ({ms_per_tok:6.1f} ms/tok)",
            flush=True,
        )

    del model
    torch.mps.empty_cache()
    return {"model_path": model_path, "load_sec": round(load_s, 2), "by_L": by_L}


def main():
    stock = bench_one_model(STOCK_PATH, "Stock BF16")
    varloop = bench_one_model(VARLOOP_PATH, "VarLoop BF16")

    comparison = {}
    print("\n=== Speed Regression Check (VarLoop vs Stock BF16) ===", flush=True)
    for L in ("1", "2", "3", "4", "5", "6"):
        s = stock["by_L"][L]
        v = varloop["by_L"][L]
        p_delta = (v["prefill_tok_s"] - s["prefill_tok_s"]) / s["prefill_tok_s"] * 100.0
        d_delta = (v["decode_tok_s"] - s["decode_tok_s"]) / s["decode_tok_s"] * 100.0
        speedup_vs_L3 = v["decode_tok_s"] / varloop["by_L"]["3"]["decode_tok_s"]
        comparison[L] = {
            "prefill_delta_pct": round(p_delta, 2),
            "decode_delta_pct": round(d_delta, 2),
            "decode_speedup_vs_L3": round(speedup_vs_L3, 3),
        }
        print(
            f"  L={L}: prefill {v['prefill_tok_s']:6.1f} vs {s['prefill_tok_s']:6.1f} tok/s ({p_delta:+5.1f}%) | "
            f"decode {v['decode_tok_s']:5.2f} vs {s['decode_tok_s']:5.2f} tok/s ({d_delta:+5.1f}%) | "
            f"vs L=3: {speedup_vs_L3:.2f}x",
            flush=True,
        )

    payload = {"stock": stock, "varloop": varloop, "comparison": comparison}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved speed benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
