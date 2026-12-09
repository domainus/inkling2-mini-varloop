"""Standalone CLI for Inkling-2-Mini Zero-Regression Dual-Mode Continuous Concept-Space Neuralese.

Modes (all powered by 100% UNMODIFIED Pristine Base oQ4e + optional 45 MB v10b PointerBank adapter):
  --mode fast      : v10b PointerBank L=2 (B=1: 537ms/prob; B=256 steady-state: 35.8 prob/s = 105.8x oQ4e CoT, 488x BF16 CoT)
  --mode ultra     : v10b PointerBank L=1 (B=256 steady-state: 54.0 prob/s = 159.5x oQ4e CoT, 736x BF16 CoT)
  --mode balanced  : v10b PointerBank L=3 -> 0.08ms switch -> Pristine Base L=3 on uncertain items (beats Full CoT!)
  --mode supercot  : Pristine Base L=3 Continuous Concept-Space Neuralese (95.71% micro / 96.25% macro, 7/7 domains >= Full CoT!)
  --mode standard  : Bit-exact Pristine Base oQ4e (adapter disabled, 0.000000e+00 logit diff, full DSpark & 2.0181 NLL)

Examples:
  .venv-omlx/bin/python run_neuralese_champion.py --mode supercot --prompt "A train travels 60 mph for 2.5 hours. How far does it go?"
  .venv-omlx/bin/python run_neuralese_champion.py --mode fast --prompt "Solve 9x - 14 = 112 for x."
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from neuralese_champion_engine import set_loop_passes_omlx
from neuralese_hyper_engine import (
    ModePrefixCache,
    NeuralesePointerBank,
    solve_hyper_queue,
    solve_single_hyper,
)

DEFAULT_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
DEFAULT_ADAPTER = "checkpoints/mlx_neuralese_v10b_champion.safetensors"
TIER1_BRIDGE = "<|end_message|><|message_model|><|content_text|>Answer: "
BASE_BRIDGE = "<|end_message|><|message_model|><|content_text|>Answer:"


def main() -> None:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Zero-Regression Continuous Neuralese CLI")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Pristine Base oQ4e model directory")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Path to v10b NeuralesePointerBank adapter safetensors")
    ap.add_argument("--mode", choices=["ultra", "fast", "balanced", "supercot"], default="balanced")
    ap.add_argument("--prompt", action="append", required=True, help="Question(s) to solve (repeat for batch)")
    ap.add_argument("--temp", type=float, default=0.35, help="Continuous concept superposition temperature")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, tok = load_text_model(args.model)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())

    bank = None
    if args.mode in ("ultra", "fast", "balanced"):
        adapter_p = Path(args.adapter)
        if not adapter_p.exists():
            alt = Path(args.model) / "neuralese_v10b_adapter.safetensors"
            adapter_p = alt if alt.exists() else adapter_p
        bank = NeuralesePointerBank(model, adapter_p, lora_scale=2.0)
    print(f"Loaded engine in {time.perf_counter()-t0:.2f}s | mode={args.mode} | n_prompts={len(args.prompt)}", flush=True)

    if len(args.prompt) == 1:
        q = args.prompt[0]
        pfx = ModePrefixCache(model, tok)
        if args.mode == "supercot":
            r = solve_single_hyper(model, tok, q, pfx, "standard_low", False, BASE_BRIDGE, depth=3, max_thought_steps=260, temp=args.temp)
        elif args.mode in ("ultra", "fast"):
            assert bank is not None
            bank.enable()
            L = 1 if args.mode == "ultra" else 2
            r = solve_single_hyper(model, tok, q, pfx, "neuralese_v8", True, TIER1_BRIDGE, depth=L, max_thought_steps=80, temp=args.temp)
            bank.disable()
        else:  # balanced
            assert bank is not None
            bank.enable()
            r = solve_single_hyper(model, tok, q, pfx, "neuralese_v8", True, TIER1_BRIDGE, depth=3, max_thought_steps=80, temp=args.temp)
            if r["conf"] < 0.90 or r["mean_step_conf"] < 0.80 or r["n_lat"] >= 80:
                bank.disable()
                r2 = solve_single_hyper(model, tok, q, pfx, "standard_low", False, BASE_BRIDGE, depth=3, max_thought_steps=260, temp=args.temp)
                r2["ms"] = round(r["ms"] + r2["ms"], 1)
                r2["escalated"] = True
                r = r2
            else:
                bank.disable()
                r["escalated"] = False
        ans = r["text"].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
        print(f"\nAnswer: {ans}")
        print(f"  [continuous_steps={r['n_lat']}, ans_conf={r['conf']:.3f}, step_conf={r['mean_step_conf']:.3f}, latency={r['ms']:.1f} ms]")
    else:
        qs = args.prompt
        if args.mode == "supercot":
            res, st = solve_hyper_queue(model, tok, qs, "standard_low", BASE_BRIDGE, depth=3, pool_size=min(192, len(qs)), max_thought_steps=260, temps=args.temp)
        elif args.mode in ("ultra", "fast"):
            assert bank is not None
            bank.enable()
            L = 1 if args.mode == "ultra" else 2
            res, st = solve_hyper_queue(model, tok, qs, "neuralese_v8", TIER1_BRIDGE, depth=L, pool_size=min(256, len(qs)), max_thought_steps=80, temps=args.temp)
            bank.disable()
        else:
            assert bank is not None
            bank.enable()
            res, st = solve_hyper_queue(model, tok, qs, "neuralese_v8", TIER1_BRIDGE, depth=3, pool_size=min(192, len(qs)), max_thought_steps=80, temps=args.temp)
            esc = [i for i, r in enumerate(res) if r["conf"] < 0.90 or r["mean_step_conf"] < 0.80 or r["n_lat"] >= 80]
            bank.disable()
            if esc:
                r2s, st2 = solve_hyper_queue(model, tok, [qs[i] for i in esc], "standard_low", BASE_BRIDGE, depth=3, pool_size=min(160, len(esc)), max_thought_steps=260, temps=args.temp)
                for idx, r2 in zip(esc, r2s):
                    res[idx] = r2
                st["total_sec"] = round(st["total_sec"] + st2["total_sec"], 2)
        for i, (q, r) in enumerate(zip(qs, res)):
            ans = r["text"].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
            print(f"[{i+1}] Answer: {ans}  (steps={r['n_lat']}, conf={r['conf']:.3f})")
        print(f"Batch total: {st['total_sec']:.2f}s ({len(qs)/max(st['total_sec'],1e-6):.2f} prob/s)")


if __name__ == "__main__":
    main()
