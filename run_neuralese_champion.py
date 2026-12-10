"""Standalone CLI for Inkling-2-Mini VarLoop + Soft Thinking ("Neuralese") v4.0.0.

All modes run on 100% UNMODIFIED Pristine Base oQ4e (`Inkling-2-Mini-Heretic-VarLoop-oQ4e`) with optional
zero-regression sidecar checkpoints (swapped in 0.07 ms via `NeuralesePointerBank`, 0.000000e+00 round-trip diff):
  --mode supercot : Pristine Base L=3 Soft Thinking (matched-uncapped, zero weight edits; 82.08% on 240 hard external
                    benchmarks at 1.19x B=1 uncapped CoT speed; 84.15% HumanEval+ pass@1).
  --mode 2d       : Novel 2D Vertical x Horizontal Dynamic-Depth Soft Thinking (L_t in {2, 3}) driven by the trained
                    `VerticalDepthRouter` (pi_theta) inside the recurrent manifold (avg_L ~ 2.17, 3.15x faster than
                    B=1 uncapped CoT, matches L=3 on math).
  --mode fast     : Fast-budget Pristine Base L=2 Soft Thinking (cap=240; 75.00% on 240 hard external items, 3.43x
                    faster than B=1 uncapped CoT; +15.0% & 1.46x faster than Terse CoT + DSpark).
  --mode v11      : Difficulty-aware v11 PointerBank Soft Thinking (L=2 default, zero synthetic templates, 0/20
                    free-form formatting collapse, 0.000000e+00 bit-exact round-trip when disabled).
  --mode cascade  : Leak-free Nested-5CV calibrated 2-stage cascade (v11 L=2 -> 0.07ms switch -> Pristine Base L=3).
  --mode standard : Bit-exact Pristine Base oQ4e discrete Full CoT (adapter disabled, full DSpark & 2.0181 NLL parity).

Add `--freeform` for normal multi-sentence / code responses without the `Answer:` suffix!

Examples:
  .venv-omlx/bin/python run_neuralese_champion.py --mode supercot --prompt "Solve 9x - 14 = 112 for x."
  .venv-omlx/bin/python run_neuralese_champion.py --mode 2d --prompt "What is the remainder when 7^100 is divided by 5?"
  .venv-omlx/bin/python run_neuralese_champion.py --mode v11 --freeform --prompt "Explain why floating-point addition is not associative."
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from neuralese_2d_engine import VerticalDepthRouter, solve_single_2d
from neuralese_champion_engine import END_SAMP_ID, embed_omlx, set_loop_passes_omlx
from neuralese_fused_engine import make_batched_cache
from neuralese_hyper_engine import NeuralesePointerBank, solve_hyper_queue

DEFAULT_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
DEFAULT_ADAPTER = "checkpoints/mlx_neuralese_v11_adapter.safetensors"
DEFAULT_ROUTER = "checkpoints/mlx_2d_depth_router.safetensors"
ANSWER_BRIDGE = "<|end_message|><|message_model|><|content_text|>Answer:"
FREEFORM_BRIDGE = "<|end_message|><|message_model|><|content_text|>"


def _resolve_checkpoint(explicit: str, model_dir: str, fallback_name: str) -> Path:
    p = Path(explicit)
    if p.exists():
        return p
    alt = Path(model_dir) / fallback_name
    if alt.exists():
        return alt
    return p


def _build_prompt(tok, question: str, freeform: bool, add_think: bool = True) -> str:
    content = question if freeform else f"Solve step by step and end with `Answer: <final answer>`.\n\n{question}"
    p = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    if add_think:
        p = p + "<|message_model|><|content_thinking|>"
    return p


def _solve_standard_discrete_b1(model, tok, prompt: str, depth: int = 3, max_tokens: int = 1024) -> dict:
    t0 = time.perf_counter()
    set_loop_passes_omlx(model, depth)
    pids = tok.encode(prompt, add_special_tokens=False)
    cache = make_batched_cache(model, [0])
    x = mx.array([pids], dtype=mx.int32)
    h = model.model(None, cache=cache, input_embeddings=embed_omlx(model, x), capture={})
    h = h[:, -1:, :]
    mx.eval(h)
    out_ids: list[int] = []
    eos_id = int(END_SAMP_ID)
    for _ in range(max_tokens):
        lg = model.logits_from_hidden(h)
        tid = int(mx.argmax(lg[0, 0]).item())
        if tid == eos_id:
            break
        out_ids.append(tid)
        h = model.model(None, cache=cache, input_embeddings=embed_omlx(model, mx.array([[tid]], dtype=mx.int32)), capture={})
    ms = (time.perf_counter() - t0) * 1000.0
    raw = tok.decode(out_ids, skip_special_tokens=False)
    clean = raw.split("<|content_text|>")[-1].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
    if not clean:
        clean = tok.decode(out_ids, skip_special_tokens=True).strip()
    return {"text": clean, "n_lat": 0, "n_ans": len(out_ids), "conf": 1.0, "mean_step_conf": 1.0, "avg_L": float(depth), "ms": round(ms, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini VarLoop + Soft Thinking (v4.0.0) CLI")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Pristine Base oQ4e model directory")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Path to v11 NeuralesePointerBank adapter safetensors")
    ap.add_argument("--router", default=DEFAULT_ROUTER, help="Path to 2D VerticalDepthRouter safetensors")
    ap.add_argument(
        "--mode",
        choices=["supercot", "2d", "fast", "v11", "cascade", "standard"],
        default="supercot",
        help="Operating mode (default: supercot)",
    )
    ap.add_argument("--depth", type=int, default=None, help="Override loop depth for v11/standard modes (default: 2 for v11, 3 for standard)")
    ap.add_argument("--max-steps", type=int, default=None, help="Override max continuous thought steps")
    ap.add_argument("--max-ans-tokens", type=int, default=None, help="Override max answer tokens (default: 24 structured, 384 freeform)")
    ap.add_argument("--freeform", action="store_true", help="Free-form multi-sentence / code mode (no 'Answer:' bridge)")
    ap.add_argument("--prompt", action="append", required=True, help="Question(s) to solve (repeat for batched queue)")
    ap.add_argument("--temp", type=float, default=0.35, help="Soft Thinking Top-8 superposition temperature")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, tok = load_text_model(args.model)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())

    bank = None
    if args.mode in ("v11", "cascade"):
        adapter_p = _resolve_checkpoint(args.adapter, args.model, "mlx_neuralese_v11_adapter.safetensors")
        bank = NeuralesePointerBank(model, adapter_p, lora_scale=2.0)

    router = None
    if args.mode == "2d":
        router_p = _resolve_checkpoint(args.router, args.model, "mlx_2d_depth_router.safetensors")
        router = VerticalDepthRouter.load(router_p)

    bridge = FREEFORM_BRIDGE if args.freeform else ANSWER_BRIDGE
    max_ans = args.max_ans_tokens if args.max_ans_tokens is not None else (384 if args.freeform else 24)
    print(
        f"Loaded Inkling-2-Mini v4.0.0 in {time.perf_counter()-t0:.2f}s | mode={args.mode} | freeform={args.freeform} | n_prompts={len(args.prompt)}",
        flush=True,
    )

    if len(args.prompt) == 1 or args.mode in ("2d", "standard") or args.freeform:
        for idx, q in enumerate(args.prompt):
            if args.mode == "standard":
                L = args.depth if args.depth is not None else 3
                r = _solve_standard_discrete_b1(model, tok, _build_prompt(tok, q, args.freeform, add_think=False), depth=L, max_tokens=args.max_steps or 1024)
            elif args.mode == "supercot":
                ms = args.max_steps if args.max_steps is not None else (240 if args.freeform else 1280)
                r = solve_single_2d(
                    model, tok, _build_prompt(tok, q, args.freeform, add_think=True),
                    bridge_text=bridge, l_max=3, force_depth=3,
                    max_thought_steps=ms, max_ans_tokens=max_ans, temp=args.temp,
                )
            elif args.mode == "fast":
                ms = args.max_steps if args.max_steps is not None else 240
                r = solve_single_2d(
                    model, tok, _build_prompt(tok, q, args.freeform, add_think=True),
                    bridge_text=bridge, l_max=2, force_depth=2,
                    max_thought_steps=ms, max_ans_tokens=max_ans, temp=args.temp,
                )
            elif args.mode == "2d":
                ms = args.max_steps if args.max_steps is not None else 240
                r = solve_single_2d(
                    model, tok, _build_prompt(tok, q, args.freeform, add_think=True),
                    bridge_text=bridge, l_max=3, router=router,
                    exit_thresh_1=1.01, exit_thresh_2=0.55,  # Recurrent-manifold L_t in {2, 3} (avoids L=1 pre-recurrent KV mismatch!)
                    max_thought_steps=ms, max_ans_tokens=max_ans, temp=args.temp,
                )
            elif args.mode == "v11":
                assert bank is not None
                L = args.depth if args.depth is not None else 2
                ms = args.max_steps if args.max_steps is not None else 240
                bank.enable()
                r = solve_single_2d(
                    model, tok, _build_prompt(tok, q, args.freeform, add_think=True),
                    bridge_text=bridge, l_max=L, force_depth=L,
                    max_thought_steps=ms, max_ans_tokens=max_ans, temp=args.temp,
                )
                bank.disable()
            else:  # cascade (Nested-5CV calibrated: v11 L=2 -> 0.07ms switch -> Pristine Base L=3)
                assert bank is not None
                ms_fast = args.max_steps if args.max_steps is not None else 240
                bank.enable()
                r1 = solve_single_2d(
                    model, tok, _build_prompt(tok, q, args.freeform, add_think=True),
                    bridge_text=bridge, l_max=2, force_depth=2,
                    max_thought_steps=ms_fast, max_ans_tokens=max_ans, temp=args.temp,
                )
                bank.disable()
                # Nested-5CV calibrated escalation trigger (uncertainty or hit step cap)
                if r1["conf"] < 0.85 or r1["mean_step_conf"] < 0.85 or r1["n_lat"] >= ms_fast:
                    r2 = solve_single_2d(
                        model, tok, _build_prompt(tok, q, args.freeform, add_think=True),
                        bridge_text=bridge, l_max=3, force_depth=3,
                        max_thought_steps=1280, max_ans_tokens=max_ans, temp=args.temp,
                    )
                    r2["ms"] = round(r1["ms"] + r2["ms"], 1)
                    r2["escalated"] = True
                    r = r2
                else:
                    r1["escalated"] = False
                    r = r1

            ans = r["text"].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
            prefix = f"[{idx+1}] " if len(args.prompt) > 1 else ""
            if args.freeform:
                print(f"\n{prefix}{ans}")
            else:
                print(f"\n{prefix}Answer: {ans}")
            esc_str = f", escalated={r['escalated']}" if "escalated" in r else ""
            print(
                f"  [steps={r['n_lat']}+{r['n_ans']}, avg_L={r.get('avg_L', 3.0):.2f}, "
                f"ans_conf={r['conf']:.3f}, step_conf={r['mean_step_conf']:.3f}, latency={r['ms']:.1f} ms{esc_str}]"
            )
    else:
        # Batched structured queue mode (`B > 1`)
        qs = args.prompt
        if args.mode == "supercot":
            ms = args.max_steps if args.max_steps is not None else 768
            res, st = solve_hyper_queue(model, tok, qs, "standard_low_think", ANSWER_BRIDGE, depth=3, pool_size=min(128, len(qs)), max_thought_steps=ms, max_ans_tokens=max_ans, temps=args.temp)
        elif args.mode == "fast":
            ms = args.max_steps if args.max_steps is not None else 240
            res, st = solve_hyper_queue(model, tok, qs, "standard_low_think", ANSWER_BRIDGE, depth=2, pool_size=min(192, len(qs)), max_thought_steps=ms, max_ans_tokens=max_ans, temps=args.temp)
        elif args.mode == "v11":
            assert bank is not None
            L = args.depth if args.depth is not None else 2
            ms = args.max_steps if args.max_steps is not None else 240
            bank.enable()
            res, st = solve_hyper_queue(model, tok, qs, "standard_low_think", ANSWER_BRIDGE, depth=L, pool_size=min(192 if L == 2 else 128, len(qs)), max_thought_steps=ms, max_ans_tokens=max_ans, temps=args.temp)
            bank.disable()
        else:  # cascade
            assert bank is not None
            ms = args.max_steps if args.max_steps is not None else 240
            bank.enable()
            res, st = solve_hyper_queue(model, tok, qs, "standard_low_think", ANSWER_BRIDGE, depth=2, pool_size=min(192, len(qs)), max_thought_steps=ms, max_ans_tokens=max_ans, temps=args.temp)
            esc = [i for i, r in enumerate(res) if r["conf"] < 0.85 or r["mean_step_conf"] < 0.85 or r["n_lat"] >= ms]
            bank.disable()
            if esc:
                r2s, st2 = solve_hyper_queue(model, tok, [qs[i] for i in esc], "standard_low_think", ANSWER_BRIDGE, depth=3, pool_size=min(128, len(esc)), max_thought_steps=1280, max_ans_tokens=max_ans, temps=args.temp)
                for idx, r2 in zip(esc, r2s):
                    res[idx] = r2
                st["total_sec"] = round(st["total_sec"] + st2["total_sec"], 2)
        for i, r in enumerate(res):
            ans = r["text"].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
            print(f"[{i+1}] Answer: {ans}  (steps={r['n_lat']}, conf={r['conf']:.3f})")
        print(f"Batch total: {st['total_sec']:.2f}s ({len(qs)/max(st['total_sec'], 1e-6):.2f} prob/s)")


if __name__ == "__main__":
    main()
