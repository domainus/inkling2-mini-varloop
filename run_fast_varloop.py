#!/usr/bin/env python3
"""Fast inference CLI for Inkling-2-Mini-Heretic-VarLoop-oQ4e on Apple Silicon (M5 Max NAX + Variable-Depth DSpark).

Features:
  - Dynamic loop depth L = 1..6 (or --depth auto for confidence-gated L=2 -> L=4 routing)
  - Variable-Depth DSpark lossless 7-token speculative decoding across ALL depths L = 1..6
  - Optional LoopCD-Logits contrastive decoding (--loopcd) for boosted reasoning at L=3
  - Zero intelligence loss vs PyTorch BF16 master (actually higher GSM8K and lower Wiki NLL)

Example usage (from workspace with .venv-omlx):
  .venv-omlx/bin/python run_fast_varloop.py --prompt "Implement an O(1) LRU cache in Python" --depth 3
  .venv-omlx/bin/python run_fast_varloop.py --prompt "Solve: 17 * 24 + 38" --depth auto
  .venv-omlx/bin/python run_fast_varloop.py --interactive --depth 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig
from omlx.patches.inkling2.dspark import (
    DRAFT_FILENAME,
    Inkling2DSparkConfig,
    Inkling2DSparkModel,
    _DRAFT_QUANT,
    wrap_inkling2_dspark,
)

DEFAULT_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"


def varloop_dspark_taps(num_passes: int) -> list[int]:
    """Map DSpark's 4 semantic hidden-state taps to any VarLoop pass count L in 1..6."""
    num_visits = 12 + 12 * num_passes
    pre_coda = 6 + 12 * num_passes - 1
    mid_core = 5 + 6 * num_passes
    return [5, mid_core, pre_coda, num_visits]


def set_loop_passes(model, num_passes: int) -> None:
    model.args.text.loop_config["num_passes"] = int(num_passes)
    model.model.args.loop_config["num_passes"] = int(num_passes)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def load_varloop_dspark_drafter(model_path: str, target_model, num_passes: int, depth: int = 7, fixed: bool = False):
    p = Path(model_path)
    raw_cfg = json.loads((p / "config.json").read_text())
    cfg = Inkling2DSparkConfig.from_target_config(raw_cfg)
    cfg.target_layer_ids = varloop_dspark_taps(num_passes)
    draft_model = Inkling2DSparkModel(cfg)
    weights = mx.load(str(p / DRAFT_FILENAME))
    draft_model.load_weights(list(weights.items()), strict=True)
    nn.quantize(
        draft_model,
        **_DRAFT_QUANT,
        class_predicate=lambda name, m: isinstance(m, nn.Linear) and name.startswith("layers."),
    )
    mx.eval(draft_model.parameters())
    draft_model.bind(target_model)
    return wrap_inkling2_dspark(draft_model, str(p), depth=depth, fixed=fixed)


def choose_adaptive_depth(target_model, tokenizer, formatted_prompt: str, tau: float = 0.50) -> tuple[int, float]:
    """Run a single L=2 prefill probe; escalate to L=4 if top-2 probability margin < tau."""
    set_loop_passes(target_model, 2)
    ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)
    logits = target_model(mx.array([ids], dtype=mx.int32))[0, -1, :].astype(mx.float32)
    probs = mx.softmax(logits, axis=-1)
    top2 = mx.topk(probs, 2)
    mx.eval(top2)
    vals = sorted([float(x) for x in top2.tolist()], reverse=True)
    margin = vals[0] - vals[1]
    chosen = 2 if margin >= tau else 4
    return chosen, margin


async def run_cli(args: argparse.Namespace) -> None:
    cfg = SchedulerConfig(max_num_seqs=16, paged_ssd_cache_dir=None)
    eng = BatchedEngine(args.model, scheduler_config=cfg)
    t_load = time.perf_counter()
    await eng.start()
    target = eng.prepare_dflash_target()
    tok = eng._tokenizer

    drafter_cache: dict[int, object] = {}

    def configure_depth(L: int) -> None:
        set_loop_passes(target, L)
        if args.loopcd and L >= 2 and hasattr(target, "enable_loopcd"):
            target.enable_loopcd(skip_thinking=False)
        else:
            target.model._reference_visits = ()
            target.model._caches_thinking_flags = False
        if args.dspark:
            if L not in drafter_cache:
                drafter_cache[L] = load_varloop_dspark_drafter(args.model, target, L, depth=args.dspark_depth)
            eng.set_dflash_drafter(drafter_cache[L])

    fixed_depth = None if args.depth == "auto" else int(args.depth)
    if fixed_depth is not None:
        configure_depth(fixed_depth)

    print(
        f"[VarLoop-oQ4e] Loaded in {time.perf_counter() - t_load:.2f}s | "
        f"depth={args.depth} | dspark={args.dspark} | loopcd={args.loopcd}",
        file=sys.stderr,
    )

    async def answer_one(user_prompt: str) -> None:
        formatted = tok.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=args.reasoning_effort,
        )
        if fixed_depth is None:
            L, margin = choose_adaptive_depth(target, tok, formatted, tau=args.tau)
            configure_depth(L)
            depth_info = f"auto->L={L} (margin={margin:.2f})"
        else:
            L = fixed_depth
            depth_info = f"L={L}"

        t0 = time.perf_counter()
        out = await eng.generate(
            formatted,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        dt = time.perf_counter() - t0
        tps = out.completion_tokens / max(dt, 1e-6)
        print(out.text)
        print(
            f"\n--- [{depth_info} | {out.completion_tokens} tok in {dt:.2f}s = {tps:.1f} tok/s "
            f"({tps / 16.85:.2f}x vs MPS BF16 L=3)] ---",
            file=sys.stderr,
        )

    try:
        if args.interactive:
            print("Interactive VarLoop-oQ4e chat (Ctrl-D or 'exit' to quit):", file=sys.stderr)
            while True:
                try:
                    line = input("\n> ").strip()
                except EOFError:
                    break
                if not line or line.lower() in {"exit", "quit"}:
                    break
                await answer_one(line)
        else:
            await answer_one(args.prompt)
    finally:
        await eng.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Fast Apple Silicon inference for Inkling-2-Mini-Heretic-VarLoop-oQ4e")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path to VarLoop oQ4e/oQ8e/NVFP4 checkpoint")
    p.add_argument("--prompt", default="Explain why speculative decoding is mathematically lossless in 3 bullet points.")
    p.add_argument("--interactive", action="store_true", help="Run interactive REPL")
    p.add_argument("--depth", default="3", choices=["1", "2", "3", "4", "5", "6", "auto"], help="Loop passes (1..6 or auto)")
    p.add_argument("--tau", type=float, default=0.50, help="Confidence margin threshold for --depth auto (L=2 -> L=4)")
    p.add_argument("--dspark", action=argparse.BooleanOptionalAction, default=True, help="Enable Variable-Depth DSpark speculative decoding")
    p.add_argument("--dspark-depth", type=int, default=7, help="DSpark speculative block depth (1..7)")
    p.add_argument("--loopcd", action="store_true", help="Enable LoopCD-Logits contrastive decoding")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high"])
    args = p.parse_args()
    asyncio.run(run_cli(args))


if __name__ == "__main__":
    main()
