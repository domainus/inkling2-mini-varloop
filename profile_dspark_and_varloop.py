"""Test Variable-Depth DSpark (L=1..4) on oQ4e + exact acceptance rate & parity on chat-formatted prompts."""
import asyncio
import json
import time
from pathlib import Path

import mlx.core as mx

from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig
from omlx.patches.inkling2.dspark import (
    Inkling2DSparkConfig,
    Inkling2DSparkModel,
    DRAFT_FILENAME,
    _DRAFT_QUANT,
    wrap_inkling2_dspark,
)
import mlx.nn as nn

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"


def varloop_dspark_taps(num_passes: int) -> list[int]:
    """Map DSpark's 4 semantic taps (prelude-end, mid-core, pre-coda, final-norm) to any loop depth L."""
    # Core is layers 6..18 (12 layers per pass); prelude = 6; coda = 6.
    # Total visits = 12 + 12 * L.
    # At L=3 -> [5, 23, 41, 48] (exact original mtp_config.target_layer_ids!).
    num_visits = 12 + 12 * num_passes
    pre_coda = 6 + 12 * num_passes - 1
    mid_core = 5 + 6 * num_passes
    return [5, mid_core, pre_coda, num_visits]


def set_loop_passes(model, num_passes: int):
    model.args.text.loop_config["num_passes"] = int(num_passes)
    model.model.args.loop_config["num_passes"] = int(num_passes)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def load_varloop_dspark_drafter(model_path: str, target_model, num_passes: int, depth: int | None = None, fixed: bool = False):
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


async def bench_depth(L: int, prompts: dict[str, str]):
    print(f"\n================ oQ4e VarLoop Depth L={L} (taps={varloop_dspark_taps(L)}) ================", flush=True)
    cfg = SchedulerConfig(max_num_seqs=16, paged_ssd_cache_dir=None)
    eng = BatchedEngine(MODEL_PATH, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes(target, L)

    # Apply chat template (how Inkling-2-Mini + DSpark were actually trained!)
    tok = eng._tokenizer
    formatted = {}
    for name, user_msg in prompts.items():
        formatted[name] = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )

    # Warmup
    _ = await eng.generate(formatted["code_python"], max_tokens=24, temperature=0.0)

    # 1. No DSpark baseline at depth L
    res = {"L": L, "taps": varloop_dspark_taps(L), "no_dspark": {}, "dspark": {}}
    baselines = {}
    for name, prompt in formatted.items():
        t0 = time.perf_counter()
        o = await eng.generate(prompt, max_tokens=256, temperature=0.0)
        dt = time.perf_counter() - t0
        tps = o.completion_tokens / dt
        baselines[name] = o.text
        res["no_dspark"][name] = {"tokens": o.completion_tokens, "sec": round(dt, 3), "tok_s": round(tps, 2)}
        print(f"  [No-DSpark L={L}] {name:14s}: {o.completion_tokens:3d} tok in {dt:.2f}s = {tps:6.2f} tok/s ({tps/16.85:4.2f}x MPS)", flush=True)

    # 2. Variable-Depth DSpark at depth L
    drafter = load_varloop_dspark_drafter(MODEL_PATH, target, num_passes=L, depth=7, fixed=False)
    eng.set_dflash_drafter(drafter)

    # Instrument acceptance via drafter._controller or patch record
    accepted_log = []
    orig_commit = getattr(drafter, "commit", None)
    if orig_commit is not None:
        def wrapped_commit(*args, **kwargs):
            r = orig_commit(*args, **kwargs)
            # args typically include accepted counts
            for a in args:
                if isinstance(a, (list, tuple)) and a and all(isinstance(x, int) for x in a):
                    accepted_log.extend(a)
                    break
                if isinstance(a, int):
                    accepted_log.append(a)
                    break
            return r
        drafter.commit = wrapped_commit

    _ = await eng.generate(formatted["code_python"], max_tokens=32, temperature=0.0)

    for name, prompt in formatted.items():
        accepted_log.clear()
        t0 = time.perf_counter()
        o = await eng.generate(prompt, max_tokens=256, temperature=0.0)
        dt = time.perf_counter() - t0
        tps = o.completion_tokens / dt
        exact = o.text == baselines[name]
        base_tps = res["no_dspark"][name]["tok_s"]
        mean_acc = (sum(accepted_log) / len(accepted_log)) if accepted_log else None
        res["dspark"][name] = {
            "tokens": o.completion_tokens,
            "sec": round(dt, 3),
            "tok_s": round(tps, 2),
            "speedup_vs_no_dspark": round(tps / base_tps, 2),
            "speedup_vs_mps_L3": round(tps / 16.85, 2),
            "exact_parity": exact,
            "mean_accepted_drafts": round(mean_acc, 2) if mean_acc is not None else None,
        }
        acc_str = f"mean_acc={mean_acc:.2f}" if mean_acc is not None else ""
        print(
            f"  [DSpark    L={L}] {name:14s}: {o.completion_tokens:3d} tok in {dt:.2f}s = {tps:6.2f} tok/s "
            f"({tps/base_tps:.2f}x DSpark, {tps/16.85:5.2f}x MPS) | parity={exact} {acc_str}",
            flush=True,
        )

    await eng.stop()
    mx.clear_cache()
    return res


async def main():
    prompts = {
        "code_python": (
            "Write a clean Python implementation of an LRU cache with O(1) get and put "
            "operations using a doubly linked list and dictionary, without using OrderedDict."
        ),
        "math_gsm8k": (
            "Solve this math problem concisely and end with #### <number>.\n\n"
            "A store sells notebooks for $4 each and pens for $1.50 each. "
            "Maya buys 7 notebooks and 12 pens. She pays with a $50 bill. How much change does she get?"
        ),
        "json_struct": (
            "Generate a JSON array of 10 planets and moons in our solar system with fields: "
            "name, type, orbital_period_days, diameter_km, and notable_feature."
        ),
        "prose_tech": (
            "Write a concise technical explanation of how speculative decoding guarantees exact "
            "lossless output equivalence with the target autoregressive language model."
        ),
    }

    all_res = {}
    for L in [1, 2, 3, 4]:
        all_res[f"L{L}"] = await bench_depth(L, prompts)

    out_path = Path("results/varloop_dspark_depths.json")
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved Variable-Depth DSpark results to {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
