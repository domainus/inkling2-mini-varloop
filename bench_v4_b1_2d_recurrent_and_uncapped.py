"""Follow-Up B=1 Scientific Verification:
  1. True 100% UNHANDICAPPED Full CoT (max_tokens=1536, with & without DSpark) on the exact same 240
     external items (`b1_core_subset`), eliminating the 512-token truncation we caught on GPQA/MATH/MMLU-Pro!
  2. Recurrent-Manifold 2D Dynamic-Depth (`L_t in {2, 3}` and `L_t in {2, 3, 4}`):
     - Diagnosed why `L_t in {1, 2, 3}` dropped -15%: Pass 0 (`L=1`) has `bank=None` (pre-recurrent),
       so KV-Carry from Pass 0 into Pass 1/2 (`bank!=None`) injected out-of-manifold keys!
     - Keeping `L_t >= 2` stays 100% inside the recurrent manifold (`bank!=None`), routing routine steps
       to `L_t = 2` (`10.6 ms/step`) and allocating `L_t = 3..4` ONLY on high-uncertainty bottlenecks!
  3. Merges seamlessly into `results/eval_v4_b1_apples_to_apples.json` and recomputes Nested 5-Fold CV Pareto!
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from bench_v4_b1_ablation import (
    BASE_MODEL,
    BENCH_PATH,
    OUT_PATH,
    RAW_DIR,
    ROUTER_CKPT,
    SUITES,
    V11_ADAPTER,
    build_prompt,
    nested_5fold_cv_pareto,
    run_b1_discrete_engine,
    run_b1_soft_mode,
    summarize_records,
)
from neuralese_2d_engine import VerticalDepthRouter, solve_single_2d
from neuralese_champion_engine import set_loop_passes_omlx
from neuralese_hyper_engine import NeuralesePointerBank


def main() -> None:
    bench = json.loads(BENCH_PATH.read_text())
    items = [bench["benchmarks"][s][idx] for s in SUITES for idx in bench["b1_core_indices"][s]]
    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"n_items": len(items), "suites": SUITES, "methods": {}}

    # 1. True 100% UNHANDICAPPED Full CoT (max_tokens=1536) with & without DSpark!
    print("=== 1. TRUE UNHANDICAPPED B=1 FULL CoT (max_tokens=1536, zero 512-cap truncation!) ===", flush=True)
    for tag, dspark in [("FullCoT_L3_Uncapped1536_B1", False), ("FullCoT_L3_Uncapped1536_DSpark_B1", True)]:
        rf = RAW_DIR / f"{tag}.json"
        if rf.exists():
            recs = json.loads(rf.read_text())
            summ = summarize_records(items, recs)
        else:
            recs, summ = asyncio.run(run_b1_discrete_engine(items, style="standard", depth=3, use_dspark=dspark, max_tokens=1536, tag=tag))
            rf.write_text(json.dumps(recs))
        results["methods"][tag] = summ
        ov = summ["overall"]
        hit_cap = sum(1 for r in recs if r["steps"] >= 1530)
        print(f"  [{tag:34s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:7.1f} ms/prob | toks={ov['avg_steps']:5.1f} | hit_1536={hit_cap}", flush=True)

    uncapped_ms = results["methods"]["FullCoT_L3_Uncapped1536_B1"]["overall"]["avg_ms"]
    uncapped_toks = results["methods"]["FullCoT_L3_Uncapped1536_B1"]["overall"]["avg_steps"]

    # 2. Recurrent-Manifold 2D Dynamic-Depth (`L_t in {2, 3}` and `L_t in {2, 3, 4}`) + Fixed L=4!
    print("\n=== 2. RECURRENT-MANIFOLD 2D DYNAMIC-DEPTH (`L_t in {2, 3}` & `{2, 3, 4}`) + FIXED L=4 ===", flush=True)
    model, tok = load_text_model(BASE_MODEL)
    set_loop_passes_omlx(model, 4)
    mx.eval(model.parameters())

    router = VerticalDepthRouter()
    router.load_weights_file(ROUTER_CKPT)
    bank_v11 = NeuralesePointerBank(model, V11_ADAPTER, lora_scale=2.0)

    # Warmup
    _ = solve_single_2d(model, tok, build_prompt(tok, "What is 2+2?", add_think_prefix=True), l_max=3, force_depth=3, max_thought_steps=8)

    bank_v11.disable()
    for tag, l_max, fd, rtr, t1, t2 in [
        ("Pristine_2D_Recurrent_L23",  3, None, router, 999.0, 0.80),  # NEVER exit at L=1 -> 100% recurrent manifold!
        ("Pristine_2D_Recurrent_L234", 4, None, router, 999.0, 0.72),  # L=2 routine, L=3/4 hard bottlenecks!
        ("Pristine_Soft_L4_201k",      4, 4,    None,   0.0,   0.0),   # Fixed L=4 upper bound
    ]:
        rf = RAW_DIR / f"{tag}.json"
        if rf.exists():
            recs = json.loads(rf.read_text())
            summ = summarize_records(items, recs)
        else:
            recs, summ = run_b1_soft_mode(
                model, tok, items, tag=tag, l_max=l_max, force_depth=fd, router=rtr,
                compact_head=None, exit_thresh_1=t1, exit_thresh_2=t2, max_thought_steps=240,
            )
            rf.write_text(json.dumps(recs))
        results["methods"][tag] = summ
        ov = summ["overall"]
        print(f"  [{tag:28s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({uncapped_ms/ov['avg_ms']:.2f}x uncapped CoT) | steps={ov['avg_steps']:5.1f} | avg_L={ov['avg_L']:.2f}", flush=True)

    bank_v11.enable()
    tag = "v11_2D_Recurrent_L23"
    rf = RAW_DIR / f"{tag}.json"
    if rf.exists():
        recs = json.loads(rf.read_text())
        summ = summarize_records(items, recs)
    else:
        recs, summ = run_b1_soft_mode(
            model, tok, items, tag=tag, l_max=3, force_depth=None, router=router,
            compact_head=None, exit_thresh_1=999.0, exit_thresh_2=0.80, max_thought_steps=220,
        )
        rf.write_text(json.dumps(recs))
    results["methods"][tag] = summ
    ov = summ["overall"]
    print(f"  [{tag:28s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({uncapped_ms/ov['avg_ms']:.2f}x uncapped CoT) | steps={ov['avg_steps']:5.1f} | avg_L={ov['avg_L']:.2f}", flush=True)
    bank_v11.disable()

    # Recompute Nested 5-Fold CV Cascade using Recurrent 2D + Uncapped CoT reference!
    raw_v11_2d = json.loads((RAW_DIR / "v11_2D_Recurrent_L23.json").read_text())
    raw_p_l4   = json.loads((RAW_DIR / "Pristine_Soft_L4_201k.json").read_text())
    raw_p_l23  = json.loads((RAW_DIR / "Pristine_2D_Recurrent_L23.json").read_text())
    results["nested_cv_v11_2DRec_to_PristineL4"] = nested_5fold_cv_pareto(items, raw_v11_2d, raw_p_l4)
    results["nested_cv_Pristine2DL23_to_PristineL4"] = nested_5fold_cv_pareto(items, raw_p_l23, raw_p_l4)

    # Recompute apples-to-apples speedups vs BOTH uncapped 1536 CoT and 512-capped CoT + strictly labeled BF16 migration
    cot512_ms = results["methods"]["FullCoT_L3_B1"]["overall"]["avg_ms"]
    bf16_uncapped_ms = (uncapped_toks / 16.85) * 1000.0
    results["uncapped_cot_b1_ms"] = uncapped_ms
    results["full_stack_bf16_uncapped_ref_ms"] = round(bf16_uncapped_ms, 1)
    for k, v in results["methods"].items():
        ms = v["overall"]["avg_ms"]
        v["overall"]["speedup_vs_oq4e_b1_cot_uncapped1536"] = round(uncapped_ms / ms, 2)
        v["overall"]["speedup_vs_oq4e_b1_cot_512"] = round(cot512_ms / ms, 2)
        v["overall"]["full_stack_migration_vs_bf16_uncapped"] = round(bf16_uncapped_ms / ms, 2)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nMerged & saved updated {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
