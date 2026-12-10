"""Matched-Budget Uncapped (max_thought_steps=1280) B=1 Soft Thinking vs Uncapped1536 Full CoT (240 External Items).

Ensures a 100% apples-to-apples, zero-handicap B=1 comparison against `FullCoT_L3_Uncapped1536_B1` (83.33%, 10,705 ms):
  - `Pristine_Soft_L2_Uncapped1280`
  - `Pristine_Soft_L3_Uncapped1280`
  - `v11_Soft_L2_Uncapped1280`
  - Strict Nested 5-Fold CV Cascade (`v11_Soft_L2_Uncapped1280 -> Pristine_Soft_L3_Uncapped1280`)
    & Fixed-Budget Pareto Curves (0%, 10%, 25%, 50%, 100%)!
Merges cleanly into `results/eval_v4_b1_apples_to_apples.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from bench_v4_b1_ablation import (
    BASE_MODEL,
    BENCH_PATH,
    OUT_PATH,
    RAW_DIR,
    SUITES,
    V11_ADAPTER,
    build_prompt,
    nested_5fold_cv_pareto,
    run_b1_soft_mode,
    summarize_records,
)
from neuralese_2d_engine import solve_single_2d
from neuralese_champion_engine import set_loop_passes_omlx
from neuralese_hyper_engine import NeuralesePointerBank


def main() -> None:
    bench = json.loads(BENCH_PATH.read_text())
    items = [bench["benchmarks"][s][idx] for s in SUITES for idx in bench["b1_core_indices"][s]]
    results = json.loads(OUT_PATH.read_text())
    uncapped_ms = results["methods"]["FullCoT_L3_Uncapped1536_B1"]["overall"]["avg_ms"]
    uncapped_toks = results["methods"]["FullCoT_L3_Uncapped1536_B1"]["overall"]["avg_steps"]
    cot512_ms = results["methods"]["FullCoT_L3_B1"]["overall"]["avg_ms"]
    bf16_uncapped_ms = (uncapped_toks / 16.85) * 1000.0

    model, tok = load_text_model(BASE_MODEL)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())
    bank_v11 = NeuralesePointerBank(model, V11_ADAPTER, lora_scale=2.0)

    _ = solve_single_2d(model, tok, build_prompt(tok, "What is 2+2?", add_think_prefix=True), l_max=3, force_depth=3, max_thought_steps=8)

    raw_u = {}
    for tag, use_v11, fd in [
        ("Pristine_Soft_L2_Uncapped1280", False, 2),
        ("Pristine_Soft_L3_Uncapped1280", False, 3),
        ("v11_Soft_L2_Uncapped1280",      True,  2),
    ]:
        if use_v11:
            bank_v11.enable()
        else:
            bank_v11.disable()
        rf = RAW_DIR / f"{tag}.json"
        if rf.exists():
            recs = json.loads(rf.read_text())
            summ = summarize_records(items, recs)
        else:
            recs, summ = run_b1_soft_mode(
                model, tok, items, tag=tag, l_max=3, force_depth=fd,
                compact_head=None, max_thought_steps=1280,
            )
            rf.write_text(json.dumps(recs))
        raw_u[tag] = recs
        results["methods"][tag] = summ
        ov = summ["overall"]
        ov["speedup_vs_oq4e_b1_cot_uncapped1536"] = round(uncapped_ms / ov["avg_ms"], 2)
        ov["speedup_vs_oq4e_b1_cot_512"] = round(cot512_ms / ov["avg_ms"], 2)
        ov["full_stack_migration_vs_bf16_uncapped"] = round(bf16_uncapped_ms / ov["avg_ms"], 2)
        print(
            f"  [{tag:30s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | "
            f"{ov['avg_ms']:7.1f} ms ({ov['speedup_vs_oq4e_b1_cot_uncapped1536']:.2f}x uncapped CoT) | steps={ov['avg_steps']:5.1f}",
            flush=True,
        )
    bank_v11.disable()

    # Leak-free Nested 5-Fold CV Cascade on MATCHED UNCAPPED modes!
    results["nested_cv_v11L2Uncapped_to_PristineL3Uncapped"] = nested_5fold_cv_pareto(
        items, raw_u["v11_Soft_L2_Uncapped1280"], raw_u["Pristine_Soft_L3_Uncapped1280"]
    )
    results["nested_cv_PristineL2Uncapped_to_PristineL3Uncapped"] = nested_5fold_cv_pareto(
        items, raw_u["Pristine_Soft_L2_Uncapped1280"], raw_u["Pristine_Soft_L3_Uncapped1280"]
    )
    for cname in ("nested_cv_v11L2Uncapped_to_PristineL3Uncapped", "nested_cv_PristineL2Uncapped_to_PristineL3Uncapped"):
        print(f"\n  [{cname}]", flush=True)
        for bk, bv in results[cname]["fixed_budget_pareto"].items():
            ov = bv["overall"]
            print(f"    {bk:12s} (esc={ov['actual_escalation_pct']:4.1f}%): micro={ov['micro_accuracy']*100:5.2f}% | {ov['avg_ms']:7.1f} ms ({uncapped_ms/ov['avg_ms']:.2f}x uncapped CoT)", flush=True)
        ov = results[cname]["nested_5fold_cv_optimal"]["overall"]
        print(f"    NESTED-5CV  (esc={ov['actual_escalation_pct']:4.1f}%): micro={ov['micro_accuracy']*100:5.2f}% | {ov['avg_ms']:7.1f} ms ({uncapped_ms/ov['avg_ms']:.2f}x uncapped CoT)", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nUpdated {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
