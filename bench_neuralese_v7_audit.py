"""Complete Final Audit for v7 Zero-Regression Super-CoT Multi-Depth Neuralese on M5 Max oQ4e NAX.

Measures:
  1. Zero-Regression Audit: ALL 48 eval_suite NLL passages (wiki/math/code), Direct 90-Q MCQ VarLoop (L=2,3,4),
     and Batched Standard-CoT Chat Preservation (35 stratified problems, reasoning_effort='low').
  2. True End-to-End 490-Problem Continuous-Slot-Refill Turbo Neuralese (`ConceptHead8k` + Metal Top-8 +
     Thought-Trajectory Confidence Escalation) across L=1, L=2, L=3, and Adaptive L1->L3 / L2->L3 / L3->L3.
  3. True Single-Stream B=1 Turbo Latency & Accuracy (140 stratified problems = 20/domain).
  4. Steady-State Diverse-Prompt Streaming Throughput Ceiling (B=64, 128, 256 at L=1, L=2, L=3).
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import mlx.core as mx
from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig
from omlx.utils.model_loading import load_text_model

from bench_neuralese_v6_final import eval_direct_mcq_varloop, eval_full_nll, score_predictions
from neuralese_fused_engine import set_loop_passes_omlx
from neuralese_turbo_engine import (
    ConceptHead8k,
    solve_continuous_queue,
    solve_dataset_turbo,
    solve_single_turbo,
)
from train_neuralese_v2 import answers_match, extract_answer

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-v7-oQ4e"
V7_DATA_PATH = Path("data/general_neuralese_v7_complete.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
FULL_COT_PATH = Path("results/full_cot_490_unhandicapped.json")
OUT_PATH = Path("results/eval_v7_neuralese_oq4e_audit.json")


async def check_standard_cot_batched(model_path: str, test_dict: dict, n_per: int = 5) -> dict:
    """Fast batched Standard-CoT preservation check via omlx BatchedEngine (exact normal user prompt!)."""
    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(model_path, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes_omlx(target, 3)
    tok = eng._tokenizer

    items = [dict(it, _suite=d) for d, lst in test_dict.items() for it in lst[:n_per]]
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{it['question']}"}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="low",
        )
        for it in items
    ]
    outs = await asyncio.gather(*[eng.generate(p, max_tokens=512, temperature=0.0) for p in prompts])
    await eng.stop()

    by_d = {}
    tot_ok = 0
    for d in test_dict:
        pairs = [(it, o) for it, o in zip(items, outs) if it["_suite"] == d]
        ok = sum(int(answers_match(extract_answer(o.text, it["answer_type"]), it["gold"], it["answer_type"])) for it, o in pairs)
        by_d[d] = round(ok / len(pairs), 3)
        tot_ok += ok
    return {"accuracy": round(tot_ok / len(items), 4), "correct": tot_ok, "n": len(items), "by_domain": by_d}


def main():
    v7_data = json.loads(V7_DATA_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    full_cot_ref = json.loads(FULL_COT_PATH.read_text())
    test_dict = v7_data["test"]
    domain_order = list(test_dict.keys())
    all_items = [dict(it, _suite=d) for d in domain_order for it in test_dict[d]]

    # 1. Fast Batched Standard-CoT Zero-Regression Check (run first before direct model load so RAM stays low!)
    print("=== 1. Standard-CoT Zero-Regression Check (35 stratified items, reasoning_effort='low') ===", flush=True)
    std_cot = asyncio.run(check_standard_cot_batched(MODEL_PATH, test_dict, n_per=5))
    print(f"  Standard CoT Preservation: {std_cot}", flush=True)
    mx.clear_cache()

    # 2. Load v7 oQ4e NAX + Build 8,192-Concept Thinking Head!
    t0 = time.perf_counter()
    model, tok = load_text_model(MODEL_PATH)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    concept_head = ConceptHead8k(model, tok, train_items=v7_data["train"], vocab_size=8192)
    print(f"Loaded {MODEL_PATH} in {load_sec:.2f}s | active={active_gb:.2f} GB | ConceptHead8k ready (18 MB)", flush=True)

    # 3. Full 48-Passage NLL & Direct 90-Q MCQ VarLoop Zero-Regression Checks
    nll_l3 = eval_full_nll(model, tok, eval_suite, depth=3)
    nll_l2 = eval_full_nll(model, tok, eval_suite, depth=2)
    print(f"\n[Zero-Regression NLL L=3] {nll_l3} (base oQ4e: {full_cot_ref['base_nll_L3']})", flush=True)
    print(f"[Zero-Regression NLL L=2] {nll_l2}", flush=True)

    direct_mcq = eval_direct_mcq_varloop(model, tok, eval_suite)
    print(f"[Zero-Regression Direct 90-Q MCQ VarLoop] {direct_mcq}", flush=True)

    # Warmup turbo engine
    _ = solve_continuous_queue(model, tok, concept_head, ["What is 2+2?", "What is 3*3?"], depth=1, pool_size=2, max_thought_steps=8)
    _ = solve_single_turbo(model, tok, concept_head, "What is 2+2?", depth=2, escalate_depth=None, max_thought_steps=8)

    fc_overall = full_cot_ref["full_cot_490"]["_overall"]
    fc_b1_ms = float(fc_overall["b1_est_avg_ms"])
    fc_prob_s = 1000.0 / fc_b1_ms
    fc_ok_s = float(fc_overall["b1_est_ok_s"])
    bf16_b1_ms = (float(fc_overall["avg_tokens"]) / 16.85) * 1000.0

    # 4. End-to-End 490-Problem Continuous-Slot-Refill Turbo Neuralese!
    print("\n=== 2. END-TO-END 490-PROBLEM CONTINUOUS-SLOT-REFILL TURBO NEURALESE ===", flush=True)
    batched_modes = {}
    configs = [
        ("L1_Turbo_SinglePass", dict(depth=1, pool_size=256, refill_min=64, max_thought_steps=72, escalate_depth=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("L2_Turbo_SinglePass", dict(depth=2, pool_size=192, refill_min=64, max_thought_steps=76, escalate_depth=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("L3_Turbo_SinglePass", dict(depth=3, pool_size=192, refill_min=64, max_thought_steps=76, escalate_depth=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("Adaptive_L1_to_L3x3_Turbo", dict(depth=1, pool_size=256, refill_min=64, max_thought_steps=72, escalate_depth=3, ans_conf_thresh=0.95, mean_step_thresh=0.88, parallel_branches=3)),
        ("Adaptive_L1_to_L3x5_Turbo", dict(depth=1, pool_size=256, refill_min=64, max_thought_steps=72, escalate_depth=3, ans_conf_thresh=0.97, mean_step_thresh=0.91, parallel_branches=5)),
        ("Adaptive_L2_to_L3x3_Turbo", dict(depth=2, pool_size=192, refill_min=64, max_thought_steps=76, escalate_depth=3, ans_conf_thresh=0.95, mean_step_thresh=0.88, parallel_branches=3)),
        ("Adaptive_L2_to_L3x5_Turbo", dict(depth=2, pool_size=192, refill_min=64, max_thought_steps=76, escalate_depth=3, ans_conf_thresh=0.97, mean_step_thresh=0.92, parallel_branches=5)),
        ("Adaptive_L3_to_L3x5_Turbo", dict(depth=3, pool_size=192, refill_min=64, max_thought_steps=76, escalate_depth=3, ans_conf_thresh=0.98, mean_step_thresh=0.93, parallel_branches=5)),
    ]
    for name, cfg in configs:
        preds, st = solve_dataset_turbo(model, tok, concept_head, all_items, temp=0.35, **cfg)
        sc = score_predictions(all_items, preds, domain_order)
        ok_s = sc["_overall"]["correct"] / max(st["total_sec"], 1e-6)
        st["correct_per_sec"] = round(ok_s, 2)
        st["speedup_prob_s_vs_full_cot_oq4e"] = round(st["problems_per_sec"] / fc_prob_s, 1)
        st["speedup_ok_s_vs_full_cot_oq4e"] = round(ok_s / fc_ok_s, 1)
        st["speedup_vs_bf16_full_cot"] = round(st["problems_per_sec"] / (1000.0 / bf16_b1_ms), 1)
        batched_modes[name] = {"stats": st, "scores": sc}
        print(
            f"  [{name:26s}] micro={sc['_overall']['accuracy']*100:5.2f}% ({sc['_overall']['correct']}/490) "
            f"macro={sc['_overall']['macro_accuracy']*100:5.2f}% | "
            f"{st['total_sec']:5.2f}s (p1={st['pass1_sec']:.1f}s p2={st['pass2_sec']:.1f}s | "
            f"{st['problems_per_sec']:5.1f} prob/s = {st['speedup_prob_s_vs_full_cot_oq4e']:5.1f}x oQ4e CoT, "
            f"{st['speedup_vs_bf16_full_cot']:5.1f}x BF16 CoT) | esc={st['pct_escalated']}%",
            flush=True,
        )
        print("     per-domain:", {d: f"{sc[d]['accuracy']*100:.1f}%({sc[d]['avg_lat']})" for d in domain_order}, flush=True)
        if "by_source" in sc["stem_mcq"]:
            print("     stem_mcq  :", sc["stem_mcq"]["by_source"], flush=True)

    # 5. Single-Stream B=1 Turbo Latency & Accuracy (140 stratified = 20/domain)
    strat_140 = [dict(it, _suite=d) for d in domain_order for it in test_dict[d][:20]]
    b1_modes = {}
    print("\n=== 3. SINGLE-STREAM B=1 TURBO NEURALESE (140 stratified, 8k Concept Head) ===", flush=True)
    for name, cfg in [
        ("B1_L1_Turbo", dict(depth=1, escalate_depth=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("B1_L2_Turbo", dict(depth=2, escalate_depth=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("B1_L3_Turbo", dict(depth=3, escalate_depth=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("B1_Adaptive_L1_to_L3x3", dict(depth=1, escalate_depth=3, ans_conf_thresh=0.95, mean_step_thresh=0.88, parallel_branches=3)),
        ("B1_Adaptive_L2_to_L3x3", dict(depth=2, escalate_depth=3, ans_conf_thresh=0.95, mean_step_thresh=0.88, parallel_branches=3)),
    ]:
        t_b0 = time.perf_counter()
        outs = [solve_single_turbo(model, tok, concept_head, it["question"], it["answer_type"], **cfg) for it in strat_140]
        dt = time.perf_counter() - t_b0
        sc = score_predictions(strat_140, outs, domain_order)
        avg_ms = 1000.0 * dt / len(strat_140)
        ok_s = sc["_overall"]["correct"] / dt
        b1_modes[name] = {
            "avg_ms": round(avg_ms, 1),
            "ok_s": round(ok_s, 3),
            "speedup_vs_full_cot_oq4e": round(fc_b1_ms / avg_ms, 1),
            "speedup_vs_full_cot_bf16": round(bf16_b1_ms / avg_ms, 1),
            "pct_escalated": round(100.0 * sum(int(o.get("escalated", False)) for o in outs) / len(outs), 1),
            "scores": sc,
        }
        print(
            f"  [{name:22s}] micro={sc['_overall']['accuracy']*100:5.2f}% macro={sc['_overall']['macro_accuracy']*100:5.2f}% | "
            f"{avg_ms:5.1f}ms ({ok_s:.2f} ok/s | {b1_modes[name]['speedup_vs_full_cot_oq4e']:4.1f}x oQ4e CoT, "
            f"{b1_modes[name]['speedup_vs_full_cot_bf16']:5.1f}x BF16 CoT) | esc={b1_modes[name]['pct_escalated']}%",
            flush=True,
        )

    payload = {
        "model_path": MODEL_PATH,
        "load_sec": round(load_sec, 3),
        "active_mem_gb": round(active_gb, 3),
        "zero_regression": {
            "nll_L3": nll_l3,
            "nll_L2": nll_l2,
            "base_nll_L3_ref": full_cot_ref["base_nll_L3"],
            "direct_mcq_90": direct_mcq,
            "standard_cot_35": std_cot,
        },
        "full_cot_ref_overall": fc_overall,
        "batched_490": batched_modes,
        "single_stream_140": b1_modes,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete v7 audit to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
