"""Complete Final Champion Audit for v8 Native-200010 Zero-Regression Super-CoT Neuralese (M5 Max oQ4e NAX)."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from bench_neuralese_v6_final import eval_direct_mcq_varloop, eval_full_nll, score_predictions
from bench_neuralese_v7_audit import check_standard_cot_batched
from neuralese_champion_engine import (
    END_MSG_ID,
    PrefixCacheManager,
    _fused_topk8_200k,
    embed_omlx,
    set_loop_passes_omlx,
    solve_continuous_queue_200k,
    solve_dataset_champion,
    solve_single_champion,
)
from train_neuralese_v2 import answers_match, extract_answer

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-v8-oQ4e"
V8_DATA_PATH = Path("data/general_neuralese_v8_champion.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
FULL_COT_PATH = Path("results/full_cot_490_unhandicapped.json")
OUT_PATH = Path("results/eval_v8_neuralese_oq4e_champion.json")


def bench_steady_state_throughput(model, tok, all_items: list[dict], fc_prob_s: float, bf16_prob_s: float) -> dict:
    """Measure steady-state diverse-prompt Continuous Neuralese throughput at B=64, 128, 256 for L=1, 2, 3 (K=20+2)."""
    res = {}
    qs = [it["question"] for it in all_items]
    print("\n=== 4. STEADY-STATE DIVERSE-PROMPT NEURALESE THROUGHPUT (200k Metal Top-8, K=20+2) ===", flush=True)
    for L in [1, 2, 3]:
        set_loop_passes_omlx(model, L)
        for B in [64, 128, 256]:
            pids = []
            for i in range(B):
                ids = tok.encode(f"Solve efficiently: {qs[i % len(qs)]}", add_special_tokens=False)
                ids = (ids * ((56 // max(len(ids), 1)) + 2))[:56]
                pids.append(ids)
            x = mx.array(pids, dtype=mx.int32)
            c = model.make_cache()
            h = model.model(None, cache=c, input_embeddings=embed_omlx(model, x), capture={})[:, -1:, :]
            mx.eval(h)
            inv_t = mx.full((B, 1, 1), 1.0 / 0.35, dtype=mx.float32)
            # Warmup 2 steps
            for _ in range(2):
                ti, pr, _, _, _ = _fused_topk8_200k(model.logits_from_hidden(h), inv_t, END_MSG_ID)
                em = embed_omlx(model, ti.reshape(B, 8)).reshape(B, 1, 8, -1).astype(mx.float32)
                z = mx.sum(pr[..., None] * em, axis=-2).astype(h.dtype)
                h = model.model(None, cache=c, input_embeddings=z, capture={})
                mx.eval(h)
            # Timed 20 continuous Neuralese steps + 2 answer tokens
            t0 = time.perf_counter()
            for _ in range(20):
                ti, pr, _, _, _ = _fused_topk8_200k(model.logits_from_hidden(h), inv_t, END_MSG_ID)
                em = embed_omlx(model, ti.reshape(B, 8)).reshape(B, 1, 8, -1).astype(mx.float32)
                z = mx.sum(pr[..., None] * em, axis=-2).astype(h.dtype)
                h = model.model(None, cache=c, input_embeddings=z, capture={})
                mx.eval(h)
            for _ in range(2):
                tk = mx.argmax(model.logits_from_hidden(h)[:, -1, :], axis=-1, keepdims=True)
                h = model.model(None, cache=c, input_embeddings=embed_omlx(model, tk), capture={})
                mx.eval(h)
            dt = time.perf_counter() - t0
            steps_s = (B * 22) / dt
            prob_s = B / dt
            key = f"L{L}_B{B}"
            res[key] = {
                "sec": round(dt, 3),
                "steps_per_sec": round(steps_s, 1),
                "problems_per_sec": round(prob_s, 2),
                "speedup_vs_oq4e_full_cot": round(prob_s / fc_prob_s, 1),
                "speedup_vs_bf16_full_cot": round(prob_s / bf16_prob_s, 1),
            }
            print(
                f"  {key:7s}: {steps_s:6.1f} steps/s | {prob_s:6.2f} prob/s | "
                f"{prob_s/fc_prob_s:6.1f}x oQ4e Full CoT | {prob_s/bf16_prob_s:6.1f}x BF16 Full CoT",
                flush=True,
            )
            del c
            mx.clear_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--out", default=str(OUT_PATH))
    cli = ap.parse_args()
    model_path = cli.model
    out_path = Path(cli.out)

    v8_data = json.loads(V8_DATA_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    full_cot_ref = json.loads(FULL_COT_PATH.read_text())
    test_dict = v8_data["test"]
    domain_order = list(test_dict.keys())
    all_items = [dict(it, _suite=d) for d in domain_order for it in test_dict[d]]

    # 1. Standard-CoT Zero-Regression Check (35 stratified items via BatchedEngine!)
    print("=== 1. Standard-CoT Zero-Regression Check (35 stratified items, reasoning_effort='low') ===", flush=True)
    std_cot = asyncio.run(check_standard_cot_batched(model_path, test_dict, n_per=5))
    print(f"  Standard CoT Preservation: {std_cot}", flush=True)
    mx.clear_cache()

    # 2. Load oQ4e NAX + PrefixCacheManager
    t0 = time.perf_counter()
    model, tok = load_text_model(model_path)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    prefix_mgr = PrefixCacheManager(model, tok)
    print(f"Loaded {model_path} in {load_sec:.2f}s | active={active_gb:.2f} GB | shared_prefix={len(prefix_mgr.prefix_ids)} tok", flush=True)

    # 3. Full 48-Passage NLL & Direct 90-Q MCQ VarLoop Zero-Regression Checks
    nll_l3 = eval_full_nll(model, tok, eval_suite, depth=3)
    nll_l2 = eval_full_nll(model, tok, eval_suite, depth=2)
    print(f"\n[Zero-Regression NLL L=3] {nll_l3} (base oQ4e: {full_cot_ref['base_nll_L3']})", flush=True)
    print(f"[Zero-Regression NLL L=2] {nll_l2}", flush=True)

    direct_mcq = eval_direct_mcq_varloop(model, tok, eval_suite)
    print(f"[Zero-Regression Direct 90-Q MCQ VarLoop] {direct_mcq}", flush=True)

    # Warmup
    _ = solve_continuous_queue_200k(model, tok, ["What is 2+2?", "What is 3*3?"], depth=2, pool_size=2, max_thought_steps=8)
    _ = solve_single_champion(model, tok, prefix_mgr, "What is 2+2?", depth=2, max_thought_steps=8)

    fc_overall = full_cot_ref["full_cot_490"]["_overall"]
    fc_b1_ms = float(fc_overall["b1_est_avg_ms"])
    fc_prob_s = 1000.0 / fc_b1_ms
    fc_ok_s = float(fc_overall["b1_est_ok_s"])
    bf16_b1_ms = (float(fc_overall["avg_tokens"]) / 16.85) * 1000.0
    bf16_prob_s = 1000.0 / bf16_b1_ms

    # 4. End-to-End 490-Problem Continuous-Slot-Refill Champion Neuralese!
    print("\n=== 2. END-TO-END 490-PROBLEM CONTINUOUS-SLOT-REFILL CHAMPION NEURALESE (FULL 200k METAL TOP-8) ===", flush=True)
    batched_modes = {}
    configs = [
        ("L1_SinglePass", dict(depth=1, pool_size=256, refill_min=64, max_thought_steps=80, escalate_depths=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("L2_SinglePass", dict(depth=2, pool_size=192, refill_min=64, max_thought_steps=80, escalate_depths=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("L3_SinglePass", dict(depth=3, pool_size=192, refill_min=64, max_thought_steps=80, escalate_depths=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("Adaptive_L2_to_L3x3", dict(depth=2, pool_size=192, refill_min=64, max_thought_steps=80, escalate_depths=[(3, 0.20), (3, 0.35), (3, 0.55)], ans_conf_thresh=0.95, mean_step_thresh=0.88)),
        ("Adaptive_L2_to_L3L4x5", dict(depth=2, pool_size=192, refill_min=64, max_thought_steps=80, escalate_depths=[(3, 0.20), (3, 0.35), (3, 0.55), (4, 0.25), (4, 0.45)], ans_conf_thresh=0.97, mean_step_thresh=0.91)),
        ("Adaptive_L3_to_L3L4x5", dict(depth=3, pool_size=192, refill_min=64, max_thought_steps=80, escalate_depths=[(3, 0.18), (3, 0.35), (3, 0.55), (4, 0.22), (4, 0.45)], ans_conf_thresh=0.98, mean_step_thresh=0.92)),
        ("Adaptive_L1_to_L3L4x5", dict(depth=1, pool_size=256, refill_min=64, max_thought_steps=80, escalate_depths=[(3, 0.20), (3, 0.35), (3, 0.55), (4, 0.25), (4, 0.45)], ans_conf_thresh=0.97, mean_step_thresh=0.91)),
    ]
    for name, cfg in configs:
        preds, st = solve_dataset_champion(model, tok, all_items, temp=0.35, **cfg)
        sc = score_predictions(all_items, preds, domain_order)
        ok_s = sc["_overall"]["correct"] / max(st["total_sec"], 1e-6)
        st["correct_per_sec"] = round(ok_s, 2)
        st["speedup_prob_s_vs_full_cot_oq4e"] = round(st["problems_per_sec"] / fc_prob_s, 1)
        st["speedup_ok_s_vs_full_cot_oq4e"] = round(ok_s / fc_ok_s, 1)
        st["speedup_vs_bf16_full_cot"] = round(st["problems_per_sec"] / bf16_prob_s, 1)
        batched_modes[name] = {"stats": st, "scores": sc}
        print(
            f"  [{name:22s}] micro={sc['_overall']['accuracy']*100:5.2f}% ({sc['_overall']['correct']}/490) "
            f"macro={sc['_overall']['macro_accuracy']*100:5.2f}% | "
            f"{st['total_sec']:5.2f}s (p1={st['pass1_sec']:.1f}s p2={st['pass2_sec']:.1f}s | "
            f"{st['problems_per_sec']:5.1f} prob/s = {st['speedup_prob_s_vs_full_cot_oq4e']:5.1f}x oQ4e CoT, "
            f"{st['speedup_vs_bf16_full_cot']:5.1f}x BF16 CoT) | esc={st['pct_escalated']}%",
            flush=True,
        )
        print("     per-domain:", {d: f"{sc[d]['accuracy']*100:.1f}%({sc[d]['avg_lat']})" for d in domain_order}, flush=True)
        if "by_source" in sc["stem_mcq"]:
            print("     stem_mcq  :", sc["stem_mcq"]["by_source"], flush=True)

    # 5. Single-Stream B=1 Prefix-Cached Champion Benchmark (140 stratified = 20/domain)
    strat_140 = [dict(it, _suite=d) for d in domain_order for it in test_dict[d][:20]]
    b1_modes = {}
    print("\n=== 3. SINGLE-STREAM B=1 PREFIX-CACHED CHAMPION NEURALESE (140 stratified) ===", flush=True)
    for name, cfg in [
        ("B1_L1_Prefix", dict(depth=1, escalate_depths=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("B1_L2_Prefix", dict(depth=2, escalate_depths=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("B1_L3_Prefix", dict(depth=3, escalate_depths=None, ans_conf_thresh=0.0, mean_step_thresh=0.0)),
        ("B1_Adaptive_L2_to_L3x3", dict(depth=2, escalate_depths=[(3, 0.20), (3, 0.35), (3, 0.55)], ans_conf_thresh=0.95, mean_step_thresh=0.88)),
    ]:
        t_b0 = time.perf_counter()
        outs = [solve_single_champion(model, tok, prefix_mgr, it["question"], it["answer_type"], **cfg) for it in strat_140]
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

    # 6. Steady-State Diverse-Prompt Batched Throughput Scaling (B=64, 128, 256 at L=1, 2, 3)
    steady = bench_steady_state_throughput(model, tok, all_items, fc_prob_s, bf16_prob_s)

    payload = {
        "model_path": model_path,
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
        "steady_state_throughput": steady,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete Champion audit to {out_path}", flush=True)


if __name__ == "__main__":
    main()
