"""Complete End-to-End 490-Problem Accuracy, >100x Speed, Parity, and Zero-Regression Audit for v6 Super-CoT Neuralese oQ4e NAX."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from omlx.utils.model_loading import load_text_model

from neuralese_fused_engine import (
    embed_omlx,
    set_loop_passes_omlx,
    solve_batch_fused,
    solve_dataset_fused,
)
from neuralese_v5_engine import solve_single_adaptive
from train_neuralese_v2 import answers_match, extract_answer

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-v6-oQ4e"
SUITE_PATH = Path("data/general_neuralese_suite.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
FULL_COT_PATH = Path("results/full_cot_490_unhandicapped.json")
OUT_PATH = Path("results/eval_v6_neuralese_oq4e_final.json")


def score_predictions(items: list[dict], preds: list[dict], domain_order: list[str]) -> dict:
    by_dom: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for it, pr in zip(items, preds):
        by_dom[it["_suite"]].append((it, pr))
    res = {}
    tot_ok, tot_n, tot_lat, tot_ans = 0, 0, 0, 0
    for d in domain_order:
        pairs = by_dom[d]
        ok, dlat, dans = 0, 0, 0
        sub_acc = defaultdict(lambda: [0, 0])
        for it, pr in pairs:
            parsed = extract_answer("Answer: " + pr["text"], it["answer_type"])
            hit = int(answers_match(parsed, it["gold"], it["answer_type"]))
            ok += hit
            dlat += pr["n_lat"]
            dans += pr["n_ans"]
            if d == "stem_mcq" and "source" in it:
                sub_acc[it["source"]][0] += hit
                sub_acc[it["source"]][1] += 1
        n = len(pairs)
        tot_ok += ok; tot_n += n; tot_lat += dlat; tot_ans += dans
        entry = {
            "n": n, "correct": ok, "accuracy": round(ok / n, 4),
            "avg_lat": round(dlat / n, 1), "avg_ans": round(dans / n, 2),
        }
        if sub_acc:
            entry["by_source"] = {k: round(v[0] / v[1], 4) for k, v in sorted(sub_acc.items())}
        res[d] = entry
    res["_overall"] = {
        "n": tot_n, "correct": tot_ok,
        "accuracy": round(tot_ok / tot_n, 4),
        "macro_accuracy": round(sum(res[d]["accuracy"] for d in domain_order) / len(domain_order), 4),
        "avg_lat": round(tot_lat / tot_n, 1),
        "avg_ans": round(tot_ans / tot_n, 2),
    }
    return res


def eval_full_nll(model, tok, eval_suite: dict, depth: int = 3) -> dict:
    set_loop_passes_omlx(model, depth)
    dom_nll = {"wiki": 0.0, "math": 0.0, "code": 0.0}
    dom_cnt = {"wiki": 0, "math": 0, "code": 0}
    for p in eval_suite["ppl_passages"]:
        ids = tok.encode(p["text"], add_special_tokens=False)[:384]
        logits = model(mx.array([ids], dtype=mx.int32))[0, :-1, :].astype(mx.float32)
        labels = mx.array(ids[1:], dtype=mx.int32)
        dom_nll[p["domain"]] += float(mx.sum(nn.losses.cross_entropy(logits, labels)).item())
        dom_cnt[p["domain"]] += len(ids) - 1
    return {
        "overall": round(sum(dom_nll.values()) / sum(dom_cnt.values()), 4),
        "by_domain": {d: round(dom_nll[d] / dom_cnt[d], 4) for d in dom_nll},
    }


def eval_direct_mcq_varloop(model, tok, eval_suite: dict) -> dict:
    """Zero-regression check on VarLoop depth scaling (L=2, 3, 4) for direct 90-Q MCQ."""
    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    letter_mx = mx.array(letter_ids, dtype=mx.int32)
    mcq_inputs = []
    for q in eval_suite["mcqs"]:
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(q["choices"]))
        p = tok.apply_chat_template(
            [{"role": "user", "content": f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n{q['question']}\n\n{opts}"}],
            tokenize=False, add_generation_prompt=True,
        ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>The correct answer is "
        mcq_inputs.append((tok.encode(p, add_special_tokens=False), q["answer_idx"]))
    out = {}
    for L in [2, 3, 4]:
        set_loop_passes_omlx(model, L)
        ok = 0
        for ids, gold in mcq_inputs:
            logits = model(mx.array([ids], dtype=mx.int32))
            ok += int(int(mx.argmax(logits[0, -1, letter_mx]).item()) == gold)
        out[f"L{L}"] = {"correct": ok, "accuracy": round(ok / 90.0, 4)}
    return out


def eval_standard_cot_preservation(model, tok, test_dict: dict, n_per: int = 5) -> dict:
    """Zero-regression check: normal Full CoT prompt (`Solve step by step...`) still works cleanly!"""
    set_loop_passes_omlx(model, 3)
    eos_id = int(getattr(model.args, "eos_token_id", 200006))
    eos_set = {eos_id, 200006, 200007}
    tot_ok, tot_n = 0, 0
    by_dom = {}
    for d, items in test_dict.items():
        ok = 0
        for it in items[:n_per]:
            p = tok.apply_chat_template(
                [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            ids = tok.encode(p, add_special_tokens=False)
            c = model.make_cache()
            logits = model(mx.array([ids], dtype=mx.int32), cache=c)
            tk = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tk)
            gen = [int(tk[0, 0].item())]
            if gen[-1] not in eos_set:
                for _ in range(383):
                    logits = model(tk, cache=c)
                    tk = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tk)
                    v = int(tk[0, 0].item())
                    gen.append(v)
                    if v in eos_set:
                        break
            txt = tok.decode(gen, skip_special_tokens=False)
            ok += int(answers_match(extract_answer(txt, it["answer_type"]), it["gold"], it["answer_type"]))
        by_dom[d] = round(ok / n_per, 3)
        tot_ok += ok; tot_n += n_per
    return {"accuracy": round(tot_ok / tot_n, 4), "correct": tot_ok, "n": tot_n, "by_domain": by_dom}


def main():
    suite = json.loads(SUITE_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    full_cot_ref = json.loads(FULL_COT_PATH.read_text()) if FULL_COT_PATH.exists() else {}
    test_dict = suite["test"]
    domain_order = list(test_dict.keys())
    all_items = [dict(it, _suite=d) for d in domain_order for it in test_dict[d]]

    t0 = time.perf_counter()
    model, tok = load_text_model(MODEL_PATH)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded {MODEL_PATH} in {load_sec:.2f}s | active={active_gb:.2f} GB", flush=True)

    # Warmup
    _ = solve_batch_fused(model, tok, ["What is 2+2?", "What is 3*3?"], depth=2, max_thought_steps=8)
    _ = solve_batch_fused(model, tok, ["What is 2+2?", "What is 3*3?"], depth=2, max_thought_steps=8, align_no_left_pad=True)

    # 1. Zero-Regression Audit: Full 48-passage NLL + Direct MCQ VarLoop + Standard CoT Preservation!
    nll_l3 = eval_full_nll(model, tok, eval_suite, depth=3)
    nll_l2 = eval_full_nll(model, tok, eval_suite, depth=2)
    print(f"\n[Zero-Regression NLL L=3] {nll_l3} (base oQ4e: {full_cot_ref.get('base_nll_L3')})", flush=True)
    print(f"[Zero-Regression NLL L=2] {nll_l2}", flush=True)

    direct_mcq = eval_direct_mcq_varloop(model, tok, eval_suite)
    print(f"[Zero-Regression Direct 90-Q MCQ VarLoop] {direct_mcq}", flush=True)

    std_cot = eval_standard_cot_preservation(model, tok, test_dict, n_per=5)
    print(f"[Zero-Regression Standard CoT (35 items)] {std_cot}", flush=True)

    fc_overall = full_cot_ref.get("full_cot_490", {}).get("_overall", {})
    fc_b1_ms = float(fc_overall.get("b1_est_avg_ms", 2953.7))
    fc_prob_s = 1000.0 / fc_b1_ms
    fc_ok_s = float(fc_overall.get("b1_est_ok_s", 0.319))
    bf16_b1_ms = (float(fc_overall.get("avg_tokens", 229.7)) / 16.85) * 1000.0

    # 2. End-to-End 490-Problem Continuous-Batching Neuralese (Metal Top-8 + NAX B>=64 Lock!)
    batched_modes = {}
    configs = [
        ("L1_B256_aligned", dict(batch_size=256, depth=1, max_thought_steps=84, escalate_depth=None, conf_thresh=0.0, align_no_left_pad=True)),
        ("L2_B128_exact", dict(batch_size=128, depth=2, max_thought_steps=84, escalate_depth=None, conf_thresh=0.0, align_no_left_pad=False)),
        ("L2_B128_aligned", dict(batch_size=128, depth=2, max_thought_steps=84, escalate_depth=None, conf_thresh=0.0, align_no_left_pad=True)),
        ("L3_B128_aligned", dict(batch_size=128, depth=3, max_thought_steps=84, escalate_depth=None, conf_thresh=0.0, align_no_left_pad=True)),
        ("Adaptive_L2_to_L3x3_B128_aligned", dict(batch_size=128, depth=2, max_thought_steps=84, escalate_depth=3, conf_thresh=0.92, parallel_branches=3, align_no_left_pad=True)),
        ("Adaptive_L2_to_L3x5_B128_aligned", dict(batch_size=128, depth=2, max_thought_steps=84, escalate_depth=3, conf_thresh=0.96, parallel_branches=5, align_no_left_pad=True)),
        ("Adaptive_L3_to_L3x5_B128_aligned", dict(batch_size=128, depth=3, max_thought_steps=84, escalate_depth=3, conf_thresh=0.96, parallel_branches=5, align_no_left_pad=True)),
        ("Adaptive_L1_to_L3x5_B256_aligned", dict(batch_size=256, depth=1, max_thought_steps=84, escalate_depth=3, conf_thresh=0.97, parallel_branches=5, align_no_left_pad=True)),
    ]
    print("\n=== END-TO-END 490-PROBLEM FUSED CONTINUOUS-BATCHING NEURALESE ===", flush=True)
    for name, cfg in configs:
        preds, st = solve_dataset_fused(model, tok, all_items, top_m=8, temp=0.35, **cfg)
        sc = score_predictions(all_items, preds, domain_order)
        ok_s = sc["_overall"]["correct"] / max(st["total_sec"], 1e-6)
        st["correct_per_sec"] = round(ok_s, 2)
        st["speedup_prob_s_vs_full_cot_oq4e"] = round(st["problems_per_sec"] / fc_prob_s, 1)
        st["speedup_ok_s_vs_full_cot_oq4e"] = round(ok_s / fc_ok_s, 1)
        st["speedup_vs_bf16_full_cot"] = round(st["problems_per_sec"] / (1000.0 / bf16_b1_ms), 1)
        batched_modes[name] = {"stats": st, "scores": sc}
        print(
            f"  [{name:32s}] micro={sc['_overall']['accuracy']*100:5.2f}% ({sc['_overall']['correct']}/490) "
            f"macro={sc['_overall']['macro_accuracy']*100:5.2f}% | "
            f"{st['total_sec']:5.2f}s ({st['problems_per_sec']:5.1f} prob/s = {st['speedup_prob_s_vs_full_cot_oq4e']:5.1f}x oQ4e CoT, "
            f"{st['speedup_vs_bf16_full_cot']:6.1f}x BF16 CoT) | esc={st['pct_escalated']}%",
            flush=True,
        )
        print("     per-domain:", {d: f"{sc[d]['accuracy']*100:.1f}%({sc[d]['avg_lat']})" for d in domain_order}, flush=True)
        if "by_source" in sc["stem_mcq"]:
            print("     stem_mcq  :", sc["stem_mcq"]["by_source"], flush=True)

    # 3. Single-Stream B=1 Adaptive Multi-Depth Benchmark (140 stratified = 20/domain)
    strat_140 = [dict(it, _suite=d) for d in domain_order for it in test_dict[d][:20]]
    b1_modes = {}
    print("\n=== SINGLE-STREAM B=1 ADAPTIVE NEURALESE (140 stratified) ===", flush=True)
    for name, cfg in [
        ("B1_L1", dict(depth=1, escalate_depth=None, conf_thresh=0.0, top_m=8, temp=0.35, max_thought_steps=84)),
        ("B1_L2", dict(depth=2, escalate_depth=None, conf_thresh=0.0, top_m=8, temp=0.35, max_thought_steps=84)),
        ("B1_L3", dict(depth=3, escalate_depth=None, conf_thresh=0.0, top_m=8, temp=0.35, max_thought_steps=84)),
        ("B1_Adaptive_L2_to_L3x3", dict(depth=2, escalate_depth=3, conf_thresh=0.92, parallel_branches=3, top_m=8, temp=0.35, max_thought_steps=84)),
    ]:
        t_b0 = time.perf_counter()
        outs = [solve_single_adaptive(model, tok, it["question"], it["answer_type"], **cfg) for it in strat_140]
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
            f"{b1_modes[name]['speedup_vs_full_cot_bf16']:5.1f}x BF16 CoT)",
            flush=True,
        )

    payload = {
        "model_path": MODEL_PATH,
        "load_sec": round(load_sec, 3),
        "active_mem_gb": round(active_gb, 3),
        "zero_regression": {
            "nll_L3": nll_l3,
            "nll_L2": nll_l2,
            "base_nll_L3_ref": full_cot_ref.get("base_nll_L3"),
            "direct_mcq_90": direct_mcq,
            "standard_cot_35": std_cot,
        },
        "full_cot_ref_overall": fc_overall,
        "batched_490": batched_modes,
        "single_stream_140": b1_modes,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete v6 final audit to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
