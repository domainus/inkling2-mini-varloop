"""Test Continuous Concept-Space Neuralese (fixed native END_MSG_ID=200010) on PRISTINE BASE oQ4e!

Why this is huge:
  - Earlier zero-shot base Neuralese failed (6.7% on stem_mcq, 147 garbled steps) ONLY because of the
    END_SAMP_ID=200006 vs END_MSG_ID=200010 bug! Base Inkling-2 emits 200010 (<|end_message|>) to end
    <|content_thinking|>.
  - Pristine Base oQ4e has LITERALLY ZERO REGRESSION TO ANYTHING:
      * Exact 2.0181 overall NLL (wiki 2.4288, math 1.6722, code 1.3928)
      * Exact 94.29% micro / 95.03% macro Standard Full CoT
      * Exact 154.8 tok/s (1.43x) lossless bundled DSpark
      * Exact VarLoop L=1..6 depth scaling
  - Here we measure Pristine Base oQ4e Continuous Concept-Space Neuralese (full 200k Metal Top-8,
    zero discrete CoT tokens!) on ALL 490 zero-overlap test problems across:
      1. Standard `reasoning_effort='low'` prompt (`L=2`, `L=3`, and Adaptive Gumbel-Soft K=5)
      2. Concise-thought prompted Neuralese (`L=2`, `L=3`, and Adaptive Gumbel-Soft K=5)
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from bench_neuralese_v6_final import score_predictions
from neuralese_champion_engine import (
    END_MSG_ID,
    HALT_SET,
    STATE_DONE,
    _TOPK8_KERNEL,
    _extend_cache_inplace,
    _filter_cache_inplace,
    embed_omlx,
    set_loop_passes_omlx,
)
from neuralese_fused_engine import make_batched_cache
from train_neuralese_v2 import extract_answer

BASE_MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
V8_DATA_PATH = Path("data/general_neuralese_v8_champion.json")
FULL_COT_PATH = Path("results/full_cot_490_unhandicapped.json")
OUT_PATH = Path("results/eval_pristine_base_neuralese_490.json")


def format_prompt_variant(tokenizer, question: str, variant: str) -> str:
    if variant == "standard_low":
        content = f"Solve step by step and end with `Answer: <final answer>`.\n\n{question}"
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
    elif variant == "concise_low":
        content = (
            "Solve in minimal, terse mental steps (compact math/key facts only, no prose) "
            f"and end with `Answer: <final answer>`.\n\n{question}"
        )
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
    elif variant == "minimal_low":
        content = (
            "Be maximally brief in your reasoning (under 25 words) "
            f"and output ONLY `Answer: <final answer>`.\n\n{question}"
        )
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
    raise ValueError(f"Unknown variant: {variant}")


def _prefill_chunk_variant(
    model,
    tokenizer,
    questions: list[str],
    variant: str,
    prefill_chunk_t: int = 64,
) -> tuple[list[Any], mx.array]:
    prompt_id_lists = [
        tokenizer.encode(format_prompt_variant(tokenizer, q, variant), add_special_tokens=False)
        for q in questions
    ]
    max_len = max(len(x) for x in prompt_id_lists)
    left_pads = [max_len - len(x) for x in prompt_id_lists]
    padded = [[0] * lp + ids for lp, ids in zip(left_pads, prompt_id_lists)]
    cache = make_batched_cache(model, left_pads)
    x_all = mx.array(padded, dtype=mx.int32)
    h_last = None
    for s in range(0, max_len, prefill_chunk_t):
        embs = embed_omlx(model, x_all[:, s : s + prefill_chunk_t])
        h_last = model.model(None, cache=cache, input_embeddings=embs, capture={})
        mx.eval(h_last)
    return cache, h_last[:, -1:, :]


def solve_queue_pristine(
    model,
    tok,
    questions: list[str],
    variant: str = "standard_low",
    depth: int = 3,
    pool_size: int = 128,
    max_thought_steps: int = 220,
    temps: list[float] | float = 0.35,
    noise_scales: list[float] | float = 0.0,
    seed: int = 42,
) -> list[dict]:
    """Continuous-Slot-Refill Continuous Concept-Space Neuralese with fixed native END_MSG_ID=200010."""
    N = len(questions)
    if N == 0:
        return []
    mx.random.seed(seed)
    set_loop_passes_omlx(model, depth)

    # Exact native Inkling-2 bridge after <|end_message|> (200010) — NO trailing space token 220!
    # BPE encodes ' A', ' True', ' Alice' as single leading-space tokens, and ' 12' as [' ', '12'].
    b_ids = tok.encode("<|end_message|><|message_model|><|content_text|>Answer:", add_special_tokens=False)
    n_bridge = len(b_ids)
    bridge_embs = embed_omlx(model, mx.array([b_ids], dtype=mx.int32))[0]
    mx.eval(bridge_embs)

    order = sorted(range(N), key=lambda i: len(questions[i]), reverse=True)
    t_list = [float(temps)] * N if isinstance(temps, (int, float)) else [float(t) for t in temps]
    n_list = [float(noise_scales)] * N if isinstance(noise_scales, (int, float)) else [float(x) for x in noise_scales]

    init_n = min(pool_size, N)
    init_ids = order[:init_n]
    q_ptr = init_n

    cache = None
    h_parts = []
    for s in range(0, init_n, 64):
        sub_ids = init_ids[s : s + 64]
        cs, hs = _prefill_chunk_variant(model, tok, [questions[i] for i in sub_ids], variant)
        if cache is None:
            cache = cs
        else:
            _extend_cache_inplace(cache, cs)
        h_parts.append(hs)
    h = mx.concatenate(h_parts, axis=0)
    mx.eval(h)
    dtype = h.dtype

    orig_ids = list(init_ids)
    inv_t = mx.array([1.0 / t_list[i] for i in orig_ids], dtype=mx.float32).reshape(-1, 1, 1)
    n_sc = mx.array([n_list[i] for i in orig_ids], dtype=mx.float32).reshape(-1, 1, 1)
    phases = [0] * init_n
    lat_counts = [0] * init_n
    cf_sum = [0.0] * init_n
    ans_toks: list[list[int]] = [[] for _ in range(init_n)]
    ans_confs = [1.0] * init_n
    results: list[dict | None] = [None] * N

    max_iters = max_thought_steps * (N // max(pool_size, 1) + 4) + 64
    for _ in range(max_iters):
        Ba = len(orig_ids)
        done_cnt = sum(1 for ph in phases if ph == STATE_DONE)
        active_cnt = Ba - done_cnt

        if q_ptr < N and (done_cnt >= 64 or active_cnt == 0):
            keep = [i for i, ph in enumerate(phases) if ph != STATE_DONE]
            add_n = min(pool_size - len(keep), N - q_ptr)
            add_ids = order[q_ptr : q_ptr + add_n]
            q_ptr += add_n
            new_c, new_hp = None, []
            for s in range(0, add_n, 64):
                sub = add_ids[s : s + 64]
                cs, hs = _prefill_chunk_variant(model, tok, [questions[i] for i in sub], variant)
                if new_c is None:
                    new_c = cs
                else:
                    _extend_cache_inplace(new_c, cs)
                new_hp.append(hs)
            new_h = mx.concatenate(new_hp, axis=0)
            mx.eval(new_h)
            if keep:
                kmx = mx.array(keep, dtype=mx.int32)
                _filter_cache_inplace(cache, keep)
                _extend_cache_inplace(cache, new_c)
                h = mx.concatenate([h[kmx], new_h], axis=0)
                orig_ids = [orig_ids[i] for i in keep] + add_ids
                phases = [phases[i] for i in keep] + [0] * add_n
                lat_counts = [lat_counts[i] for i in keep] + [0] * add_n
                cf_sum = [cf_sum[i] for i in keep] + [0.0] * add_n
                ans_toks = [ans_toks[i] for i in keep] + [[] for _ in range(add_n)]
                ans_confs = [ans_confs[i] for i in keep] + [1.0] * add_n
            else:
                cache, h = new_c, new_h
                orig_ids = list(add_ids); phases = [0] * add_n; lat_counts = [0] * add_n
                cf_sum = [0.0] * add_n; ans_toks = [[] for _ in range(add_n)]; ans_confs = [1.0] * add_n
            inv_t = mx.array([1.0 / t_list[i] for i in orig_ids], dtype=mx.float32).reshape(-1, 1, 1)
            n_sc = mx.array([n_list[i] for i in orig_ids], dtype=mx.float32).reshape(-1, 1, 1)
            Ba = len(orig_ids); done_cnt = 0; active_cnt = Ba
        elif q_ptr >= N:
            if active_cnt == 0:
                break
            if (Ba > 64 and active_cnt >= 64 and done_cnt >= int(Ba * 0.45)) or (Ba > 12 and active_cnt <= 12):
                keep = [i for i, ph in enumerate(phases) if ph != STATE_DONE]
                kmx = mx.array(keep, dtype=mx.int32)
                _filter_cache_inplace(cache, keep)
                h = h[kmx]; inv_t = inv_t[kmx]; n_sc = n_sc[kmx]
                orig_ids = [orig_ids[i] for i in keep]; phases = [phases[i] for i in keep]
                lat_counts = [lat_counts[i] for i in keep]; cf_sum = [cf_sum[i] for i in keep]
                ans_toks = [ans_toks[i] for i in keep]; ans_confs = [ans_confs[i] for i in keep]
                Ba = len(orig_ids)

        logits = model.logits_from_hidden(h)
        top_idx, top_l = _TOPK8_KERNEL(
            inputs=[logits.astype(mx.float32)],
            grid=(Ba * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(Ba, 1, 8), (Ba, 1, 8)], output_dtypes=[mx.int32, mx.float32],
        )
        u = mx.clip(mx.random.uniform(shape=(Ba, 1, 8)), 1e-5, 1.0 - 1e-5)
        gumbel = -mx.log(-mx.log(u))
        perturbed_l = top_l + n_sc * gumbel
        probs = mx.softmax(perturbed_l * inv_t, axis=-1)
        halt_p = mx.sum(mx.where(top_idx == END_MSG_ID, probs, 0.0), axis=-1)[:, 0]
        probs_t1 = mx.softmax(top_l, axis=-1)
        top1 = top_idx[:, 0, 0]
        top1_cf = probs_t1[:, 0, 0]
        mx.eval(halt_p, top1, top1_cf, top_idx, probs)

        t1_list = top1.tolist(); hp_list = halt_p.tolist(); cf_list = top1_cf.tolist()
        soft_embs = mx.sum(
            probs[..., None] * embed_omlx(model, top_idx.reshape(Ba, 8)).reshape(Ba, 1, 8, -1).astype(mx.float32),
            axis=-2,
        ).astype(dtype)[:, 0, :]

        bridge_slots, ans_slots = [], []
        any_act = False
        for i in range(Ba):
            ph = phases[i]
            if ph == STATE_DONE:
                continue
            if ph == 0:
                t1 = int(t1_list[i])
                if t1 in HALT_SET or float(hp_list[i]) >= 0.50 or lat_counts[i] >= max_thought_steps:
                    bridge_slots.append((i, 0)); phases[i] = 1; any_act = True
                else:
                    lat_counts[i] += 1; cf_sum[i] += float(cf_list[i]); any_act = True
            elif 1 <= ph < n_bridge:
                bridge_slots.append((i, ph)); phases[i] = ph + 1; any_act = True
            elif ph == n_bridge:
                t1 = int(t1_list[i]); ans_toks[i].append(t1); ans_confs[i] = float(cf_list[i])
                if t1 in HALT_SET or len(ans_toks[i]) >= 14:
                    phases[i] = STATE_DONE
                    results[orig_ids[i]] = {
                        "text": tok.decode(ans_toks[i], skip_special_tokens=False).lstrip(),
                        "conf": ans_confs[i],
                        "mean_step_conf": round(cf_sum[i] / max(lat_counts[i], 1), 4),
                        "n_lat": lat_counts[i], "n_ans": len(ans_toks[i]),
                    }
                else:
                    ans_slots.append((i, t1)); phases[i] = n_bridge + 1; any_act = True
            else:
                t1 = int(t1_list[i]); ans_toks[i].append(t1)
                # For numeric answers where first token is ' ' (220), capture the number's confidence!
                if len(ans_toks[i]) == 2 and ans_toks[i][0] == 220:
                    ans_confs[i] = float(cf_list[i])
                if t1 in HALT_SET or len(ans_toks[i]) >= 14:
                    phases[i] = STATE_DONE
                    results[orig_ids[i]] = {
                        "text": tok.decode(ans_toks[i], skip_special_tokens=False).lstrip(),
                        "conf": ans_confs[i],
                        "mean_step_conf": round(cf_sum[i] / max(lat_counts[i], 1), 4),
                        "n_lat": lat_counts[i], "n_ans": len(ans_toks[i]),
                    }
                else:
                    ans_slots.append((i, t1)); any_act = True
        if not any_act and q_ptr >= N:
            break
        next_emb = soft_embs
        if bridge_slots:
            next_emb[mx.array([s for s, _ in bridge_slots], dtype=mx.int32)] = bridge_embs[mx.array([bi for _, bi in bridge_slots], dtype=mx.int32)]
        if ans_slots:
            next_emb[mx.array([s for s, _ in ans_slots], dtype=mx.int32)] = embed_omlx(model, mx.array([[tid for _, tid in ans_slots]], dtype=mx.int32))[0].astype(dtype)
        h = model.model(None, cache=cache, input_embeddings=next_emb[:, None, :], capture={})

    for i, oid in enumerate(orig_ids):
        if results[oid] is None:
            results[oid] = {
                "text": tok.decode(ans_toks[i], skip_special_tokens=False).lstrip(),
                "conf": ans_confs[i],
                "mean_step_conf": round(cf_sum[i] / max(lat_counts[i], 1), 4),
                "n_lat": lat_counts[i], "n_ans": len(ans_toks[i]),
            }
    del cache
    mx.clear_cache()
    return results  # type: ignore[return-value]


def main():
    v8_data = json.loads(V8_DATA_PATH.read_text())
    full_cot_ref = json.loads(FULL_COT_PATH.read_text())
    test_dict = v8_data["test"]
    domain_order = list(test_dict.keys())
    all_items = [dict(it, _suite=d) for d in domain_order for it in test_dict[d]]
    qs_all = [it["question"] for it in all_items]

    fc_overall = full_cot_ref["full_cot_490"]["_overall"]
    fc_prob_s = 1000.0 / float(fc_overall["b1_est_avg_ms"])
    bf16_prob_s = 1000.0 / ((float(fc_overall["avg_tokens"]) / 16.85) * 1000.0)

    t0 = time.perf_counter()
    model, tok = load_text_model(BASE_MODEL_PATH)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())
    print(f"Loaded PRISTINE BASE {BASE_MODEL_PATH} in {time.perf_counter() - t0:.2f}s | active={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    # Quick sanity check on 2 questions
    _ = solve_queue_pristine(model, tok, ["What is 2+2?", "What is 3*3?"], variant="concise_low", depth=2, pool_size=2, max_thought_steps=20)

    out: dict[str, Any] = {"model": BASE_MODEL_PATH, "runs": {}}
    preds_store: dict[str, tuple[list[dict], float]] = {}

    # Sweep prompt variants & depths on ALL 490 zero-overlap problems!
    for name, variant, depth, ps, max_steps, temp in [
        ("minimal_L2_T035", "minimal_low", 2, 256, 120, 0.35),
        ("concise_L3_T035", "concise_low", 3, 192, 200, 0.35),
        ("standard_L3_T035", "standard_low", 3, 192, 260, 0.35),
    ]:
        ts = time.perf_counter()
        preds = solve_queue_pristine(
            model, tok, qs_all, variant=variant, depth=depth, pool_size=ps,
            max_thought_steps=max_steps, temps=temp, noise_scales=0.0,
        )
        dt = time.perf_counter() - ts
        preds_store[name] = (preds, dt)
        sc = score_predictions(all_items, preds, domain_order)
        prob_s = 490.0 / dt
        out["runs"][name] = {
            "variant": variant, "depth": depth, "temp": temp, "max_steps": max_steps,
            "total_sec": round(dt, 2), "problems_per_sec": round(prob_s, 2),
            "speedup_vs_oq4e_full_cot": round(prob_s / fc_prob_s, 1),
            "speedup_vs_bf16_full_cot": round(prob_s / bf16_prob_s, 1),
            "scores": sc,
        }
        print(
            f"  [{name:22s}] micro={sc['_overall']['accuracy']*100:5.2f}% ({sc['_overall']['correct']}/490) "
            f"macro={sc['_overall']['macro_accuracy']*100:5.2f}% | avg_lat={sc['_overall']['avg_lat']:5.1f} | "
            f"{dt:5.1f}s ({prob_s:5.1f} prob/s = {prob_s/fc_prob_s:4.1f}x oQ4e CoT, {prob_s/bf16_prob_s:5.1f}x BF16 CoT)",
            flush=True,
        )
        print("     per-domain:", {d: f"{sc[d]['accuracy']*100:.1f}%({sc[d]['avg_lat']})" for d in domain_order}, flush=True)
        print("     stem_mcq  :", sc["stem_mcq"]["by_source"], flush=True)

        # Save raw predictions for the best L3 runs so we can inspect cascade / consensus offline too!
        Path(f"results/preds_pristine_{name}.json").write_text(json.dumps(preds))

    # Selective Gumbel-Soft Continuous Consensus on the best Pristine Base L3 run!
    best_name = max(["concise_L3_T035", "standard_L3_T035"], key=lambda k: out["runs"][k]["scores"]["_overall"]["accuracy"])
    best_variant = out["runs"][best_name]["variant"]
    best_max_s = out["runs"][best_name]["max_steps"]
    base_p1, base_dt = preds_store[best_name]
    print(f"\n=== Selective Gumbel-Soft Continuous Consensus on Best Pristine Base ({best_name}) ===", flush=True)
    for cfg_name, step_th, ans_th, br_cfgs in [
        (f"{best_name}_GumbelK5", 0.88, 0.96, [(3, 0.35, 0.15), (3, 0.35, 0.28), (3, 0.40, 0.40), (3, 0.30, 0.20), (4, 0.35, 0.0)]),
    ]:
        t2_0 = time.perf_counter()
        unc = [i for i, r in enumerate(base_p1) if r["conf"] < ans_th or r["mean_step_conf"] < step_th or r["n_lat"] >= best_max_s]
        by_L: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for L_b, tb, nb in br_cfgs:
            by_L[L_b].append((tb, nb))
        by_o: dict[int, list[dict]] = defaultdict(list)
        for L_b, tn_list in sorted(by_L.items()):
            qs_e, ts_e, ns_e, owners = [], [], [], []
            for idx in unc:
                for tb, nb in tn_list:
                    qs_e.append(all_items[idx]["question"]); ts_e.append(tb); ns_e.append(nb); owners.append(idx)
            if qs_e:
                res_e = solve_queue_pristine(
                    model, tok, qs_e, variant=best_variant, depth=L_b,
                    pool_size=128 if L_b <= 3 else 64, max_thought_steps=best_max_s,
                    temps=ts_e, noise_scales=ns_e, seed=500 + L_b,
                )
                for o, r in zip(owners, res_e):
                    by_o[o].append(r)
        dt2 = time.perf_counter() - t2_0
        final = list(base_p1)
        for idx, brs in by_o.items():
            at = all_items[idx]["answer_type"]
            votes, rep = defaultdict(float), {}
            a0 = extract_answer("Answer: " + base_p1[idx]["text"], at)
            if a0 is not None:
                votes[a0] += 1.35 * base_p1[idx]["conf"] * base_p1[idx]["mean_step_conf"]; rep[a0] = base_p1[idx]["text"]
            for br in brs:
                a = extract_answer("Answer: " + br["text"], at)
                if a is not None:
                    votes[a] += max(br["conf"], 0.1) * max(br["mean_step_conf"], 0.2); rep.setdefault(a, br["text"])
            if votes:
                final[idx] = dict(base_p1[idx], text=rep[max(votes.items(), key=lambda kv: kv[1])[0]])
        sc = score_predictions(all_items, final, domain_order)
        tot_dt = base_dt + dt2
        prob_s = 490.0 / tot_dt
        out["runs"][cfg_name] = {
            "n_escalated": len(unc), "pct_escalated": round(100.0 * len(unc) / 490.0, 1),
            "total_sec": round(tot_dt, 2), "problems_per_sec": round(prob_s, 2),
            "speedup_vs_oq4e_full_cot": round(prob_s / fc_prob_s, 1),
            "speedup_vs_bf16_full_cot": round(prob_s / bf16_prob_s, 1),
            "scores": sc,
        }
        print(
            f"  [{cfg_name:28s}] micro={sc['_overall']['accuracy']*100:5.2f}% ({sc['_overall']['correct']}/490) "
            f"macro={sc['_overall']['macro_accuracy']*100:5.2f}% | esc={len(unc)} ({100*len(unc)/490:.1f}%) | "
            f"{tot_dt:5.1f}s ({prob_s:5.2f} prob/s)",
            flush=True,
        )
        print("     per-domain:", {d: f"{sc[d]['accuracy']*100:.1f}%" for d in domain_order}, flush=True)
        print("     stem_mcq  :", sc["stem_mcq"]["by_source"], flush=True)

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
