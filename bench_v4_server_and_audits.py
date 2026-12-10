"""Apples-to-Apples Server Throughput (B=max vs B=max) on ALL 3,963 External Problems + HumanEval+ pass@1 + Free-Form & Zero-Regression Audits.

Evaluates on the EXACT SAME oQ4e oMLX Metal 4 NAX runtime, KV cache, sync_stride=4 GPU burst loop,
and continuous-batching slot-refill scheduler at matched KV memory budget (zero engine handicapping!):
  1. ZERO-REGRESSION AUDIT (v11 PointerBank):
       - Round-trip bit_exact=True (0.000000e+00), 48-passage NLL, 90-Q Direct VarLoop MCQ, Bundled DSpark parity.
  2. FREE-FORM / OPEN-ENDED CHAT AUDIT (20 diverse prompts WITHOUT 'Answer:' suffix):
       - Pristine Base (bank.disable()) vs v11 (bank.enable()): verifies zero formatting collapse or short-answer overfitting.
  3. REAL CODE GENERATION (`HumanEval+`, ALL 164 problems, real sandboxed Python unit-test pass@1):
       - Batched Full CoT (oQ4e L=3, B=128)
       - Batched Pristine Soft Thinking -> Free-form code emission (NO 'Answer:' bridge!, L=3, B=128)
       - Batched v11 Soft Thinking -> Free-form code emission (NO 'Answer:' bridge!, L=2, B=192 & L=3, B=128)
  4. TABLE 2 (B=max vs B=max Server Throughput across ALL 3,799 external reasoning/math problems:
       GSM8K 1,319 | MATH-500 500 | AIME 24/25 60 | GPQA Diamond 198 | MMLU-Pro 280 | ARC-C 1,172 | BBH 270):
       - Batched Full CoT (oQ4e L=3, B=128, uncapped 1024/1536) — EXACT same continuous-batching engine!
       - Batched Pristine Soft Thinking (L=3, B=128, matched uncapped 768/1280)
       - Batched v11 Difficulty-Aware Soft Thinking (L=2, B=192 — exact matched KV memory 192x20 = 128x30 — both uncapped & cap=240!)
       - Strict Nested 5-Fold CV Calibrated Batched Cascade (`v11 L=2 -> Pristine Base L=3`) & Fixed-Budget Pareto (0/10/25/50/100%).
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

from bench_neuralese_v6_final import eval_direct_mcq_varloop, eval_full_nll
from bench_neuralese_v9_final import check_dspark_parity
from bench_v4_b1_ablation import nested_5fold_cv_pareto
from neuralese_champion_engine import (
    END_MSG_ID,
    END_SAMP_ID,
    HALT_SET,
    STATE_DONE,
    _TOPK8_KERNEL,
    _extend_cache_inplace,
    _filter_cache_inplace,
    embed_omlx,
    set_loop_passes_omlx,
)
from neuralese_fused_engine import make_batched_cache
from neuralese_hyper_engine import NeuralesePointerBank, _prefill_chunk_ids, solve_hyper_queue
from v4_eval_utils import eval_humaneval_plus_item, grade_v4_item

BASE_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
V11_ADAPTER = "checkpoints/mlx_neuralese_v11_adapter.safetensors"
BENCH_PATH = Path("data/v4_external_benchmarks.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
OUT_SERVER_PATH = Path("results/eval_v4_server_bmax_all3963.json")
OUT_FREEFORM_PATH = Path("results/eval_v4_freeform_and_zeroreg.json")
RAW_DIR = Path("results/v4_bmax_raw")

REASONING_SUITES = ["gsm8k", "math500", "aime24_25", "gpqa_diamond", "mmlu_pro", "arc_challenge", "bbh"]
HARD_SUITES = {"math500", "aime24_25", "gpqa_diamond", "mmlu_pro", "bbh"}
BASE_BRIDGE = "<|end_message|><|message_model|><|content_text|>Answer:"


def _format_cot_prompt(tok, question: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{question}"}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="low",
    )


def _format_code_prompt(tok, he_prompt: str, add_think: bool = False) -> str:
    content = (
        "Complete the following Python function cleanly and accurately. "
        "Return the complete function inside a ```python code block.\n\n"
        f"```python\n{he_prompt}```"
    )
    p = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="low",
    )
    if add_think:
        p = p + "<|message_model|><|content_thinking|>"
    return p


def solve_batched_discrete_cot_queue(
    model,
    tok,
    raw_prompts: list[str],
    depth: int = 3,
    pool_size: int = 128,
    max_tokens: int = 1024,
    sync_stride: int = 4,
) -> tuple[list[dict], dict[str, float]]:
    """Peak-Throughput Continuous-Batching Discrete Greedy Full CoT on the EXACT SAME oQ4e KV-Cache Engine.

    Mirrors `solve_hyper_queue` (LPT sorting, 64-chunk prefill, branchless sync_stride=4 GPU burst,
    continuous slot-refill & KV compaction) so Batched Full CoT has ZERO engine/scheduler handicap!
    """
    t_total0 = time.perf_counter()
    N = len(raw_prompts)
    if N == 0:
        return [], {"total_sec": 0.0, "prefill_sec": 0.0, "decode_sec": 0.0}
    set_loop_passes_omlx(model, depth)

    all_pids = [tok.encode(p, add_special_tokens=False) for p in raw_prompts]
    order = sorted(range(N), key=lambda i: len(all_pids[i]), reverse=True)

    t_pf0 = time.perf_counter()
    init_n = min(pool_size, N)
    init_ids = order[:init_n]
    q_ptr = init_n

    cache = None
    h_parts = []
    for s in range(0, init_n, 64):
        sub_ids = init_ids[s : s + 64]
        cs, hs = _prefill_chunk_ids(model, [all_pids[i] for i in sub_ids])
        if cache is None:
            cache = cs
        else:
            _extend_cache_inplace(cache, cs)
        h_parts.append(hs)
    h = mx.concatenate(h_parts, axis=0)
    mx.eval(h)
    prefill_sec = time.perf_counter() - t_pf0

    orig_ids = list(init_ids)
    done_flags = [False] * init_n
    tok_lists: list[list[int]] = [[] for _ in range(init_n)]
    results: list[dict | None] = [None] * N
    eos_id = int(END_SAMP_ID)
    decode_sec = 0.0

    def _harvest(keep_mask: list[bool]) -> None:
        for i, keep in enumerate(keep_mask):
            if not keep:
                oid = orig_ids[i]
                if results[oid] is None:
                    tks = tok_lists[i]
                    results[oid] = {
                        "text": tok.decode(tks, skip_special_tokens=True).strip(),
                        "raw_text": tok.decode(tks, skip_special_tokens=False),
                        "tokens": len(tks),
                    }

    max_outer = (max_tokens + 8) * (N // max(pool_size, 1) + 4)
    for _ in range(max_outer // max(sync_stride, 1) + 16):
        Ba = len(orig_ids)
        if Ba == 0:
            break

        t_dec0 = time.perf_counter()
        burst_tids = []
        for _st in range(sync_stride):
            lg = model.logits_from_hidden(h)
            tid = mx.argmax(lg[:, 0, :], axis=-1).astype(mx.int32)
            burst_tids.append(tid)
            h = model.model(None, cache=cache, input_embeddings=embed_omlx(model, tid[:, None]), capture={})
        tids_mat = mx.stack(burst_tids, axis=1)  # (Ba, sync_stride)
        mx.eval(h, tids_mat)
        decode_sec += time.perf_counter() - t_dec0

        tmat = tids_mat.tolist()
        for i in range(Ba):
            if done_flags[i]:
                continue
            for t in tmat[i]:
                tok_lists[i].append(int(t))
                if int(t) == eos_id or len(tok_lists[i]) >= max_tokens:
                    done_flags[i] = True
                    break

        keep_mask = [not f for f in done_flags]
        active_cnt = sum(keep_mask)
        done_cnt = Ba - active_cnt

        if done_cnt > 0:
            _harvest(keep_mask)

        # Continuous Slot-Refill
        if q_ptr < N and (done_cnt >= 48 or active_cnt == 0):
            keep = [i for i, k in enumerate(keep_mask) if k]
            add_n = min(pool_size - len(keep), N - q_ptr)
            add_ids = order[q_ptr : q_ptr + add_n]
            q_ptr += add_n

            t_pf1 = time.perf_counter()
            new_c, new_hp = None, []
            for s in range(0, add_n, 64):
                sub = add_ids[s : s + 64]
                cs, hs = _prefill_chunk_ids(model, [all_pids[i] for i in sub])
                if new_c is None:
                    new_c = cs
                else:
                    _extend_cache_inplace(new_c, cs)
                new_hp.append(hs)
            h_new = mx.concatenate(new_hp, axis=0)
            mx.eval(h_new)
            prefill_sec += time.perf_counter() - t_pf1

            if keep:
                _filter_cache_inplace(cache, keep)
                _extend_cache_inplace(cache, new_c)
                kmx = mx.array(keep, dtype=mx.int32)
                h = mx.concatenate([h[kmx], h_new], axis=0)
                orig_ids = [orig_ids[i] for i in keep] + add_ids
                done_flags = [False] * len(orig_ids)
                tok_lists = [tok_lists[i] for i in keep] + [[] for _ in range(add_n)]
            else:
                cache = new_c
                h = h_new
                orig_ids = list(add_ids)
                done_flags = [False] * add_n
                tok_lists = [[] for _ in range(add_n)]
            mx.eval(h)
        elif active_cnt == 0:
            break
        elif (Ba > 64 and active_cnt >= 64 and done_cnt >= int(Ba * 0.40)) or (Ba > 32 and active_cnt <= 32):
            keep = [i for i, k in enumerate(keep_mask) if k]
            _filter_cache_inplace(cache, keep)
            kmx = mx.array(keep, dtype=mx.int32)
            h = h[kmx]
            orig_ids = [orig_ids[i] for i in keep]
            done_flags = [False] * len(orig_ids)
            tok_lists = [tok_lists[i] for i in keep]
            mx.eval(h)

    # Harvest any stragglers
    if orig_ids:
        _harvest([False] * len(orig_ids))
    for i in range(N):
        if results[i] is None:
            results[i] = {"text": "", "raw_text": "", "tokens": 0}
    del cache
    mx.clear_cache()

    total_sec = time.perf_counter() - t_total0
    return results, {  # type: ignore[return-value]
        "total_sec": round(total_sec, 2),
        "prefill_sec": round(prefill_sec, 2),
        "decode_sec": round(decode_sec, 2),
    }


def solve_batched_soft_freeform(
    model,
    tok,
    raw_prompts: list[str],
    depth: int = 3,
    pool_size: int = 128,
    max_thought_steps: int = 240,
    max_ans_tokens: int = 448,
    temp: float = 0.35,
) -> tuple[list[dict], float]:
    """Batched Soft Thinking -> Free-Form text/code emission (NO 'Answer:' bridge!) for HumanEval+ & Open-Ended Chat."""
    t0 = time.perf_counter()
    N = len(raw_prompts)
    set_loop_passes_omlx(model, depth)
    b_ids = tok.encode("<|end_message|><|message_model|><|content_text|>", add_special_tokens=False)
    n_bridge = len(b_ids)
    b_embs = embed_omlx(model, mx.array([b_ids], dtype=mx.int32))[0]
    mx.eval(b_embs)

    all_pids = [tok.encode(p, add_special_tokens=False) for p in raw_prompts]
    order = sorted(range(N), key=lambda i: len(all_pids[i]), reverse=True)
    results: list[dict] = [None] * N  # type: ignore[list-item]
    inv_t = 1.0 / float(temp)

    for start in range(0, N, pool_size):
        chunk_ids = order[start : start + pool_size]
        Ba = len(chunk_ids)
        cache, h_parts = None, []
        for s in range(0, Ba, 48):
            cs, hs = _prefill_chunk_ids(model, [all_pids[i] for i in chunk_ids[s : s + 48]])
            if cache is None:
                cache = cs
            else:
                _extend_cache_inplace(cache, cs)
            h_parts.append(hs)
        h = mx.concatenate(h_parts, axis=0)
        mx.eval(h)
        dtype = h.dtype

        orig_ids = list(chunk_ids)
        phases = [0] * Ba
        lats = [0] * Ba
        ans_toks: list[list[int]] = [[] for _ in range(Ba)]

        for _ in range(max_thought_steps + max_ans_tokens + n_bridge + 8):
            cur_B = len(orig_ids)
            active = [i for i, ph in enumerate(phases) if ph != STATE_DONE]
            if not active:
                break
            if (cur_B > 64 and len(active) >= 64 and (cur_B - len(active)) >= int(cur_B * 0.40)) or (cur_B > 16 and len(active) <= 16):
                kmx = mx.array(active, dtype=mx.int32)
                _filter_cache_inplace(cache, active)
                h = h[kmx]
                orig_ids = [orig_ids[i] for i in active]
                phases = [phases[i] for i in active]
                lats = [lats[i] for i in active]
                ans_toks = [ans_toks[i] for i in active]
                cur_B = len(orig_ids)

            lg = model.logits_from_hidden(h)
            top_idx, top_l = _TOPK8_KERNEL(
                inputs=[lg.astype(mx.float32)],
                grid=(cur_B * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(cur_B, 1, 8), (cur_B, 1, 8)], output_dtypes=[mx.int32, mx.float32],
            )
            probs = mx.softmax(top_l * inv_t, axis=-1)
            halt_p = mx.sum(mx.where(top_idx == END_MSG_ID, probs, 0.0), axis=-1)[:, 0]
            top1 = top_idx[:, 0, 0]
            mx.eval(halt_p, top1, top_idx, probs)
            t1_l = top1.tolist()
            hp_l = halt_p.tolist()
            top8_e = embed_omlx(model, top_idx.reshape(cur_B, 8)).reshape(cur_B, 8, -1)
            soft_e = mx.sum(probs[:, 0, :, None] * top8_e.astype(mx.float32), axis=1).astype(dtype)

            b_slots, a_slots = [], []
            for i in range(cur_B):
                ph = phases[i]
                if ph == STATE_DONE:
                    continue
                if ph == 0:
                    t1 = int(t1_l[i])
                    if t1 in HALT_SET or float(hp_l[i]) >= 0.50 or lats[i] >= max_thought_steps:
                        b_slots.append((i, 0))
                        phases[i] = 1
                    else:
                        lats[i] += 1
                elif 1 <= ph < n_bridge:
                    b_slots.append((i, ph))
                    phases[i] = ph + 1
                else:
                    t1 = int(t1_l[i])
                    ans_toks[i].append(t1)
                    if t1 in HALT_SET or len(ans_toks[i]) >= max_ans_tokens:
                        phases[i] = STATE_DONE
                        results[orig_ids[i]] = {
                            "text": tok.decode(ans_toks[i], skip_special_tokens=True).strip(),
                            "n_lat": lats[i], "n_ans": len(ans_toks[i]),
                        }
                    else:
                        a_slots.append((i, t1))
            next_emb = soft_e
            if b_slots:
                next_emb[mx.array([s for s, _ in b_slots], dtype=mx.int32)] = b_embs[mx.array([bi for _, bi in b_slots], dtype=mx.int32)]
            if a_slots:
                next_emb[mx.array([s for s, _ in a_slots], dtype=mx.int32)] = embed_omlx(model, mx.array([[tid for _, tid in a_slots]], dtype=mx.int32))[0].astype(dtype)
            h = model.model(None, cache=cache, input_embeddings=next_emb[:, None, :], capture={})

        for i, oid in enumerate(orig_ids):
            if results[oid] is None:
                results[oid] = {
                    "text": tok.decode(ans_toks[i], skip_special_tokens=True).strip(),
                    "n_lat": lats[i], "n_ans": len(ans_toks[i]),
                }
        del cache
        mx.clear_cache()

    return results, round(time.perf_counter() - t0, 2)


def audit_freeform_chat(model, tok, bank: NeuralesePointerBank, ff_prompts: list[dict]) -> dict[str, Any]:
    """Audit 20 open-ended multi-sentence prompts WITHOUT 'Answer:' suffix on Pristine Base vs v11!"""
    raw_ps = [
        tok.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="low",
        ) + "<|message_model|><|content_thinking|>"
        for p in ff_prompts
    ]
    out = {}
    for label, enable in [("PristineBase_Disabled", False), ("v11_PointerBank_Enabled", True)]:
        if enable:
            bank.enable()
        else:
            bank.disable()
        res, dt = solve_batched_soft_freeform(model, tok, raw_ps, depth=3, pool_size=20, max_thought_steps=120, max_ans_tokens=360)
        words, sents, collapsed, has_code = [], [], 0, 0
        samples = []
        for p, r in zip(ff_prompts, res):
            txt = r["text"].strip()
            w = len(txt.split())
            sc = len([s for s in re.split(r"[.!?]+", txt) if len(s.strip()) > 8])
            is_short_collapse = (w < 25) or txt.startswith("Answer:")
            words.append(w)
            sents.append(sc)
            collapsed += int(is_short_collapse)
            if p["category"] == "coding_help" and ("def " in txt or "SELECT " in txt.upper() or "class " in txt or "```" in txt):
                has_code += 1
            samples.append({
                "id": p["id"], "category": p["category"], "words": w,
                "n_lat": r["n_lat"], "collapsed": is_short_collapse, "preview": txt[:260],
            })
        out[label] = {
            "n": len(ff_prompts),
            "avg_words": round(sum(words) / len(words), 1),
            "avg_sentences": round(sum(sents) / len(sents), 1),
            "formatting_collapse_count": collapsed,
            "coding_prompts_with_code": f"{has_code}/{sum(1 for p in ff_prompts if p['category']=='coding_help')}",
            "wall_sec": dt,
            "samples": samples,
        }
        print(f"  [Free-Form Audit {label:24s}] avg_words={out[label]['avg_words']} | collapse={collapsed}/20 | code_ok={out[label]['coding_prompts_with_code']}", flush=True)
    bank.disable()
    return out


def eval_humaneval_mode(model, tok, he_items: list[dict], tag: str, mode: str, depth: int = 3, pool_size: int = 128) -> dict[str, Any]:
    meta_f = RAW_DIR / f"{tag}_humaneval_plus_meta.json"
    recs_f = RAW_DIR / f"{tag}_humaneval_plus.json"
    if meta_f.exists() and recs_f.exists():
        meta = json.loads(meta_f.read_text())
        print(f"  [CACHED {tag:22s}] humaneval_plus: pass@1={meta['pass_at_1']*100:5.2f}% ({meta['passed']:3d}/{meta['n']}) | {meta['wall_sec']:5.1f}s ({meta['prob_per_sec']:5.2f} prob/s)", flush=True)
        return meta

    if mode == "discrete_cot":
        he_prompts = [_format_code_prompt(tok, it["prompt"], add_think=False) for it in he_items]
        outs, st = solve_batched_discrete_cot_queue(model, tok, he_prompts, depth=depth, pool_size=pool_size, max_tokens=768, sync_stride=4)
        he_dt = st["total_sec"]
        he_ok, he_st, he_recs = 0, 0, []
        for o, it in zip(outs, he_items):
            # Strip thinking block if present so code extractor sees final answer!
            txt = o["raw_text"].split("<|content_text|>")[-1].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
            if not txt:
                txt = o["text"]
            passed, msg = eval_humaneval_plus_item(txt, it["prompt"], it["test"], it["entry_point"])
            he_ok += int(passed)
            he_st += o["tokens"]
            he_recs.append({"id": it["id"], "passed": passed, "msg": msg, "tokens": o["tokens"]})
    else:
        he_prompts = [_format_code_prompt(tok, it["prompt"], add_think=True) for it in he_items]
        he_res, he_dt = solve_batched_soft_freeform(model, tok, he_prompts, depth=depth, pool_size=pool_size, max_thought_steps=240, max_ans_tokens=448)
        he_ok, he_st, he_recs = 0, 0, []
        for r, it in zip(he_res, he_items):
            passed, msg = eval_humaneval_plus_item(r["text"], it["prompt"], it["test"], it["entry_point"])
            he_ok += int(passed)
            he_st += r["n_lat"] + r["n_ans"]
            he_recs.append({"id": it["id"], "passed": passed, "msg": msg, "n_lat": r["n_lat"], "n_ans": r["n_ans"]})

    meta = {
        "n": len(he_items), "passed": he_ok, "pass_at_1": round(he_ok / len(he_items), 4),
        "avg_steps": round(he_st / len(he_items), 1),
        "wall_sec": round(he_dt, 2), "prob_per_sec": round(len(he_items) / max(he_dt, 1e-6), 2),
        "tok_or_steps_per_sec": round(he_st / max(he_dt, 1e-6), 1),
    }
    recs_f.write_text(json.dumps(he_recs))
    meta_f.write_text(json.dumps(meta, indent=2))
    print(f"  [{tag:28s}] humaneval_plus: pass@1={100*he_ok/len(he_items):5.2f}% ({he_ok:3d}/{len(he_items)}) | avg_st={he_st/len(he_items):5.1f} | {he_dt:5.1f}s ({meta['prob_per_sec']:5.2f} prob/s, {meta['tok_or_steps_per_sec']:.1f} st/s)", flush=True)
    return meta


def run_reasoning_suite_mode(
    model, tok, suites_dict: dict[str, list[dict]], tag: str, mode: str,
    depth: int = 3, pool_size: int = 128, max_std: int = 768, max_hard: int = 1280,
) -> tuple[dict[str, Any], dict[str, list[dict]]]:
    out_suites: dict[str, Any] = {}
    raw_by_suite: dict[str, list[dict]] = {}
    tot_ok, tot_n, tot_steps, tot_sec = 0, 0, 0, 0.0

    for sname in REASONING_SUITES:
        items = suites_dict[sname]
        recs_f = RAW_DIR / f"{tag}_{sname}.json"
        meta_f = RAW_DIR / f"{tag}_{sname}_meta.json"
        if recs_f.exists() and meta_f.exists():
            recs = json.loads(recs_f.read_text())
            meta = json.loads(meta_f.read_text())
            out_suites[sname] = meta
            raw_by_suite[sname] = recs
            tot_ok += meta["correct"]
            tot_n += meta["n"]
            tot_steps += int(round(meta["avg_steps"] * meta["n"]))
            tot_sec += meta["wall_sec"]
            print(f"  [CACHED {tag:22s}] {sname:14s}: {meta['accuracy']*100:5.2f}% ({meta['correct']:4d}/{meta['n']:4d}) | {meta['wall_sec']:5.1f}s ({meta['prob_per_sec']:5.2f} prob/s)", flush=True)
            continue

        cap = max_hard if sname in HARD_SUITES else max_std
        if mode == "discrete_cot":
            prompts = [_format_cot_prompt(tok, it["question"]) for it in items]
            outs, st = solve_batched_discrete_cot_queue(model, tok, prompts, depth=depth, pool_size=pool_size, max_tokens=cap, sync_stride=4)
            dt = st["total_sec"]
            per_ms = (dt * 1000.0) / len(items)
            ok, steps_s, recs = 0, 0, []
            for o, it in zip(outs, items):
                # Grade full text (if content_text is present, prefer it, else full text)
                txt = o["raw_text"].split("<|content_text|>")[-1].replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
                if not txt:
                    txt = o["text"]
                g_ok, pred = grade_v4_item(txt, it["gold"], it["answer_type"])
                if not g_ok and txt != o["text"]:
                    g_ok, pred = grade_v4_item(o["text"], it["gold"], it["answer_type"])
                ok += int(g_ok)
                steps_s += o["tokens"]
                recs.append({
                    "id": it["id"], "benchmark": sname, "correct": g_ok, "pred": pred,
                    "steps": o["tokens"], "ms": round(per_ms, 2), "avg_L": float(depth),
                })
        else:
            qs = [it["question"] for it in items]
            preds, st = solve_hyper_queue(
                model, tok, qs, prompt_mode="standard_low_think", bridge_text=BASE_BRIDGE,
                depth=depth, pool_size=pool_size, max_thought_steps=cap, max_ans_tokens=20,
                temps=0.35, noise_scales=0.0, sync_stride=4, seed=42,
            )
            dt = st["total_sec"]
            per_ms = (dt * 1000.0) / len(items)
            ok, steps_s, recs = 0, 0, []
            for r, it in zip(preds, items):
                g_ok, pred = grade_v4_item("Answer: " + r["text"], it["gold"], it["answer_type"])
                ok += int(g_ok)
                steps_s += r["n_lat"] + r["n_ans"]
                recs.append({
                    "id": it["id"], "benchmark": sname, "correct": g_ok, "pred": pred,
                    "steps": r["n_lat"] + r["n_ans"], "n_lat": r["n_lat"],
                    "conf": r["conf"], "mean_step_conf": r["mean_step_conf"],
                    "ms": round(per_ms, 2), "avg_L": float(depth),
                })

        n = len(items)
        meta = {
            "n": n, "correct": ok, "accuracy": round(ok / n, 4),
            "avg_steps": round(steps_s / n, 1),
            "wall_sec": round(dt, 2), "prob_per_sec": round(n / max(dt, 1e-6), 2),
            "tok_or_steps_per_sec": round(steps_s / max(dt, 1e-6), 1),
        }
        out_suites[sname] = meta
        raw_by_suite[sname] = recs
        recs_f.write_text(json.dumps(recs))
        meta_f.write_text(json.dumps(meta, indent=2))
        tot_ok += ok
        tot_n += n
        tot_steps += steps_s
        tot_sec += dt
        print(f"  [{tag:28s}] {sname:14s}: {100*ok/n:5.2f}% ({ok:4d}/{n:4d}) | avg_st={steps_s/n:5.1f} | {dt:5.1f}s ({meta['prob_per_sec']:5.2f} prob/s, {meta['tok_or_steps_per_sec']:.1f} st/s)", flush=True)
        mx.clear_cache()

    return {
        "overall_reasoning": {
            "n": tot_n, "correct": tot_ok,
            "micro_accuracy": round(tot_ok / tot_n, 4),
            "macro_accuracy": round(sum(out_suites[s]["accuracy"] for s in REASONING_SUITES) / len(REASONING_SUITES), 4),
            "avg_steps": round(tot_steps / tot_n, 1),
            "total_wall_sec": round(tot_sec, 2),
            "prob_per_sec": round(tot_n / max(tot_sec, 1e-6), 2),
            "tok_or_steps_per_sec": round(tot_steps / max(tot_sec, 1e-6), 1),
        },
        "by_benchmark": out_suites,
    }, raw_by_suite


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads(BENCH_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    suites_dict = bench["benchmarks"]
    he_items = suites_dict["humaneval_plus"]

    # --- 1. ZERO-REGRESSION DSPARK CHECK + POINTERBANK + FREE-FORM AUDIT (FAST, SAVED IMMEDIATELY!) ---
    if OUT_FREEFORM_PATH.exists():
        print(f"=== 1-2. CACHED ZERO-REGRESSION & FREE-FORM AUDIT ({OUT_FREEFORM_PATH}) ===", flush=True)
        model, tok = load_text_model(BASE_MODEL)
        set_loop_passes_omlx(model, 3)
        mx.eval(model.parameters())
        bank = NeuralesePointerBank(model, V11_ADAPTER, lora_scale=2.0)
    else:
        print("=== 1. ZERO-REGRESSION DSPARK CHECK ON PRISTINE BASE oQ4e ===", flush=True)
        dspark_clean = asyncio.run(check_dspark_parity(BASE_MODEL))
        print(f"  DSpark Parity: {dspark_clean}", flush=True)
        mx.clear_cache()

        model, tok = load_text_model(BASE_MODEL)
        set_loop_passes_omlx(model, 3)
        mx.eval(model.parameters())

        x_t = mx.array([tok.encode("The derivative of x^3 is", add_special_tokens=False)], dtype=mx.int32)
        lg0 = model(x_t).astype(mx.float32); mx.eval(lg0)
        bank = NeuralesePointerBank(model, V11_ADAPTER, lora_scale=2.0)
        t_e = time.perf_counter(); bank.enable(); en_ms = (time.perf_counter() - t_e) * 1000.0
        lg1 = model(x_t).astype(mx.float32); mx.eval(lg1)
        t_d = time.perf_counter(); bank.disable(); di_ms = (time.perf_counter() - t_d) * 1000.0
        lg2 = model(x_t).astype(mx.float32); mx.eval(lg2)
        fin = mx.isfinite(lg0)
        rt_diff = float(mx.max(mx.where(fin, mx.abs(lg0 - lg2), 0.0)).item())
        ad_diff = float(mx.max(mx.where(fin, mx.abs(lg0 - lg1), 0.0)).item())
        bit_exact = bool(mx.array_equal(lg0, lg2).item())
        assert bit_exact and rt_diff == 0.0, f"v11 PointerBank roundtrip failed: {rt_diff}"
        print(f"  v11 PointerBank: switch={en_ms:.3f}ms/{di_ms:.3f}ms | bit_exact={bit_exact} diff={rt_diff:.6e} (adapted_diff={ad_diff:.3f})", flush=True)

        nll_l3 = eval_full_nll(model, tok, eval_suite, depth=3)
        direct_mcq = eval_direct_mcq_varloop(model, tok, eval_suite)
        print(f"  Zero-Regression NLL L=3: {nll_l3} | Direct 90-Q MCQ: {direct_mcq}", flush=True)

        print("\n=== 2. FREE-FORM / OPEN-ENDED CHAT AUDIT (20 PROMPTS, NO 'Answer:' SUFFIX) ===", flush=True)
        ff_audit = audit_freeform_chat(model, tok, bank, bench["freeform_chat"])

        OUT_FREEFORM_PATH.write_text(json.dumps({
            "zero_regression": {
                "pointer_bank_bit_exact": bit_exact,
                "pointer_bank_roundtrip_diff": rt_diff,
                "pointer_bank_switch_ms": round(en_ms, 4),
                "nll_L3": nll_l3,
                "direct_mcq_varloop": direct_mcq,
                "dspark_parity": dspark_clean,
            },
            "freeform_chat_audit": ff_audit,
        }, indent=2))
        print(f"Saved {OUT_FREEFORM_PATH}", flush=True)

    # --- 3. REAL CODE GENERATION: HumanEval+ (ALL 164 PROBLEMS, REAL SANDBOXED UNIT-TEST pass@1!) ---
    print("\n=== 3. REAL CODE GENERATION: HumanEval+ (ALL 164 PROBLEMS, REAL UNIT-TEST pass@1) ===", flush=True)
    bank.disable()
    he_cot = eval_humaneval_mode(model, tok, he_items, tag="FullCoT_L3_B128", mode="discrete_cot", depth=3, pool_size=128)
    he_prist = eval_humaneval_mode(model, tok, he_items, tag="Pristine_Soft_L3_B128", mode="soft", depth=3, pool_size=128)
    bank.enable()
    he_v11_l2 = eval_humaneval_mode(model, tok, he_items, tag="v11_Soft_L2_B192", mode="soft", depth=2, pool_size=192)
    he_v11_l3 = eval_humaneval_mode(model, tok, he_items, tag="v11_Soft_L3_B128", mode="soft", depth=3, pool_size=128)
    bank.disable()

    # --- 4. TABLE 2: APPLES-TO-APPLES SERVER THROUGHPUT (B=max vs B=max, ALL 3,799 REASONING ITEMS!) ---
    print("\n=== 4. TABLE 2: APPLES-TO-APPLES B=max vs B=max (ALL 3,799 EXTERNAL REASONING ITEMS) ===", flush=True)
    bank.disable()
    cot_bmax, raw_cot = run_reasoning_suite_mode(
        model, tok, suites_dict, tag="FullCoT_L3_B128", mode="discrete_cot",
        depth=3, pool_size=128, max_std=1024, max_hard=1536,
    )
    cot_bmax["humaneval_plus"] = he_cot

    prist_bmax, raw_prist = run_reasoning_suite_mode(
        model, tok, suites_dict, tag="Pristine_Soft_L3_B128", mode="soft",
        depth=3, pool_size=128, max_std=768, max_hard=1280,
    )
    prist_bmax["humaneval_plus"] = he_prist

    bank.enable()
    v11_l2_uncapped, raw_v11_l2_uncapped = run_reasoning_suite_mode(
        model, tok, suites_dict, tag="v11_Soft_L2_B192_Uncapped", mode="soft",
        depth=2, pool_size=192, max_std=768, max_hard=1280,
    )
    v11_l2_uncapped["humaneval_plus"] = he_v11_l2

    v11_l2_fast, raw_v11_l2_fast = run_reasoning_suite_mode(
        model, tok, suites_dict, tag="v11_Soft_L2_B192_Cap240", mode="soft",
        depth=2, pool_size=192, max_std=240, max_hard=240,
    )
    v11_l2_fast["humaneval_plus"] = he_v11_l2
    bank.disable()

    # --- 5. LEAK-FREE NESTED 5-FOLD CV SERVER CASCADES (ALL 3,799 EXTERNAL ITEMS!) ---
    all_items_flat = [it for s in REASONING_SUITES for it in suites_dict[s]]
    flat_prist = [r for s in REASONING_SUITES for r in raw_prist[s]]
    flat_v11_unc = [r for s in REASONING_SUITES for r in raw_v11_l2_uncapped[s]]
    flat_v11_fast = [r for s in REASONING_SUITES for r in raw_v11_l2_fast[s]]

    cv_server_uncapped = nested_5fold_cv_pareto(all_items_flat, flat_v11_unc, flat_prist)
    cv_server_fast = nested_5fold_cv_pareto(all_items_flat, flat_v11_fast, flat_prist)

    cot_ps = cot_bmax["overall_reasoning"]["prob_per_sec"]
    # Also note matched PyTorch MPS BF16 (16.85 tok/s, B=1) purely labeled as full-stack migration!
    cot_avg_tok = cot_bmax["overall_reasoning"]["avg_steps"]
    bf16_ps = 16.85 / max(cot_avg_tok, 1.0)

    methods = {
        "FullCoT_L3_B128": cot_bmax,
        "Pristine_Soft_L3_B128": prist_bmax,
        "v11_Soft_L2_B192_Uncapped": v11_l2_uncapped,
        "v11_Soft_L2_B192_Cap240": v11_l2_fast,
    }
    for mname, md in methods.items():
        ps = md["overall_reasoning"]["prob_per_sec"]
        md["overall_reasoning"]["speedup_vs_batched_full_cot_b128"] = round(ps / max(cot_ps, 1e-6), 2)
        md["overall_reasoning"]["full_stack_migration_vs_pytorch_bf16_b1"] = round(ps / max(bf16_ps, 1e-6), 1)

    server_out = {
        "total_external_problems": bench["total_external_problems"],
        "reasoning_suites": REASONING_SUITES,
        "matched_kv_memory_note": "L=3 at B=128 uses 128*30=3,840 KV layer-slots; L=2 at B=192 uses 192*20=3,840 KV layer-slots (exact matched KV RAM budget on the same oQ4e continuous-batching engine).",
        "methods": methods,
        "humaneval_plus_all_modes": {
            "FullCoT_L3_B128": he_cot,
            "Pristine_Soft_L3_B128": he_prist,
            "v11_Soft_L2_B192": he_v11_l2,
            "v11_Soft_L3_B128": he_v11_l3,
        },
        "nested_5fold_cv_server_v11L2Uncapped_to_PristineL3": cv_server_uncapped,
        "nested_5fold_cv_server_v11L2Cap240_to_PristineL3": cv_server_fast,
    }

    OUT_SERVER_PATH.write_text(json.dumps(server_out, indent=2))
    print("\n=== TABLE 2 SUMMARY (ALL 3,799 REASONING + 164 HumanEval+) ===", flush=True)
    for mname, md in methods.items():
        ov = md["overall_reasoning"]
        print(
            f"  {mname:28s} | micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | "
            f"{ov['prob_per_sec']:5.2f} prob/s ({ov['speedup_vs_batched_full_cot_b128']:.2f}x vs B=128 FullCoT | "
            f"{ov['full_stack_migration_vs_pytorch_bf16_b1']:.1f}x full-stack vs BF16 B=1) | "
            f"HE+ pass@1={md['humaneval_plus']['pass_at_1']*100:5.2f}%",
            flush=True,
        )
    print(f"  Nested-5CV Server (v11 L=2 Cap240 -> Pristine L=3): {cv_server_fast['nested_5fold_cv_optimal']}", flush=True)
    print(f"  Nested-5CV Server (v11 L=2 Uncap  -> Pristine L=3): {cv_server_uncapped['nested_5fold_cv_optimal']}", flush=True)
    print(f"Saved {OUT_SERVER_PATH}", flush=True)


if __name__ == "__main__":
    main()
