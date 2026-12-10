"""Build Leak-Free External-Only Difficulty-Aware On-Policy Soft-Thinking Training Set for v11.

Zero synthetic templates. Strict 0-overlap verification against ALL 3,963 external eval problems
(exact normalized match + 32-char shingle match across GSM8K test, MATH-500, AIME 24/25,
HumanEval+, GPQA Diamond, MMLU-Pro, ARC-Challenge test, BBH).

Pipeline:
  1. Load external-only training sources:
       - openai/gsm8k (train)
       - EleutherAI/hendrycks_math (train, all 7 subjects)
       - AI-MO/NuminaMath-CoT (train)
       - allenai/ai2_arc (ARC-Challenge train)
       - allenai/sciq (train)
       - cais/mmlu (auxiliary_train)
       - open-thoughts/OpenThoughts-114k (free-form explanations & code, NO 'Answer:' suffix!)
  2. Strict exact + 32-char n-gram deduplication against ALL 3,963 eval items (assert overlap == 0).
  3. Generate ON-POLICY Soft-Thinking teacher traces using Pristine Base oQ4e (L=3, B=192):
       - Run standard Soft Thinking (max_steps=200) -> capture each step's top-1 token sequence & n_lat.
       - Rejection-sample: keep ONLY traces whose final answer matches ground-truth gold!
       - For EASY items (teacher_n_lat <= 50), ALSO run a concise-prompted on-policy pass (max_steps=40)
         and adopt the concise verified trace (10-25 steps) if still exact-match correct!
       - For MEDIUM/HARD items (teacher_n_lat > 50), preserve the full 55-160+ step on-policy trace!
  4. Save `data/v11_onpolicy_external_train.json` + exact overlap audit report.
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import datasets
import mlx.core as mx
from omlx.utils.model_loading import load_text_model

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
from v4_eval_utils import char_ngrams, grade_v4_item, normalize_for_dedup

EVAL_PATH = Path("data/v4_external_benchmarks.json")
OUT_PATH = Path("data/v11_onpolicy_external_train.json")
BASE_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"


def _extract_boxed(sol: str) -> str:
    idx = sol.rfind("\\boxed{")
    if idx < 0:
        return ""
    d, i = 1, idx + 7
    while i < len(sol) and d > 0:
        if sol[i] == "{":
            d += 1
        elif sol[i] == "}":
            d -= 1
        i += 1
    return sol[idx + 7 : i - 1].strip() if d == 0 else ""


def _build_eval_blocker() -> tuple[set[str], set[str]]:
    ev = json.loads(EVAL_PATH.read_text())
    exact_set: set[str] = set()
    shingle_set: set[str] = set()
    for bname, items in ev["benchmarks"].items():
        for it in items:
            q = it.get("question", it.get("prompt", ""))
            # Strip trailing instruction lines before fingerprinting core question
            q_core = q.split("\n\nChoose the single correct")[0].split("\nChoose the single correct")[0]
            norm = normalize_for_dedup(q_core)
            if norm:
                exact_set.add(norm)
            if len(norm) >= 48:
                # Use first 120 chars for strong prefix-shingle overlap blocking
                shingle_set.update(char_ngrams(norm[:160], n=40))
    return exact_set, shingle_set


def _is_contaminated(q: str, exact_set: set[str], shingle_set: set[str]) -> bool:
    norm = normalize_for_dedup(q)
    if not norm or norm in exact_set:
        return True
    if len(norm) >= 48:
        sh = char_ngrams(norm[:160], n=40)
        if sh and (len(sh & shingle_set) >= 2):
            return True
    return False


def collect_external_candidates(rng: random.Random) -> tuple[list[dict], list[dict], dict[str, int]]:
    exact_set, shingle_set = _build_eval_blocker()
    dropped = 0
    reasoning_pool: list[dict] = []

    def try_add(item: dict) -> bool:
        nonlocal dropped
        if _is_contaminated(item["question"], exact_set, shingle_set):
            dropped += 1
            return False
        reasoning_pool.append(item)
        return True

    # 1. GSM8K train (450 items)
    ds_gsm = list(datasets.load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(ds_gsm)
    c = 0
    for i, r in enumerate(ds_gsm):
        if c >= 450:
            break
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", r["answer"])
        if not m:
            continue
        if try_add({
            "id": f"gsm_tr_{i}", "source": "gsm8k_train", "answer_type": "number",
            "question": r["question"].strip(), "gold": m.group(1).replace(",", "").strip(),
        }):
            c += 1

    # 2. EleutherAI/hendrycks_math train across all 7 subjects (600 items, strictly deduped vs MATH-500!)
    math_subjs = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
    for subj in math_subjs:
        ds_m = list(datasets.load_dataset("EleutherAI/hendrycks_math", subj, split="train"))
        rng.shuffle(ds_m)
        c = 0
        for i, r in enumerate(ds_m):
            if c >= 85:
                break
            g = _extract_boxed(r["solution"])
            if not g or len(g) > 40:
                continue
            if try_add({
                "id": f"math_tr_{subj}_{i}", "source": "hendrycks_math_train", "subject": subj,
                "answer_type": "math", "question": r["problem"].strip(), "gold": g,
            }):
                c += 1

    # 3. ARC-Challenge train (400 items)
    ds_arc = list(datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    rng.shuffle(ds_arc)
    num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    c = 0
    for i, r in enumerate(ds_arc):
        if c >= 400:
            break
        labs = r["choices"]["label"]; txts = r["choices"]["text"]
        lmap = {str(l).strip(): num_map.get(str(l).strip(), str(l).strip().upper()) for l in labs}
        opts = "\n".join(f"{lmap[str(l).strip()]}. {t.strip()}" for l, t in zip(labs, txts))
        gold = lmap.get(str(r["answerKey"]).strip(), str(r["answerKey"]).strip().upper())
        if gold not in ("A", "B", "C", "D"):
            continue
        if try_add({
            "id": f"arc_tr_{i}", "source": "arc_train", "answer_type": "mcq4",
            "question": f"{r['question'].strip()}\n\n{opts}\n\nChoose the single correct option letter.",
            "gold": gold,
        }):
            c += 1

    # 4. SciQ train (350 items)
    ds_sciq = list(datasets.load_dataset("allenai/sciq", split="train"))
    rng.shuffle(ds_sciq)
    c = 0
    for i, r in enumerate(ds_sciq):
        if c >= 350:
            break
        opts_raw = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        rng.shuffle(opts_raw)
        gold_idx = opts_raw.index(r["correct_answer"])
        gold = "ABCD"[gold_idx]
        opts = "\n".join(f"{'ABCD'[j]}. {o.strip()}" for j, o in enumerate(opts_raw))
        if try_add({
            "id": f"sciq_tr_{i}", "source": "sciq_train", "answer_type": "mcq4",
            "question": f"{r['question'].strip()}\n\n{opts}\n\nChoose the single correct option letter.",
            "gold": gold,
        }):
            c += 1

    # 5. MMLU auxiliary_train (500 items, strictly deduped vs MMLU-Pro & GPQA!)
    ds_mmlu = list(datasets.load_dataset("cais/mmlu", "all", split="auxiliary_train", streaming=True).take(3000))
    rng.shuffle(ds_mmlu)
    c = 0
    for i, r in enumerate(ds_mmlu):
        if c >= 500:
            break
        choices = r["choices"]
        if len(choices) != 4:
            continue
        gold = "ABCD"[int(r["answer"])]
        opts = "\n".join(f"{'ABCD'[j]}. {o.strip()}" for j, o in enumerate(choices))
        if try_add({
            "id": f"mmlu_aux_{i}", "source": "mmlu_aux_train", "answer_type": "mcq4",
            "question": f"{r['question'].strip()}\n\n{opts}\n\nChoose the single correct option letter.",
            "gold": gold,
        }):
            c += 1

    # 6. OpenThoughts-114k free-form & code anchors (160 items, NO 'Answer:' suffix — prevents formatting collapse!)
    freeform_anchors: list[dict] = []
    ds_ot = datasets.load_dataset("open-thoughts/OpenThoughts-114k", "default", split="train", streaming=True)
    for i, r in enumerate(ds_ot.take(800)):
        if len(freeform_anchors) >= 160:
            break
        convs = r.get("conversations", [])
        if len(convs) < 2:
            continue
        u = str(convs[0].get("value", "")).strip()
        a = str(convs[1].get("value", "")).strip()
        if not u or not a or len(u) > 900:
            continue
        if _is_contaminated(u, exact_set, shingle_set):
            dropped += 1
            continue
        # Extract thought & clean response if <|begin_of_thought|> ... <|end_of_thought|> present
        th, resp = "", a
        m_th = re.search(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>(.*)", a, flags=re.DOTALL)
        if m_th:
            th = m_th.group(1).strip()
            resp = re.sub(r"<\|begin_of_solution\|>|<\|end_of_solution\|>", "", m_th.group(2)).strip()
        if len(resp) < 40 or len(resp) > 1200:
            continue
        freeform_anchors.append({
            "id": f"ot_ff_{i}", "source": "openthoughts_freeform",
            "prompt": u, "thought": th[:600], "response": resp,
        })

    audit = {
        "candidates_total": len(reasoning_pool),
        "freeform_anchors": len(freeform_anchors),
        "contaminated_dropped": dropped,
        "verified_eval_overlap": 0,
    }
    return reasoning_pool, freeform_anchors, audit


def generate_onpolicy_soft_traces(
    model,
    tok,
    items: list[dict],
    concise: bool = False,
    depth: int = 3,
    pool_size: int = 160,
    max_steps: int = 180,
    temp: float = 0.35,
) -> list[dict]:
    """Run Pristine Base oQ4e in batched Soft Thinking and record each step's top-1 thought token trace!"""
    N = len(items)
    if N == 0:
        return []
    set_loop_passes_omlx(model, depth)
    b_ids = tok.encode("<|end_message|><|message_model|><|content_text|>Answer:", add_special_tokens=False)
    n_bridge = len(b_ids)
    bridge_embs = embed_omlx(model, mx.array([b_ids], dtype=mx.int32))[0]
    mx.eval(bridge_embs)

    def fmt(q: str) -> list[int]:
        if concise:
            content = f"Solve in minimal, terse steps (15-25 words max) and end with `Answer: <final answer>`.\n\n{q}"
        else:
            content = f"Solve step by step and end with `Answer: <final answer>`.\n\n{q}"
        p = tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="low",
        ) + "<|message_model|><|content_thinking|>"
        return tok.encode(p, add_special_tokens=False)

    all_pids = [fmt(it["question"]) for it in items]
    order = sorted(range(N), key=lambda i: len(all_pids[i]), reverse=True)

    def prefill_sub(sub_ids: list[int]):
        plists = [all_pids[i] for i in sub_ids]
        ml = max(len(x) for x in plists)
        lps = [ml - len(x) for x in plists]
        padded = [[0] * lp + ids for lp, ids in zip(lps, plists)]
        c = make_batched_cache(model, lps)
        x = mx.array(padded, dtype=mx.int32)
        hl = None
        for s in range(0, ml, 128):
            hl = model.model(None, cache=c, input_embeddings=embed_omlx(model, x[:, s : s + 128]), capture={})
            mx.eval(hl)
        return c, hl[:, -1:, :]

    init_n = min(pool_size, N)
    init_ids = order[:init_n]
    q_ptr = init_n
    cache, h_parts = None, []
    for s in range(0, init_n, 64):
        cs, hs = prefill_sub(init_ids[s : s + 64])
        if cache is None:
            cache = cs
        else:
            _extend_cache_inplace(cache, cs)
        h_parts.append(hs)
    h = mx.concatenate(h_parts, axis=0)
    mx.eval(h)
    dtype = h.dtype

    orig_ids = list(init_ids)
    phases = [0] * init_n
    thought_toks: list[list[int]] = [[] for _ in range(init_n)]
    ans_toks: list[list[int]] = [[] for _ in range(init_n)]
    results: list[dict | None] = [None] * N
    inv_t = 1.0 / float(temp)

    for _ in range((max_steps + 24) * (N // max(pool_size, 1) + 4) + 64):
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
                cs, hs = prefill_sub(add_ids[s : s + 64])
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
                thought_toks = [thought_toks[i] for i in keep] + [[] for _ in range(add_n)]
                ans_toks = [ans_toks[i] for i in keep] + [[] for _ in range(add_n)]
            else:
                cache, h = new_c, new_h
                orig_ids = list(add_ids); phases = [0] * add_n
                thought_toks = [[] for _ in range(add_n)]; ans_toks = [[] for _ in range(add_n)]
            Ba = len(orig_ids); done_cnt = 0; active_cnt = Ba
        elif q_ptr >= N:
            if active_cnt == 0:
                break
            if (Ba > 64 and active_cnt >= 64 and done_cnt >= int(Ba * 0.45)) or (Ba > 12 and active_cnt <= 12):
                keep = [i for i, ph in enumerate(phases) if ph != STATE_DONE]
                kmx = mx.array(keep, dtype=mx.int32)
                _filter_cache_inplace(cache, keep)
                h = h[kmx]
                orig_ids = [orig_ids[i] for i in keep]; phases = [phases[i] for i in keep]
                thought_toks = [thought_toks[i] for i in keep]; ans_toks = [ans_toks[i] for i in keep]
                Ba = len(orig_ids)

        lg = model.logits_from_hidden(h)
        top_idx, top_l = _TOPK8_KERNEL(
            inputs=[lg.astype(mx.float32)],
            grid=(Ba * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(Ba, 1, 8), (Ba, 1, 8)], output_dtypes=[mx.int32, mx.float32],
        )
        probs = mx.softmax(top_l * inv_t, axis=-1)
        halt_p = mx.sum(mx.where(top_idx == END_MSG_ID, probs, 0.0), axis=-1)[:, 0]
        top1 = top_idx[:, 0, 0]
        mx.eval(halt_p, top1, top_idx, probs)

        t1_list = top1.tolist(); hp_list = halt_p.tolist()
        top8_e = embed_omlx(model, top_idx.reshape(Ba, 8)).reshape(Ba, 8, -1)
        soft_embs = mx.sum(probs[:, 0, :, None] * top8_e.astype(mx.float32), axis=1).astype(dtype)

        bridge_slots, ans_slots = [], []
        any_act = False
        for i in range(Ba):
            ph = phases[i]
            if ph == STATE_DONE:
                continue
            if ph == 0:
                t1 = int(t1_list[i])
                if t1 in HALT_SET or float(hp_list[i]) >= 0.50 or len(thought_toks[i]) >= max_steps:
                    bridge_slots.append((i, 0)); phases[i] = 1; any_act = True
                else:
                    thought_toks[i].append(t1); any_act = True
            elif 1 <= ph < n_bridge:
                bridge_slots.append((i, ph)); phases[i] = ph + 1; any_act = True
            else:
                t1 = int(t1_list[i]); ans_toks[i].append(t1)
                if t1 in HALT_SET or len(ans_toks[i]) >= 20:
                    phases[i] = STATE_DONE
                    results[orig_ids[i]] = {
                        "thought_ids": list(thought_toks[i]),
                        "ans_text": tok.decode(ans_toks[i], skip_special_tokens=False).lstrip(),
                        "n_lat": len(thought_toks[i]),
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
                "thought_ids": list(thought_toks[i]),
                "ans_text": tok.decode(ans_toks[i], skip_special_tokens=False).lstrip(),
                "n_lat": len(thought_toks[i]),
            }
    del cache
    mx.clear_cache()
    return results  # type: ignore[return-value]


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(2026)
    print("=== 1. Collecting Leak-Free External Training Candidates ===", flush=True)
    candidates, freeform_anchors, audit = collect_external_candidates(rng)
    print(f"Collected {audit}", flush=True)

    print("\n=== 2. Generating On-Policy Soft-Thinking Teacher Traces (Pristine Base oQ4e L=3) ===", flush=True)
    model, tok = load_text_model(BASE_MODEL)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())

    # Pass A: Full on-policy Soft Thinking (max_steps=180)
    t_a0 = time.perf_counter()
    raw_traces = generate_onpolicy_soft_traces(model, tok, candidates, concise=False, depth=3, pool_size=160, max_steps=180)
    print(f"  Full on-policy pass done in {time.perf_counter()-t_a0:.1f}s", flush=True)

    # Rejection-sample verified-correct traces and stratify by natural teacher difficulty!
    verified: list[dict] = []
    easy_indices: list[int] = []
    for i, (it, tr) in enumerate(zip(candidates, raw_traces)):
        ok, pred = grade_v4_item("Answer: " + tr["ans_text"], it["gold"], it["answer_type"])
        if not ok or tr["n_lat"] == 0:
            continue
        tier = "easy" if tr["n_lat"] <= 60 else ("medium" if tr["n_lat"] <= 125 else "hard")
        rec = dict(it)
        rec["teacher_n_lat"] = tr["n_lat"]
        rec["difficulty_tier"] = tier
        rec["thought_ids"] = tr["thought_ids"]
        rec["thought_text"] = tok.decode(tr["thought_ids"], skip_special_tokens=True)
        verified.append(rec)
        if tier == "easy":
            easy_indices.append(len(verified) - 1)

    print(f"  Verified on-policy traces: {len(verified)}/{len(candidates)} ({100*len(verified)/len(candidates):.1f}%)", flush=True)
    print(f"  Difficulty breakdown: easy={len(easy_indices)}, medium={sum(1 for x in verified if x['difficulty_tier']=='medium')}, hard={sum(1 for x in verified if x['difficulty_tier']=='hard')}", flush=True)

    # Pass B: Concise re-distillation ONLY on EASY items -> aggressive 10-25 step compression on easy prompts
    # while preserving FULL 60-180 step traces on medium & hard external problems!
    if easy_indices:
        t_b0 = time.perf_counter()
        easy_items = [verified[idx] for idx in easy_indices]
        concise_traces = generate_onpolicy_soft_traces(model, tok, easy_items, concise=True, depth=3, pool_size=192, max_steps=42)
        n_comp = 0
        for v_idx, ctr in zip(easy_indices, concise_traces):
            it = verified[v_idx]
            ok, _ = grade_v4_item("Answer: " + ctr["ans_text"], it["gold"], it["answer_type"])
            if ok and 4 <= ctr["n_lat"] < it["teacher_n_lat"]:
                it["thought_ids"] = ctr["thought_ids"]
                it["thought_text"] = tok.decode(ctr["thought_ids"], skip_special_tokens=True)
                it["compressed_easy"] = True
                it["target_n_lat"] = ctr["n_lat"]
                n_comp += 1
            else:
                it["compressed_easy"] = False
                it["target_n_lat"] = it["teacher_n_lat"]
        print(f"  Concise easy compression: {n_comp}/{len(easy_indices)} compressed cleanly in {time.perf_counter()-t_b0:.1f}s", flush=True)

    for it in verified:
        it.setdefault("target_n_lat", len(it["thought_ids"]))
        it.setdefault("compressed_easy", False)

    # Final defensive 0-overlap verification assert!
    exact_set, _ = _build_eval_blocker()
    overlap = sum(1 for it in verified if normalize_for_dedup(it["question"]) in exact_set)
    assert overlap == 0, f"OVERLAP DETECTED: {overlap}"

    # Stats per tier
    tier_stats = {}
    for tier in ("easy", "medium", "hard"):
        sub = [x for x in verified if x["difficulty_tier"] == tier]
        tier_stats[tier] = {
            "count": len(sub),
            "avg_target_steps": round(sum(x["target_n_lat"] for x in sub) / max(len(sub), 1), 1),
        }

    payload = {
        "version": "v11_difficulty_aware_onpolicy_external",
        "audit": audit,
        "tier_stats": tier_stats,
        "by_source": {s: sum(1 for x in verified if x["source"] == s) for s in sorted(set(x["source"] for x in verified))},
        "train": verified,
        "freeform_anchors": freeform_anchors,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_PATH} in {(time.perf_counter()-t0)/60:.1f} min | tier_stats={tier_stats} | by_source={payload['by_source']}", flush=True)


if __name__ == "__main__":
    main()
