"""Full 490-problem 7-suite + Monotonic Budget-Scaling + Batched Throughput benchmark for v4 Adaptive Continuous Concept-Space Neuralese on M5 Max oQ4e NAX!"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from omlx.utils.model_loading import load_text_model

from train_neuralese_v2 import answers_match, extract_answer

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-oQ4e"
SUITE_PATH = Path("data/general_neuralese_suite.json")
WIKI_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("results/eval_v4_neuralese_oq4e_490.json")


def set_loop_passes_omlx(model, L: int):
    model.args.text.loop_config["num_passes"] = int(L)
    model.model.args.loop_config["num_passes"] = int(L)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def embed_omlx(model, ids: mx.array) -> mx.array:
    return model.model.embed_norm(model.model.embed(ids))


def generate_v4_oq4e(
    model,
    tokenizer,
    question: str,
    max_thought_steps: int = 48,
    top_m: int = 16,
    temp: float = 0.45,
    halt_prob_thresh: float = 0.50,
    max_answer_tokens: int = 10,
) -> tuple[str, int, int, float, float]:
    """Run Adaptive Continuous Concept-Space Neuralese natively on M5 Max oQ4e NAX Metal 4!

    Zero discrete text tokens during thinking: feeds continuous Top-M probability-weighted
    concept vectors z_k = sum p_i * embed(i) directly into input_embeddings until self-halt.
    """
    eos_id = int(getattr(model.args, "eos_token_id", 200006))
    eos_set = {eos_id, 200006, 200007}

    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Solve efficiently and output the exact answer.\n\n{question}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    p_ids = tokenizer.encode(p, add_special_tokens=False)
    b_ids = tokenizer.encode("<|end_message|><|message_model|><|content_text|>Answer: ", add_special_tokens=False)

    t0 = time.perf_counter()
    cache = model.make_cache()
    h_cur = model.model(None, cache=cache, input_embeddings=embed_omlx(model, mx.array([p_ids], dtype=mx.int32)), capture={})[:, -1:, :]
    mx.eval(h_cur)

    t_n0 = time.perf_counter()
    n_lat = 0
    for k in range(max_thought_steps):
        logits = model.logits_from_hidden(h_cur).astype(mx.float32)  # (1, 1, V)
        top_idx = mx.argpartition(-logits, top_m, axis=-1)[..., :top_m]
        top_l = mx.take_along_axis(logits, top_idx, axis=-1)
        probs = mx.softmax(top_l / temp, axis=-1)
        eos_p = mx.sum(mx.where(top_idx == eos_id, probs, 0.0))
        top1_tok = mx.argmax(logits[0, 0])
        mx.eval(eos_p, top1_tok, top_idx, probs)
        if int(top1_tok.item()) in eos_set or float(eos_p.item()) >= halt_prob_thresh:
            break
        embs = embed_omlx(model, top_idx.reshape(1, top_m)).reshape(1, 1, top_m, -1).astype(mx.float32)
        z_k = mx.sum(probs[..., None] * embs, axis=-2).astype(h_cur.dtype)
        h_cur = model.model(None, cache=cache, input_embeddings=z_k, capture={})
        n_lat += 1
    mx.eval(h_cur)
    neuralese_sec = time.perf_counter() - t_n0

    h_b = model.model(None, cache=cache, input_embeddings=embed_omlx(model, mx.array([b_ids], dtype=mx.int32)), capture={})
    logits = model.logits_from_hidden(h_b[:, -1:, :])
    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    gen = [int(tok.item())]
    if gen[-1] not in eos_set:
        for _ in range(max_answer_tokens - 1):
            h_d = model.model(None, cache=cache, input_embeddings=embed_omlx(model, tok), capture={})
            logits = model.logits_from_hidden(h_d[:, -1:, :])
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            v = int(tok.item())
            gen.append(v)
            if v in eos_set:
                break

    total_sec = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return tokenizer.decode(gen, skip_special_tokens=False), n_lat, len(gen), total_sec, neuralese_sec


def eval_suite(model, tok, test_dict: dict, max_steps: int = 64, limit_per: int | None = None) -> dict:
    res = {}
    tot_ok, tot_n, tot_lat, tot_ans, tot_sec, tot_nsec = 0, 0, 0, 0, 0.0, 0.0
    for dname, items in test_dict.items():
        sub = items[:limit_per] if limit_per else items
        ok, d_lat, d_ans, d_sec, d_nsec = 0, 0, 0, 0.0, 0.0
        by_steps: dict[str, list[int]] = {}
        for it in sub:
            txt, n_lat, n_ans, dt, ndt = generate_v4_oq4e(model, tok, it["question"], max_thought_steps=max_steps)
            pred = extract_answer("Answer: " + txt, it["answer_type"])
            hit = int(answers_match(pred, it["gold"], it["answer_type"]))
            ok += hit
            d_lat += n_lat
            d_ans += n_ans
            d_sec += dt
            d_nsec += ndt
            if "n_steps" in it:
                sk = str(it["n_steps"])
                by_steps.setdefault(sk, [0, 0])
                by_steps[sk][0] += hit
                by_steps[sk][1] += 1

        n = len(sub)
        tot_ok += ok; tot_n += n; tot_lat += d_lat; tot_ans += d_ans; tot_sec += d_sec; tot_nsec += d_nsec
        entry = {
            "n": n, "correct": ok, "accuracy": round(ok / n, 4),
            "avg_neuralese_steps": round(d_lat / n, 1),
            "avg_answer_tokens": round(d_ans / n, 2),
            "avg_ms": round(1000.0 * d_sec / n, 1),
            "avg_neuralese_ms": round(1000.0 * d_nsec / n, 1),
            "correct_per_sec": round(ok / max(d_sec, 1e-6), 3),
        }
        if by_steps:
            entry["by_n_steps"] = {k: round(v[0] / v[1], 3) for k, v in sorted(by_steps.items())}
        res[dname] = entry
        print(
            f"  [oQ4e v4 K<={max_steps:2d}] {dname:16s}: {100*ok/n:5.1f}% ({ok:2d}/{n:3d}) | "
            f"lat={d_lat/n:4.1f} + ans={d_ans/n:3.1f} tok | {1000*d_sec/n:5.1f}ms | {ok/max(d_sec,1e-6):.3f} ok/s",
            flush=True,
        )

    res["_overall"] = {
        "n": tot_n, "correct": tot_ok,
        "accuracy": round(tot_ok / tot_n, 4),
        "macro_accuracy": round(sum(res[d]["accuracy"] for d in test_dict) / len(test_dict), 4),
        "avg_neuralese_steps": round(tot_lat / tot_n, 1),
        "avg_answer_tokens": round(tot_ans / tot_n, 2),
        "avg_ms": round(1000.0 * tot_sec / tot_n, 1),
        "correct_per_sec": round(tot_ok / max(tot_sec, 1e-6), 3),
    }
    print(
        f"  >>> [oQ4e v4 K<={max_steps:2d}] OVERALL: micro={res['_overall']['accuracy']*100:.1f}% "
        f"macro={res['_overall']['macro_accuracy']*100:.1f}% | lat={res['_overall']['avg_neuralese_steps']} | "
        f"ms={res['_overall']['avg_ms']} | ok/s={res['_overall']['correct_per_sec']}",
        flush=True,
    )
    return res


def bench_batched_neuralese(model, tok, test_dict: dict, top_m: int = 16, temp: float = 0.45, K: int = 20) -> dict:
    """Measure diverse-prompt batched Continuous Neuralese throughput on M5 Max oQ4e NAX (B=1, 8, 16, 32, 64, 128)."""
    all_qs = [it["question"] for items in test_dict.values() for it in items]
    res = {}
    print(f"\n=== Diverse-Prompt Batched Continuous Neuralese (K={K} latent steps + 2 ans tok, oQ4e NAX L=3) ===", flush=True)
    for B in [1, 8, 16, 32, 64, 128]:
        prompts = []
        seq_len = 56
        for i in range(B):
            q = all_qs[i % len(all_qs)]
            ids = tok.encode(f"Solve efficiently: {q}", add_special_tokens=False)
            ids = (ids * ((seq_len // max(len(ids), 1)) + 2))[:seq_len]
            prompts.append(ids)
        x = mx.array(prompts, dtype=mx.int32)
        c = model.make_cache()
        h = model.model(None, cache=c, input_embeddings=embed_omlx(model, x), capture={})[:, -1:, :]
        mx.eval(h)

        # Warmup 2 steps
        for _ in range(2):
            logits = model.logits_from_hidden(h).astype(mx.float32)
            ti = mx.argpartition(-logits, top_m, axis=-1)[..., :top_m]
            tl = mx.take_along_axis(logits, ti, axis=-1)
            pr = mx.softmax(tl / temp, axis=-1)
            em = embed_omlx(model, ti.reshape(B, top_m)).reshape(B, 1, top_m, -1).astype(mx.float32)
            z = mx.sum(pr[..., None] * em, axis=-2).astype(h.dtype)
            h = model.model(None, cache=c, input_embeddings=z, capture={})
            mx.eval(h)

        # Timed K continuous Neuralese steps + 2 answer tokens across B distinct problems
        t0 = time.perf_counter()
        for _ in range(K):
            logits = model.logits_from_hidden(h).astype(mx.float32)
            ti = mx.argpartition(-logits, top_m, axis=-1)[..., :top_m]
            tl = mx.take_along_axis(logits, ti, axis=-1)
            pr = mx.softmax(tl / temp, axis=-1)
            em = embed_omlx(model, ti.reshape(B, top_m)).reshape(B, 1, top_m, -1).astype(mx.float32)
            z = mx.sum(pr[..., None] * em, axis=-2).astype(h.dtype)
            h = model.model(None, cache=c, input_embeddings=z, capture={})
            mx.eval(h)
        # 2 answer tokens
        for _ in range(2):
            logits = model.logits_from_hidden(h)
            tk = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            h = model.model(None, cache=c, input_embeddings=embed_omlx(model, tk), capture={})
            mx.eval(h)
        dt = time.perf_counter() - t0
        steps_s = (B * (K + 2)) / dt
        probs_s = B / dt
        res[f"B{B}"] = {
            "sec": round(dt, 3),
            "latent_steps_per_sec": round(steps_s, 1),
            "problems_per_sec": round(probs_s, 2),
            "speedup_vs_full_cot_oq4e": round(probs_s / 0.273, 1),  # full_cot avg 3.666s -> 0.273 prob/s
        }
        print(
            f"  B={B:3d}: {steps_s:7.1f} neuralese-steps/s | {probs_s:6.2f} problems/s "
            f"| {probs_s/0.273:6.1f}x vs Full CoT oQ4e",
            flush=True,
        )
        del c
        mx.clear_cache()
    return res


def eval_wiki_nll_omlx(model, tok) -> float:
    passages = [p for p in json.loads(WIKI_PATH.read_text())["ppl_passages"] if p["domain"] == "wiki"]
    set_loop_passes_omlx(model, 3)
    tot_ce, tot_n = 0.0, 0
    for p in passages:
        ids = tok.encode(p["text"], add_special_tokens=False)[:384]
        logits = model(mx.array([ids], dtype=mx.int32))[0, :-1, :].astype(mx.float32)
        labels = mx.array(ids[1:], dtype=mx.int32)
        tot_ce += float(mx.sum(nn.losses.cross_entropy(logits, labels)).item())
        tot_n += len(ids) - 1
    return round(tot_ce / max(tot_n, 1), 4)


def main():
    test_dict = json.loads(SUITE_PATH.read_text())["test"]
    t0 = time.perf_counter()
    model, tok = load_text_model(MODEL_PATH)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded {MODEL_PATH} in {load_sec:.2f}s | active={active_gb:.2f} GB", flush=True)
    _ = generate_v4_oq4e(model, tok, "What is 2 + 2?", max_thought_steps=8)

    # 1. Full 490 zero-overlap held-out problems (max_thought_steps=64)
    print("\n=== 1. Full 490-Problem Zero-Overlap Benchmark (oQ4e NAX v4 Adaptive Neuralese) ===", flush=True)
    full_490 = eval_suite(model, tok, test_dict, max_steps=64)

    # 2. Monotonic Compute-Budget Scaling Curve (max_thought_steps = 0, 4, 8, 16, 32, 64 on 140 problems)
    print("\n=== 2. Monotonic Neuralese Compute-Budget Scaling (140 stratified problems) ===", flush=True)
    k_scaling = {}
    for kmax in [0, 4, 8, 16, 32, 64]:
        r = eval_suite(model, tok, test_dict, max_steps=kmax, limit_per=20)
        k_scaling[f"Kmax_{kmax}"] = {
            "macro": r["_overall"]["macro_accuracy"],
            "micro": r["_overall"]["accuracy"],
            "avg_steps": r["_overall"]["avg_neuralese_steps"],
            "avg_ms": r["_overall"]["avg_ms"],
            "ok_s": r["_overall"]["correct_per_sec"],
            "per_domain": {d: r[d]["accuracy"] for d in test_dict},
        }

    # 3. Diverse-Prompt Batched Continuous Neuralese scaling (B=1..128)
    batched = bench_batched_neuralese(model, tok, test_dict, top_m=16, temp=0.45, K=20)

    # 4. Zero-forgetting WikiText-2 NLL
    wiki_nll = eval_wiki_nll_omlx(model, tok)
    print(f"\nWikiText-2 NLL (L=3, forgetting check): {wiki_nll:.4f}", flush=True)

    payload = {
        "model_path": MODEL_PATH,
        "load_sec": round(load_sec, 3),
        "active_mem_gb": round(active_gb, 3),
        "full_490": full_490,
        "budget_scaling_140": k_scaling,
        "batched_neuralese": batched,
        "wiki_nll_L3": wiki_nll,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete v4 oQ4e NAX Neuralese report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
