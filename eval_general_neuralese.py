"""Comprehensive 490-problem 7-suite evaluator for General Neuralese (v1, v2_pure, v3_soft).

Measures:
  1. Full 490-problem accuracy, latency (ms), tokens, and throughput (correct/sec) across all 7 suites
  2. Monotonic K-scaling curve (K = 0, 2, 4, 8, 12, 16) on 140 stratified problems (20/suite)
  3. Latent Working-Memory Probe top-1 & top-5 decoding accuracy on held-out intermediate states
  4. WikiText-2 NLL (L=3) zero-forgetting check
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from neuralese_mlx import NeuraleseWrapper, generate_neuralese_mlx, set_loop_passes_mlx
from neuralese_v2_mlx import GeneralNeuraleseV2, generate_neuralese_v2
from train_neuralese_v2 import extract_answer, answers_match, format_prompt_and_suffix

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
SUITE_PATH = Path("data/general_neuralese_suite.json")
WIKI_PATH = Path("data/eval_suite.json")


def eval_full_suite(wrapper, tokenizer, test_dict: dict, K: int, is_v1: bool = False, limit_per: int | None = None) -> dict:
    res = {}
    tot_ok, tot_n, tot_tok, tot_sec, tot_nsec = 0, 0, 0, 0.0, 0.0
    for dname, items in test_dict.items():
        sub = items[:limit_per] if limit_per else items
        ok, d_tok, d_sec, d_nsec = 0, 0, 0.0, 0.0
        by_steps: dict[str, list[int]] = {}
        for it in sub:
            if is_v1:
                p = tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"Solve this math problem and output #### <number>.\n\n{it['question']}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                ) + "<|content_thinking|>"
                p_ids = tokenizer.encode(p, add_special_tokens=False)
                s_ids = tokenizer.encode("<|end_message|><|message_model|><|content_text|>#### ", add_special_tokens=False)
                txt, nt, dt, ndt = generate_neuralese_mlx(wrapper, tokenizer, p_ids, s_ids, K=K, max_new_tokens=10)
                pred = extract_answer("#### " + txt, it["answer_type"])
            else:
                p_ids, s_ids = format_prompt_and_suffix(tokenizer, it["question"])
                txt, nt, dt, ndt = generate_neuralese_v2(wrapper, tokenizer, p_ids, s_ids, K=K, max_new_tokens=10)
                pred = extract_answer("Answer: " + txt, it["answer_type"])

            hit = int(answers_match(pred, it["gold"], it["answer_type"]))
            ok += hit
            d_tok += nt
            d_sec += dt
            d_nsec += ndt
            if "n_steps" in it:
                sk = str(it["n_steps"])
                by_steps.setdefault(sk, [0, 0])
                by_steps[sk][0] += hit
                by_steps[sk][1] += 1

        n = len(sub)
        tot_ok += ok
        tot_n += n
        tot_tok += d_tok
        tot_sec += d_sec
        tot_nsec += d_nsec
        entry = {
            "n": n,
            "correct": ok,
            "accuracy": round(ok / n, 4),
            "avg_tokens": round(d_tok / n, 2),
            "avg_ms": round(1000.0 * d_sec / n, 1),
            "avg_neuralese_ms": round(1000.0 * d_nsec / n, 1),
            "correct_per_sec": round(ok / max(d_sec, 1e-6), 3),
        }
        if by_steps:
            entry["by_n_steps"] = {k: round(v[0] / v[1], 3) for k, v in sorted(by_steps.items())}
        res[dname] = entry
        print(
            f"  [K={K:2d}] {dname:16s}: {100*ok/n:5.1f}% ({ok:2d}/{n:3d}) | "
            f"tok={d_tok/n:4.1f} | {1000*d_sec/n:5.1f}ms (lat={1000*d_nsec/n:5.1f}ms) | {ok/max(d_sec,1e-6):.3f} ok/s",
            flush=True,
        )

    res["_overall"] = {
        "n": tot_n,
        "correct": tot_ok,
        "accuracy": round(tot_ok / tot_n, 4),
        "macro_accuracy": round(sum(res[d]["accuracy"] for d in test_dict) / len(test_dict), 4),
        "avg_tokens": round(tot_tok / tot_n, 2),
        "avg_ms": round(1000.0 * tot_sec / tot_n, 1),
        "avg_neuralese_ms": round(1000.0 * tot_nsec / tot_n, 1),
        "correct_per_sec": round(tot_ok / max(tot_sec, 1e-6), 3),
    }
    print(
        f"  >>> [K={K:2d}] OVERALL: micro={res['_overall']['accuracy']*100:.1f}% "
        f"macro={res['_overall']['macro_accuracy']*100:.1f}% | "
        f"ms={res['_overall']['avg_ms']} | ok/s={res['_overall']['correct_per_sec']}",
        flush=True,
    )
    return res


def eval_wiki_nll(model, tokenizer) -> float:
    passages = [p for p in json.loads(WIKI_PATH.read_text())["ppl_passages"] if p["domain"] == "wiki"]
    set_loop_passes_mlx(model, 3)
    tot_ce, tot_n = 0.0, 0
    for p in passages:
        ids = tokenizer.encode(p["text"], add_special_tokens=False)[:384]
        logits = model(mx.array([ids], dtype=mx.int32))[0, :-1, :].astype(mx.float32)
        labels = mx.array(ids[1:], dtype=mx.int32)
        tot_ce += float(mx.sum(nn.losses.cross_entropy(logits, labels)).item())
        tot_n += len(ids) - 1
    return round(tot_ce / max(tot_n, 1), 4)


def eval_probe_v2(wrapper: GeneralNeuraleseV2, tokenizer, test_dict: dict, K: int = 8) -> dict:
    lm = wrapper.lm
    out = {}
    for dname in ("gsm8k", "multistep", "code_trace", "logic_deduction", "algebra_quant"):
        items = test_dict[dname][:30]
        t1, t5, tot = 0, 0, 0
        for it in items:
            inter = it.get("intermediate_vals", [])
            if not inter:
                continue
            p_ids, _ = format_prompt_and_suffix(tokenizer, it["question"])
            c = wrapper.base_model.make_cache()
            h_cur = lm(None, cache=c, input_embeddings=lm.embed(mx.array([p_ids], dtype=mx.int32)))[:, -1:, :]
            c_cur = None
            states = []
            for k in range(K):
                z_in, c_cur = wrapper.bridge.step(
                    h_cur, c_cur, step_idx=k,
                    logits_fn=wrapper.logits_from_hidden if wrapper.soft_vocab else None,
                    embed_fn=lm.embed if wrapper.soft_vocab else None,
                )
                h_cur = lm(None, cache=c, input_embeddings=z_in)
                states.append(h_cur)
            mx.eval(*states)
            m = len(inter)
            for j, val in enumerate(inter):
                toks = tokenizer.encode(str(val).strip(), add_special_tokens=False)
                if not toks:
                    continue
                target = int(toks[0])
                sk = min(K - 1, round((j + 1) * (K - 1) / max(m, 1)))
                logits = wrapper.logits_from_hidden(wrapper.probe(states[sk][0]))[0]
                top5 = mx.argpartition(-logits, 5)[:5].tolist()
                t1 += int(int(mx.argmax(logits).item()) == target)
                t5 += int(target in top5)
                tot += 1
            del c
            mx.clear_cache()
        out[dname] = {"steps": tot, "top1": round(t1 / max(tot, 1), 4), "top5": round(t5 / max(tot, 1), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["v1", "v2_pure", "v3_soft"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--default-k", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--soft-top-m", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    test_dict = json.loads(SUITE_PATH.read_text())["test"]
    model, tok = load(MODEL_PATH)
    set_loop_passes_mlx(model, 3)
    mx.eval(model.parameters())

    is_v1 = args.variant == "v1"
    if is_v1:
        wrapper = NeuraleseWrapper(model, lora_rank=16, lora_alpha=32.0, layer_start=6, layer_end=24, with_bridge=True, max_k=16, bottleneck=1024)
    else:
        wrapper = GeneralNeuraleseV2(
            model, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0,
            layer_start=0, layer_end=24, train_varloop_gates=True,
            soft_vocab=(args.variant == "v3_soft"), soft_top_m=args.soft_top_m,
            max_k=24, bottleneck=1536,
        )
    wrapper.load_adapter(args.ckpt)

    print(f"\n=== Full 490-problem Eval: {args.variant} (K={args.default_k}) ===", flush=True)
    full = eval_full_suite(wrapper, tok, test_dict, K=args.default_k, is_v1=is_v1)

    print(f"\n=== Monotonic K-Scaling Sweep (140 stratified problems, 20/domain) ===", flush=True)
    k_sweep = {}
    for K in [0, 2, 4, 8, 12, 16]:
        r = eval_full_suite(wrapper, tok, test_dict, K=K, is_v1=is_v1, limit_per=20)
        k_sweep[f"K{K}"] = {
            "macro": r["_overall"]["macro_accuracy"],
            "micro": r["_overall"]["accuracy"],
            "avg_ms": r["_overall"]["avg_ms"],
            "ok_s": r["_overall"]["correct_per_sec"],
            "per_domain": {d: r[d]["accuracy"] for d in test_dict},
        }

    wiki_nll = eval_wiki_nll(model, tok)
    print(f"\nWikiText-2 NLL (L=3, forgetting check): {wiki_nll:.4f}", flush=True)

    probe_res = None if is_v1 else eval_probe_v2(wrapper, tok, test_dict, K=args.default_k)
    if probe_res:
        print(f"Latent Working-Memory Probe (K={args.default_k}): {probe_res}", flush=True)

    payload = {
        "variant": args.variant,
        "ckpt": args.ckpt,
        "default_k": args.default_k,
        "full_490": full,
        "k_sweep_140": k_sweep,
        "wiki_nll_L3": wiki_nll,
        "latent_probe": probe_res,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nSaved evaluation to {args.out}", flush=True)


if __name__ == "__main__":
    main()
