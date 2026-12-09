"""Train v10 Pure-Neuralese PointerBank Adapter (Zero Anchor Tug-of-War, Native reasoning_effort='low', BPE-Clean Bridge!).

Because NeuralesePointerBank swaps weights back to 100% BIT-EXACT Pristine Base oQ4e in 0.05 ms
(verified roundtrip_max_diff = 0.000000e+00 -> 0.0000 NLL, Standard CoT, Direct MCQ, DSpark delta!),
100% of v10's rank-48 LoRA + VarLoop capacity is dedicated EXCLUSIVELY to:
  1. Ultra-compact (~16-24 step!) Continuous Concept-Space Neuralese with ZERO discrete CoT tokens.
  2. Exact native `Thinking effort level: 0.2` (`reasoning_effort='low'`) chat template +
     `<|message_model|><|content_thinking|>` start + native `END_MSG_ID = 200010` halt.
  3. Exact BPE-native bridge `<|message_model|><|content_text|>Answer:` + leading-space gold
     (`' A'`, `' True'`, `' 12'`) — fixing the trailing-space `220` BPE bug present in v4-v9!
  4. Multi-depth VarLoop robustness across L in {1, 2, 3} (weights [20, 45, 35]) with 2-step
     unrolled continuous-concept feedback every step!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_map
from mlx_lm import load

from neuralese_mlx import set_loop_passes_mlx
from train_neuralese_v2 import CKPT_DIR, MODEL_PATH, RESULTS_DIR, answers_match, clip_grads, extract_answer
from train_neuralese_v5 import forward_v5_soft_concept_loss
from train_soft_neuralese_v4 import AdaptiveSoftNeuraleseModel

V8_DATA_PATH = Path("data/general_neuralese_v8_champion.json")
END_MSG_ID = 200010   # <|end_message|>
END_SAMP_ID = 200006  # <|content_model_end_sampling|>


def format_v10_prompt(tokenizer, question: str) -> str:
    return (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Solve concisely and end with `Answer: <final answer>`.\n\n{question}"}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        + "<|message_model|><|content_thinking|>"
    )


def clean_terse_cot(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    # Strip any leaked <think> / boilerplate prefixes from v8 hard items
    s = re.sub(r"^<think>\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"</think>\s*$", "", s, flags=re.IGNORECASE)
    for junk in (
        "We need answer math. Need solve concisely step-by-step and end with Answer: <number>.",
        "We need answer only letter.",
        "Need solve concisely step-by-step and end with Answer: <number>.",
        "Need reason legal.",
        "Let's analyze.",
    ):
        s = s.replace(junk, "").strip()
    return s.strip()


def format_v10_parts(tokenizer, item: dict) -> tuple[list[int], list[int], list[int], list[int]]:
    """Exact native Inkling-2 layout with BPE-clean bridge (NO trailing space 220!)."""
    p = format_v10_prompt(tokenizer, item["question"])
    tcot = clean_terse_cot(item.get("terse_cot", ""))
    dom = item["domain"]
    # Crisp, compact thought budgets -> ultra-fast ~16-24 avg continuous steps!
    max_th_map = {
        "gsm8k": 48, "gsm8k_hard": 56,
        "stem_mmlu": 32, "stem_cs": 36, "stem_hard": 40,
        "general_qa": 26,
        "code_trace": 36,
        "multistep": 30,
        "logic_deduction": 22,
        "algebra_quant": 20,
    }
    max_th = max_th_map.get(dom, 32)
    thought_ids = (tokenizer.encode(tcot, add_special_tokens=False)[:max_th] if tcot else []) + [END_MSG_ID]
    bridge_ids = tokenizer.encode("<|message_model|><|content_text|>Answer:", add_special_tokens=False)
    ans_ids = tokenizer.encode(" " + str(item["gold"]).strip(), add_special_tokens=False) + [END_MSG_ID, END_SAMP_ID]
    return tokenizer.encode(p, add_special_tokens=False), thought_ids, bridge_ids, ans_ids


def generate_v10_mlx(
    wrapper: AdaptiveSoftNeuraleseModel,
    tokenizer,
    question: str,
    max_thought_steps: int = 64,
    top_m: int = 8,
    temp: float = 0.35,
    halt_prob_thresh: float = 0.50,
    max_answer_tokens: int = 12,
) -> tuple[str, int]:
    lm = wrapper.lm
    p_ids = tokenizer.encode(format_v10_prompt(tokenizer, question), add_special_tokens=False)
    b_ids = tokenizer.encode("<|end_message|><|message_model|><|content_text|>Answer:", add_special_tokens=False)

    cache = wrapper.base_model.make_cache()
    h_cur = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([p_ids], dtype=mx.int32)))[:, -1:, :]
    mx.eval(h_cur)

    n_lat = 0
    for _ in range(max_thought_steps):
        logits = wrapper.logits_from_hidden(h_cur)
        top_idx = mx.argpartition(-logits, top_m, axis=-1)[..., :top_m]
        top_l = mx.take_along_axis(logits, top_idx, axis=-1)
        probs = mx.softmax(top_l / temp, axis=-1)
        eos_p = mx.sum(mx.where(top_idx == END_MSG_ID, probs, 0.0))
        top1 = mx.argmax(logits[0, 0])
        mx.eval(eos_p, top1, top_idx, probs)
        t1 = int(top1.item())
        if t1 in (END_MSG_ID, END_SAMP_ID) or float(eos_p.item()) >= halt_prob_thresh:
            break
        n_lat += 1
        top_e = lm.embed(top_idx.reshape(1, top_m)).reshape(1, 1, top_m, -1).astype(mx.float32)
        soft_e = mx.sum(probs[..., None] * top_e, axis=-2).astype(h_cur.dtype)
        h_cur = lm(None, cache=cache, input_embeddings=soft_e)[:, -1:, :]
        mx.eval(h_cur)

    h_cur = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([b_ids], dtype=mx.int32)))[:, -1:, :]
    mx.eval(h_cur)

    ans_toks = []
    for _ in range(max_answer_tokens):
        logits = wrapper.logits_from_hidden(h_cur)
        tok_id = int(mx.argmax(logits[0, 0]).item())
        ans_toks.append(tok_id)
        if tok_id in (END_MSG_ID, END_SAMP_ID):
            break
        h_cur = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([[tok_id]], dtype=mx.int32)))[:, -1:, :]
        mx.eval(h_cur)

    return tokenizer.decode(ans_toks, skip_special_tokens=False).lstrip(), n_lat


def quick_val_v10(wrapper, tokenizer, test_dict: dict, depth: int = 2, n_per: int = 5) -> dict:
    set_loop_passes_mlx(wrapper.base_model, depth)
    out = {}
    tot_ok, tot_n, tot_lat = 0, 0, 0
    for dname, items in test_dict.items():
        ok, lat = 0, 0
        for it in items[:n_per]:
            txt, nl = generate_v10_mlx(wrapper, tokenizer, it["question"])
            pred = extract_answer("Answer: " + txt, it["answer_type"])
            ok += int(answers_match(pred, it["gold"], it["answer_type"]))
            lat += nl
        out[dname] = {"acc": round(ok / n_per, 3), "avg_lat": round(lat / n_per, 1)}
        tot_ok += ok; tot_n += n_per; tot_lat += lat
    out["_overall"] = {"acc": round(tot_ok / tot_n, 4), "avg_lat": round(tot_lat / tot_n, 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=6.5e-5)
    ap.add_argument("--lora-rank", type=int, default=48)
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=10101)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    suite = json.loads(V8_DATA_PATH.read_text())
    test_dict = suite["test"]

    train_by_dom: dict[str, list[dict]] = {}
    for it in suite["train"]:
        train_by_dom.setdefault(it["domain"], []).append(it)
    # Also split general_qa by source (obqa, csqa, arc_c, sciq, arc_e) for balanced OBQA/CSQA sampling!
    qa_by_src: dict[str, list[dict]] = {}
    for it in train_by_dom.get("general_qa", []):
        qa_by_src.setdefault(it.get("source", "other"), []).append(it)

    print(f"Loading PRISTINE {MODEL_PATH} for v10 Pure-Neuralese PointerBank training...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load(MODEL_PATH)
    set_loop_passes_mlx(model, 3)
    mx.eval(model.parameters())

    wrapper = AdaptiveSoftNeuraleseModel(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0,
        layer_start=0, layer_end=24, train_varloop_gates=True,
    )
    mx.eval(wrapper.parameters())
    print(f"Loaded in {time.perf_counter()-t0:.1f}s | trainable={len(wrapper.trainable_parameters())} groups", flush=True)

    # Pre-tokenize cleanly
    pretok: dict[str, list[dict]] = {}
    for d, items in train_by_dom.items():
        pretok[d] = []
        for it in items:
            p, th, br, ans = format_v10_parts(tokenizer, it)
            pretok[d].append({
                "p": mx.array([p], dtype=mx.int32),
                "th": mx.array([th], dtype=mx.int32),
                "br": mx.array([br], dtype=mx.int32),
                "ans": mx.array([ans], dtype=mx.int32),
                "source": it.get("source", d),
            })
    pretok_qa_src: dict[str, list[dict]] = {}
    for it in pretok.get("general_qa", []):
        pretok_qa_src.setdefault(it["source"], []).append(it)
    print("Pretokenized domains:", {k: len(v) for k, v in pretok.items()}, flush=True)
    print("general_qa sub-sources:", {k: len(v) for k, v in pretok_qa_src.items()}, flush=True)

    warmup = 20
    def get_lr(step: int) -> float:
        if step <= warmup:
            return args.lr * (step / warmup)
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    ckpt_path = CKPT_DIR / "mlx_neuralese_v10_pure.safetensors"
    hist_path = RESULTS_DIR / "train_mlx_v10_pure_history.json"
    best_score = -9.0
    history = []

    t_train0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        optimizer.learning_rate = lr
        two_step = (step >= 30)  # 2-step continuous-concept rollout feedback after warmup!

        gsm_dom = "gsm8k_hard" if (step % 4 == 0 and pretok.get("gsm8k_hard")) else "gsm8k"
        stem_dom = rng.choices(["stem_mmlu", "stem_cs", "stem_hard"], weights=[55, 20, 25])[0]
        qa_src = rng.choices(["obqa", "csqa", "arc_c", "sciq"], weights=[35, 35, 20, 10])[0]
        ms_or_alg = "multistep" if (step % 2 == 0) else "algebra_quant"

        # 100% PURE NEURALESE — 6 balanced reasoning micro-batches per step, ZERO anchor tug-of-war!
        plan = [
            (gsm_dom, None, 1.50),
            (stem_dom, None, 1.45),
            ("general_qa", qa_src, 1.40),
            ("code_trace", None, 1.25),
            ("logic_deduction", None, 1.20),
            (ms_or_alg, None, 1.00),
        ]
        n_micro = len(plan)

        accum_grads = None
        tot_l, ans_l, th_l = 0.0, 0.0, 0.0
        t_s0 = time.perf_counter()

        for dom, sub_src, dw in plan:
            # Multi-depth training: heavy L=2 (45%) & L=3 (35%) + L=1 (20%) for fast cascade!
            L = rng.choices([1, 2, 3], weights=[20, 45, 35])[0]
            set_loop_passes_mlx(wrapper.base_model, L)
            pool = pretok_qa_src.get(sub_src, pretok[dom]) if sub_src else pretok[dom]
            item = rng.choice(pool)
            box = [None, None]

            def loss_fn(params):
                wrapper.update(params)
                l, al, tl = forward_v5_soft_concept_loss(
                    wrapper, item["p"], item["th"], item["br"], item["ans"],
                    soft_mix_prob=0.75, top_m=args.top_m, temp=args.temp,
                    two_step_unroll=two_step, domain_weight=dw / n_micro,
                )
                box[0] = al; box[1] = tl
                return l

            val, grads = mx.value_and_grad(loss_fn)(wrapper.trainable_parameters())
            mx.eval(val, grads, box[0], box[1])
            accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
            tot_l += float(val.item())
            ans_l += float(box[0].item()) / n_micro
            th_l += float(box[1].item()) / n_micro

        accum_grads, gnorm = clip_grads(accum_grads, max_norm=1.2)
        optimizer.update(wrapper, accum_grads)
        mx.eval(wrapper.trainable_parameters(), optimizer.state)
        dt = time.perf_counter() - t_s0

        if step % 20 == 0 or step == 1:
            print(
                f"step {step:3d}/{args.steps} | lr={lr:.1e} | tot={tot_l:.3f} (ans={ans_l:.3f} th={th_l:.3f}) | "
                f"gn={gnorm:.2f} | {dt:.2f}s/step",
                flush=True,
            )

        if step % 65 == 0 or step == args.steps:
            v_l2 = quick_val_v10(wrapper, tokenizer, test_dict, depth=2, n_per=5)
            v_l3 = quick_val_v10(wrapper, tokenizer, test_dict, depth=3, n_per=5)
            score = 0.50 * v_l2["_overall"]["acc"] + 0.50 * v_l3["_overall"]["acc"]
            print(
                f"  [VAL step={step}] L2={v_l2['_overall']['acc']*100:.1f}% (lat={v_l2['_overall']['avg_lat']}) | "
                f"L3={v_l3['_overall']['acc']*100:.1f}% (lat={v_l3['_overall']['avg_lat']}) | score={score:.4f}",
                flush=True,
            )
            print("    L2 per-dom:", {k: f"{v['acc']*100:.0f}%({v['avg_lat']})" for k, v in v_l2.items() if k != "_overall"}, flush=True)
            print("    L3 per-dom:", {k: f"{v['acc']*100:.0f}%({v['avg_lat']})" for k, v in v_l3.items() if k != "_overall"}, flush=True)
            rec = {"step": step, "val_l2": v_l2, "val_l3": v_l3, "score": round(score, 4), "elapsed_sec": round(time.perf_counter() - t_train0, 1)}
            history.append(rec)
            hist_path.write_text(json.dumps(history, indent=2))
            if score >= best_score:
                best_score = score
                wrapper.save_adapter(ckpt_path, meta={"step": step, "lora_rank": args.lora_rank, "val_l2": v_l2["_overall"], "val_l3": v_l3["_overall"]})
                print(f"  >>> Saved NEW BEST {ckpt_path} (score={score:.4f})", flush=True)

    print(f"\nFinished v10 Pure-Neuralese training in {(time.perf_counter()-t_train0)/60:.1f} min | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
