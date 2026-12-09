"""Train General Neuralese v2 (Pure Continuous CODI+COCONUT) and v3 (Dual-Channel Soft-Neuralese) in native MLX.

Trains across all 6 general reasoning domains (GSM8K, MultiStep, Code Trace, Logic Deduction,
Algebra/Quant, General STEM/Commonsense QA) with:
  - 4-Stage COCONUT progressive step replacement (eliminates multi-step gradient vanishing)
  - CODI self-distillation (hidden-state SmoothL1+Cosine + KL from Terse-CoT Teacher)
  - Intermediate-value working-memory probe supervision (discarded at inference)
  - Balanced multi-domain sampling (every optimizer step sees all 6 domains!)

Usage:
  .venv/bin/python train_neuralese_v2.py --variant v2_pure --steps 260 --grad-accum 6
  .venv/bin/python train_neuralese_v2.py --variant v3_soft --steps 280 --grad-accum 6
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
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load

from neuralese_mlx import set_loop_passes_mlx
from neuralese_v2_mlx import (
    GeneralNeuraleseV2,
    forward_codi_coconut_loss,
    generate_neuralese_v2,
)

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
SUITE_PATH = Path("data/general_neuralese_suite.json")
CKPT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
CKPT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

DOMAINS = ["gsm8k", "multistep", "code_trace", "logic_deduction", "algebra_quant", "general_qa"]


def extract_answer(text: str, answer_type: str) -> str | None:
    cleaned = text
    for stop_tok in ("<|content_model_end_sampling|>", "<|end_of_text|>", "<|eot_id|>"):
        cleaned = cleaned.replace(stop_tok, "")
    if "<|content_text|>" in cleaned:
        cleaned = cleaned.split("<|content_text|>")[-1]
    elif "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    cleaned = cleaned.split("<|end_message|>")[0].strip()
    if not cleaned:
        cleaned = re.sub(r"<\|[^>]+\|>", " ", text).strip()
    if answer_type == "number":
        m = re.search(r"(?:####|Answer:)\s*([-+]?[\d,\.]+)", cleaned, re.IGNORECASE)
        if m:
            return m.group(1).replace(",", "").rstrip(".")
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
        return nums[-1].replace(",", "").rstrip(".") if nums else None
    elif answer_type == "letter":
        m = re.search(r"(?:####|Answer:)\s*([A-Ea-e])\b", cleaned, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m = re.search(r"^\s*([A-Ea-e])\b", cleaned)
        if m:
            return m.group(1).upper()
        ms = re.findall(r"\b([A-E])\b", cleaned)
        return ms[-1].upper() if ms else None
    else:
        m = re.search(r"(?:####|Answer:)\s*([A-Za-z]+)", cleaned, re.IGNORECASE)
        if m:
            return m.group(1).strip()
        toks = re.findall(r"[A-Za-z]+", cleaned)
        return toks[-1].strip() if toks else None


def answers_match(pred: str | None, gold: str, answer_type: str) -> bool:
    if pred is None:
        return False
    if answer_type == "number":
        try:
            return abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            return pred.strip() == gold.strip()
    return pred.strip().lower() == gold.strip().lower()


def format_prompt_and_suffix(tokenizer, question: str) -> tuple[list[int], list[int]]:
    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Give only the final answer with no explanation.\n\n{question}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    suffix = "<|end_message|><|message_model|><|content_text|>Answer: "
    return tokenizer.encode(p, add_special_tokens=False), tokenizer.encode(suffix, add_special_tokens=False)


def build_aux_pairs(tokenizer, inter_vals: list[str], K: int) -> list[tuple[int, int]]:
    if not inter_vals or K <= 0:
        return []
    pairs = []
    m = len(inter_vals)
    for j, val in enumerate(inter_vals):
        toks = tokenizer.encode(str(val).strip(), add_special_tokens=False)
        if not toks:
            continue
        step_k = min(K - 1, round((j + 1) * (K - 1) / max(m, 1)))
        pairs.append((step_k, int(toks[0])))
    return pairs


def clip_grads(grads, max_norm: float = 1.0):
    leaves = [v for _, v in tree_flatten(grads)]
    sq = sum(mx.sum(v.astype(mx.float32) * v.astype(mx.float32)) for v in leaves)
    norm = mx.sqrt(sq + 1e-12)
    scale = mx.minimum(1.0, max_norm / norm)
    return tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grads), norm


def quick_val_6domain(wrapper: GeneralNeuraleseV2, tokenizer, test_dict: dict, K: int, n_per: int = 12) -> dict:
    scores = {}
    tot_ok, tot_n = 0, 0
    for dname, items in test_dict.items():
        sub = items[:n_per]
        ok = 0
        for it in sub:
            p_ids, s_ids = format_prompt_and_suffix(tokenizer, it["question"])
            txt, _, _, _ = generate_neuralese_v2(wrapper, tokenizer, p_ids, s_ids, K=K, max_new_tokens=10)
            pred = extract_answer("Answer: " + txt, it["answer_type"])
            ok += int(answers_match(pred, it["gold"], it["answer_type"]))
        scores[dname] = round(ok / len(sub), 3)
        tot_ok += ok
        tot_n += len(sub)
    scores["macro"] = round(sum(scores[d] for d in test_dict) / len(test_dict), 4)
    scores["micro"] = round(tot_ok / tot_n, 4)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["v2_pure", "v3_soft"])
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--default-k", type=int, default=8)
    ap.add_argument("--soft-top-m", type=int, default=32)
    ap.add_argument("--init-adapter", default="", help="Optional starting adapter safetensors path")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    suite = json.loads(SUITE_PATH.read_text())
    train_by_domain: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    for it in suite["train"]:
        if it["domain"] in train_by_domain:
            train_by_domain[it["domain"]].append(it)
    test_dict = suite["test"]

    print(f"Loading {MODEL_PATH} in native MLX for {args.variant}...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load(MODEL_PATH)
    set_loop_passes_mlx(model, 3)
    mx.eval(model.parameters())
    print(f"Loaded in {time.perf_counter() - t0:.2f}s | active={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    soft_vocab = args.variant == "v3_soft"
    wrapper = GeneralNeuraleseV2(
        model,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank * 2.0,
        layer_start=0,
        layer_end=24,
        train_varloop_gates=True,
        soft_vocab=soft_vocab,
        soft_top_m=args.soft_top_m,
        max_k=24,
        bottleneck=1536,
    )
    if args.init_adapter:
        wrapper.load_adapter(args.init_adapter)
        print(f"Initialized from {args.init_adapter}", flush=True)
    mx.eval(wrapper.parameters())
    print(f"[{args.variant}] embed_rms={wrapper.embed_rms:.4f} | soft_vocab={soft_vocab} | params={wrapper.param_counts()}", flush=True)

    eos_id = int(getattr(model.args, "eos_token_id", 200006))

    # Pre-tokenize per domain (including terse_cot and per-step tokens for COCONUT progressive replacement!)
    pretok: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    for d, items in train_by_domain.items():
        for it in items:
            p_ids, s_ids = format_prompt_and_suffix(tokenizer, it["question"])
            a_ids = tokenizer.encode(str(it["gold"]).strip(), add_special_tokens=False) + [eos_id]
            tcot_str = it.get("terse_cot", "").strip()
            tcot_ids = tokenizer.encode(tcot_str, add_special_tokens=False) if tcot_str else []
            pretok[d].append({
                "p": mx.array([p_ids], dtype=mx.int32),
                "s": mx.array([s_ids], dtype=mx.int32),
                "a": mx.array([a_ids], dtype=mx.int32),
                "tcot": mx.array([tcot_ids], dtype=mx.int32) if tcot_ids else None,
                "steps": it.get("steps", []),
                "inter": it.get("intermediate_vals", []),
                "domain": d,
            })
    print({d: len(v) for d, v in pretok.items()}, flush=True)

    # Step 0 zero-shot multi-domain validation
    init_val = quick_val_6domain(wrapper, tokenizer, test_dict, K=args.default_k, n_per=12)
    print(f"[{args.variant}] Step 0 VAL (K={args.default_k}): {init_val}", flush=True)

    warmup = max(15, args.steps // 12)
    def get_lr(step: int) -> float:
        if step <= warmup:
            return args.lr * (step / warmup)
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    ckpt_path = CKPT_DIR / f"mlx_neuralese_{args.variant}.safetensors"
    hist_path = RESULTS_DIR / f"train_mlx_{args.variant}_history.json"
    best_macro = init_val["macro"]
    wrapper.save_adapter(ckpt_path, meta={"variant": args.variant, "step": 0, "best_val": init_val, "soft_vocab": soft_vocab, "default_k": args.default_k})
    history = [{"step": 0, "val": init_val}]

    t_train0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        optimizer.learning_rate = lr
        frac = step / args.steps

        # 4-Stage COCONUT progressive replacement curriculum!
        # Stage 1 (0..18%): replace 1 reasoning step -> 2 latent thoughts + remaining CoT
        # Stage 2 (18..38%): replace 2 steps -> 4 latent thoughts + remaining CoT
        # Stage 3 (38..58%): replace 3 steps -> 6 latent thoughts + remaining CoT
        # Stage 4 (58..100%): 100% FULL Neuralese (zero text CoT!) with stochastic K in {4, 6, 8, 12, 16}
        if frac <= 0.18:
            stage = 1
            n_replace = 1
        elif frac <= 0.38:
            stage = 2
            n_replace = 2
        elif frac <= 0.58:
            stage = 3
            n_replace = 3
        else:
            stage = 4
            n_replace = 99

        accum_grads = None
        acc_stats = {"total": 0.0, "ans": 0.0, "hid": 0.0, "kl": 0.0, "aux": 0.0}
        t_s0 = time.perf_counter()

        # Balanced 6-domain micro-batch: 1 sample from EVERY domain each optimizer step!
        dom_order = list(DOMAINS)
        rng.shuffle(dom_order)
        for m in range(args.grad_accum):
            dom = dom_order[m % len(dom_order)]
            item = rng.choice(pretok[dom])
            steps_list = item["steps"]

            if dom == "general_qa":
                # QA always trains pure Neuralese (K in {4, 6, 8})
                K_cur = rng.choice([4, 6, 8, 8])
                rem_cot = None
                tcot_use = None  # MCQ has no multi-step CoT teacher
                aux_p = build_aux_pairs(tokenizer, item["inter"], K_cur)
                w_hid, w_kl, w_tcot = 0.0, 0.0, 0.0
            elif stage < 4 and len(steps_list) > n_replace:
                # COCONUT Stage 1..3: replace first n_replace steps with 2*n_replace latent thoughts, keep rest in text!
                K_cur = 2 * n_replace
                rem_str = "; ".join(steps_list[n_replace:])
                rem_ids = tokenizer.encode(rem_str, add_special_tokens=False)
                rem_cot = mx.array([rem_ids], dtype=mx.int32) if rem_ids else None
                tcot_use = item["tcot"]
                aux_p = build_aux_pairs(tokenizer, item["inter"][:n_replace], K_cur)
                w_hid, w_kl, w_tcot = 0.35, 0.20, 0.15
            else:
                # Stage 4 (Full Pure Neuralese — ZERO text CoT!) + CODI Teacher Distillation!
                if frac <= 0.80:
                    K_cur = rng.choice([6, 8, 8, 8, 12])
                else:
                    K_cur = rng.choice([4, 8, 8, 12, 16])
                rem_cot = None
                tcot_use = item["tcot"]
                aux_p = build_aux_pairs(tokenizer, item["inter"], K_cur)
                w_hid, w_kl, w_tcot = 0.55, 0.35, 0.12

            aux_box: dict = {}

            def loss_fn(params):
                wrapper.update(params)
                tot, st = forward_codi_coconut_loss(
                    wrapper,
                    item["p"],
                    tcot_use,
                    rem_cot,
                    item["s"],
                    item["a"],
                    K=K_cur,
                    aux_pairs=aux_p,
                    w_teacher_cot=w_tcot,
                    w_hidden_align=w_hid,
                    w_kl=w_kl,
                    w_aux=0.30 if stage <= 3 else 0.20,
                )
                aux_box["st"] = st
                return tot

            loss_val, grads = mx.value_and_grad(loss_fn)(wrapper.trainable_parameters())
            st = aux_box["st"]
            mx.eval(loss_val, st["ans"], st["hid"], st["kl"], st["aux"], grads)

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(accum_grads)

            for k in acc_stats:
                acc_stats[k] += float(st[k].item()) / args.grad_accum

        avg_grads = tree_map(lambda g: g / float(args.grad_accum), accum_grads)
        # Boost bridge + probe learning rate 3x relative to attention LoRA
        if "bridge" in avg_grads:
            avg_grads["bridge"] = tree_map(lambda g: g * 3.0, avg_grads["bridge"])
        if "probe" in avg_grads:
            avg_grads["probe"] = tree_map(lambda g: g * 3.0, avg_grads["probe"])

        clipped_grads, gnorm = clip_grads(avg_grads, max_norm=1.0)
        optimizer.update(wrapper, clipped_grads)
        mx.eval(wrapper.trainable_parameters(), optimizer.state, gnorm)
        dt_step = time.perf_counter() - t_s0

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed_m = (time.perf_counter() - t_train0) / 60.0
            print(
                f"[{args.variant}] st {step:3d}/{args.steps} S{stage} | "
                f"tot={acc_stats['total']:.2f} (ans={acc_stats['ans']:.2f} hid={acc_stats['hid']:.2f} "
                f"kl={acc_stats['kl']:.2f} aux={acc_stats['aux']:.2f}) | "
                f"gn={float(gnorm.item()):.2f} | lr={lr:.1e} | {dt_step:.1f}s ({elapsed_m:.1f}m) | "
                f"mem={mx.get_active_memory()/1e9:.1f}G",
                flush=True,
            )
            history.append({"step": step, "stage": stage, **{k: round(v, 4) for k, v in acc_stats.items()}})

        if step % 50 == 0 or step == args.steps:
            mx.clear_cache()
            val = quick_val_6domain(wrapper, tokenizer, test_dict, K=args.default_k, n_per=12)
            print(f"  >>> [{args.variant}] Step {step} VAL (K={args.default_k}): {val}", flush=True)
            history.append({"step": step, "val": val})
            hist_path.write_text(json.dumps(history, indent=2))
            if val["macro"] >= best_macro:
                best_macro = val["macro"]
                wrapper.save_adapter(
                    ckpt_path,
                    meta={"variant": args.variant, "step": step, "best_val": val, "soft_vocab": soft_vocab, "default_k": args.default_k},
                )
                print(f"  >>> Saved new best {ckpt_path} (macro={best_macro*100:.1f}%)", flush=True)

    print(f"\n[{args.variant}] DONE in {(time.perf_counter()-t_train0)/60:.1f}m | best_macro={best_macro*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
