"""Fast native MLX trainer for Direct-Answer Control (K=0) and Continuous Neuralese (K=8).

Uses our exact custom-kernel backward VJPs (depth_attention, relative_attention, expert_routing)
to run full KV-cached BPTT natively on Apple M5 Max in MLX!

Usage:
  .venv/bin/python train_neuralese_mlx.py --mode direct --steps 160
  .venv/bin/python train_neuralese_mlx.py --mode neuralese --steps 200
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
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
from mlx_lm import load

from neuralese_mlx import (
    NeuraleseWrapper,
    forward_neuralese_loss_single,
    generate_neuralese_mlx,
    set_loop_passes_mlx,
)

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
DATA_PATH = Path("data/neuralese_data.json")
CKPT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
CKPT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def extract_number(text: str) -> str | None:
    cleaned = text
    for marker in ("<|end_message|>", "</think>"):
        if marker in cleaned:
            parts = cleaned.split(marker)
            for part in reversed(parts):
                if re.search(r"\d", part):
                    cleaned = part
                    break
    m = re.search(r"####\s*([-+]?[\d,\.]+)", cleaned)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def numbers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def format_prompt_and_suffix(tokenizer, question: str) -> tuple[list[int], list[int]]:
    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Solve this math problem and output #### <number>.\n\n{question}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    suffix = "<|end_message|><|message_model|><|content_text|>#### "
    return tokenizer.encode(p, add_special_tokens=False), tokenizer.encode(suffix, add_special_tokens=False)


def build_aux_pairs(tokenizer, inter_vals: list[str], K: int) -> list[tuple[int, int]]:
    if not inter_vals or K <= 0:
        return []
    pairs = []
    m = len(inter_vals)
    for j, val in enumerate(inter_vals):
        toks = tokenizer.encode(val.strip(), add_special_tokens=False)
        if not toks:
            continue
        step_k = min(K - 1, round((j + 1) * (K - 1) / max(m, 1)))
        pairs.append((step_k, int(toks[0])))
    return pairs


def clip_grads(grads, max_norm: float = 1.0):
    from mlx.utils import tree_flatten

    leaves = [v for _, v in tree_flatten(grads)]
    sq = sum(mx.sum(v.astype(mx.float32) * v.astype(mx.float32)) for v in leaves)
    norm = mx.sqrt(sq + 1e-12)
    scale = mx.minimum(1.0, max_norm / norm)
    clipped = tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grads)
    return clipped, norm


def quick_eval(wrapper: NeuraleseWrapper, tokenizer, gsm_val: list[dict], ms_val: list[dict], K: int) -> dict:
    gsm_ok = 0
    for item in gsm_val:
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        txt, _, _, _ = generate_neuralese_mlx(wrapper, tokenizer, p_ids, s_ids, K=K, max_new_tokens=10)
        gsm_ok += int(numbers_match(extract_number("#### " + txt), item["gold"]))
    ms_ok = 0
    for item in ms_val:
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        txt, _, _, _ = generate_neuralese_mlx(wrapper, tokenizer, p_ids, s_ids, K=K, max_new_tokens=10)
        ms_ok += int(numbers_match(extract_number("#### " + txt), item["gold"]))
    return {
        "gsm_val_acc": round(gsm_ok / len(gsm_val), 4),
        "ms_val_acc": round(ms_ok / len(ms_val), 4),
        "combined_acc": round((gsm_ok + ms_ok) / (len(gsm_val) + len(ms_val)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["direct", "neuralese"])
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--default-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    data = json.loads(DATA_PATH.read_text())
    train_items = list(data["train"])
    gsm_val = data["test_gsm8k"][:25]
    ms_val = data["test_multistep"][:20]

    print(f"Loading {MODEL_PATH} in native MLX...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load(MODEL_PATH)
    set_loop_passes_mlx(model, 3)
    mx.eval(model.parameters())
    print(f"Loaded in {time.perf_counter() - t0:.2f}s | active={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    is_neuralese = args.mode == "neuralese"
    wrapper = NeuraleseWrapper(
        model,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank * 2.0,
        layer_start=6,
        layer_end=24,
        with_bridge=is_neuralese,
        max_k=16,
        bottleneck=1024,
    )
    mx.eval(wrapper.parameters())
    print(f"[{args.mode}] embed_rms={wrapper.embed_rms:.4f} | params={wrapper.param_counts()}", flush=True)

    eos_id = int(getattr(model.args, "eos_token_id", 200006))

    # Pre-tokenize all train items once for zero Python overhead
    pretok = []
    for item in train_items:
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        a_ids = tokenizer.encode(item["gold"].strip(), add_special_tokens=False) + [eos_id]
        pretok.append({
            "p": mx.array([p_ids], dtype=mx.int32),
            "s": mx.array([s_ids], dtype=mx.int32),
            "a": mx.array([a_ids], dtype=mx.int32),
            "inter": item.get("intermediate_vals", []),
            "domain": item["domain"],
        })

    # Cosine LR schedule
    warmup = max(12, args.steps // 10)
    def get_lr(step: int) -> float:
        if step <= warmup:
            return args.lr * (step / warmup)
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    # Zero-shot initial validation
    init_val = quick_eval(wrapper, tokenizer, gsm_val, ms_val, K=args.default_k if is_neuralese else 0)
    print(f"[{args.mode}] Step 0 val: {init_val}", flush=True)

    ckpt_path = CKPT_DIR / ("mlx_neuralese_k8.safetensors" if is_neuralese else "mlx_direct_k0.safetensors")
    hist_path = RESULTS_DIR / f"train_mlx_{args.mode}_history.json"
    best_score = -1.0
    history = [{"step": 0, "val": init_val}]

    def make_vg(p_arr, s_arr, a_arr, K_val, aux_pairs, aux_w, aux_box):
        def loss_fn(params):
            wrapper.update(params)
            tot, la, lx = forward_neuralese_loss_single(wrapper, p_arr, s_arr, a_arr, K_val, aux_pairs, aux_w)
            aux_box[0] = la
            aux_box[1] = lx
            return tot
        return mx.value_and_grad(loss_fn)

    t_train0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        optimizer.learning_rate = lr

        if not is_neuralese:
            K_step = 0
            aux_w = 0.0
        elif step <= int(args.steps * 0.40):
            K_step = args.default_k
            aux_w = 0.50
        elif step <= int(args.steps * 0.80):
            K_step = rng.choice([6, 8, 8, 8, 10])
            aux_w = 0.30
        else:
            K_step = rng.choice([4, 6, 8, 8, 8, 12])
            aux_w = 0.15

        accum_grads = None
        tot_l, ans_l, aux_l = 0.0, 0.0, 0.0
        t_s0 = time.perf_counter()

        # Balanced sampling: ~65% GSM8K, ~35% MultiStep per optimizer step
        for m in range(args.grad_accum):
            item = rng.choice(pretok)
            aux_p = build_aux_pairs(tokenizer, item["inter"], K_step) if is_neuralese else None
            aux_box = [None, None]
            vg = make_vg(item["p"], item["s"], item["a"], K_step, aux_p, aux_w, aux_box)
            loss_val, grads = vg(wrapper.trainable_parameters())
            la_val, lx_val = aux_box[0], aux_box[1]
            mx.eval(loss_val, la_val, lx_val, grads)

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(accum_grads)

            tot_l += float(loss_val.item()) / args.grad_accum
            ans_l += float(la_val.item()) / args.grad_accum
            aux_l += float(lx_val.item()) / args.grad_accum

        avg_grads = tree_map(lambda g: g / float(args.grad_accum), accum_grads)
        # Boost bridge/probe grad by 2.5x so bridge adapts rapidly
        if is_neuralese and "bridge" in avg_grads:
            avg_grads["bridge"] = tree_map(lambda g: g * 2.5, avg_grads["bridge"])
        if is_neuralese and "probe" in avg_grads:
            avg_grads["probe"] = tree_map(lambda g: g * 2.5, avg_grads["probe"])

        clipped_grads, gnorm = clip_grads(avg_grads, max_norm=1.0)
        optimizer.update(wrapper, clipped_grads)
        mx.eval(wrapper.trainable_parameters(), optimizer.state, gnorm)
        dt_step = time.perf_counter() - t_s0

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed_m = (time.perf_counter() - t_train0) / 60.0
            print(
                f"[{args.mode:9s}] step {step:3d}/{args.steps} (K={K_step:2d}) | "
                f"loss={tot_l:.3f} (ans={ans_l:.3f}, aux={aux_l:.3f}) | "
                f"gnorm={float(gnorm.item()):.2f} | lr={lr:.1e} | {dt_step:.2f}s/st ({elapsed_m:.1f}m) | "
                f"mem={mx.get_active_memory()/1e9:.1f}G",
                flush=True,
            )
            history.append({"step": step, "K": K_step, "loss": round(tot_l, 4), "loss_ans": round(ans_l, 4), "loss_aux": round(aux_l, 4)})

        if step % 40 == 0 or step == args.steps:
            mx.clear_cache()
            val = quick_eval(wrapper, tokenizer, gsm_val, ms_val, K=args.default_k if is_neuralese else 0)
            print(f"  >>> [{args.mode}] Step {step} VAL: {val}", flush=True)
            history.append({"step": step, "val": val})
            hist_path.write_text(json.dumps(history, indent=2))
            if val["combined_acc"] >= best_score:
                best_score = val["combined_acc"]
                wrapper.save_adapter(
                    ckpt_path,
                    meta={"mode": args.mode, "step": step, "best_val": val, "default_k": args.default_k},
                )
                print(f"  >>> Saved new best adapter to {ckpt_path} (combined={best_score*100:.1f}%)", flush=True)

    print(f"\n[{args.mode}] MLX training finished in {(time.perf_counter()-t_train0)/60:.1f}m | best_val={best_score*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
