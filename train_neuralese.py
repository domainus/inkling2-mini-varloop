"""Train Direct-Answer Control (K=0) and Continuous Neuralese (K=8) on Inkling-2-Mini-Heretic-VarLoop.

Usage:
  .venv/bin/python train_neuralese.py --mode direct --steps 200
  .venv/bin/python train_neuralese.py --mode neuralese --steps 240
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

from neuralese_model import (
    attach_neuralese_adapters,
    forward_neuralese_step_batch,
    generate_neuralese,
    save_neuralese_checkpoint,
)

BASE_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-BF16"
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


def build_aux_targets(tokenizer, inter_vals: list[str], K: int) -> list[tuple[int, int]]:
    """Map intermediate numeric values evenly across the K latent thought steps."""
    if not inter_vals or K <= 0:
        return []
    pairs = []
    m = len(inter_vals)
    for j, val in enumerate(inter_vals):
        toks = tokenizer.encode(val.strip(), add_special_tokens=False)
        if not toks:
            continue
        # Distribute across steps 0 .. K-1
        step_k = min(K - 1, round((j + 1) * (K - 1) / max(m, 1)))
        pairs.append((step_k, int(toks[0])))
    return pairs


def collate_batch(tokenizer, batch_items: list[dict], K: int, device: str):
    eos_id = int(tokenizer.eos_token_id or 200006)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id)

    p_list, s_list, a_list, aux_list = [], [], [], []
    for item in batch_items:
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        a_ids = tokenizer.encode(item["gold"].strip(), add_special_tokens=False) + [eos_id]
        p_list.append(p_ids)
        s_list.append(s_ids)
        a_list.append(a_ids)
        aux_list.append(build_aux_targets(tokenizer, item.get("intermediate_vals", []), K))

    max_p = max(len(x) for x in p_list)
    max_a = max(len(x) for x in a_list)
    B = len(batch_items)

    # Left-pad prompts so the last prompt token aligns at index -1!
    p_tensor = torch.full((B, max_p), pad_id, device=device, dtype=torch.long)
    p_mask = torch.zeros((B, max_p), device=device, dtype=torch.long)
    for i, ids in enumerate(p_list):
        p_tensor[i, max_p - len(ids) :] = torch.tensor(ids, device=device, dtype=torch.long)
        p_mask[i, max_p - len(ids) :] = 1

    s_tensor = torch.tensor(s_list, device=device, dtype=torch.long)
    a_tensor = torch.full((B, max_a), -100, device=device, dtype=torch.long)
    for i, ids in enumerate(a_list):
        a_tensor[i, : len(ids)] = torch.tensor(ids, device=device, dtype=torch.long)

    return p_tensor, p_mask, s_tensor, a_tensor, aux_list


@torch.no_grad()
def quick_eval(model, bridge, tokenizer, gsm_val: list[dict], ms_val: list[dict], K: int) -> dict:
    gsm_ok = 0
    for item in gsm_val:
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        txt, _, _, _ = generate_neuralese(model, bridge, tokenizer, p_ids, s_ids, K=K, max_new_tokens=12)
        gsm_ok += int(numbers_match(extract_number("#### " + txt), item["gold"]))
    ms_ok = 0
    for item in ms_val:
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        txt, _, _, _ = generate_neuralese(model, bridge, tokenizer, p_ids, s_ids, K=K, max_new_tokens=12)
        ms_ok += int(numbers_match(extract_number("#### " + txt), item["gold"]))
    return {
        "gsm_val_acc": round(gsm_ok / len(gsm_val), 4),
        "ms_val_acc": round(ms_ok / len(ms_val), 4),
        "combined_acc": round((gsm_ok + ms_ok) / (len(gsm_val) + len(ms_val)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["direct", "neuralese"])
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--default-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    data = json.loads(DATA_PATH.read_text())
    train_items = list(data["train"])
    gsm_val = data["test_gsm8k"][:25]
    ms_val = data["test_multistep"][:20]

    print(f"Loading {BASE_MODEL} on MPS BF16...", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = Inkling2LoopForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="mps")
    model.config.loop_num_passes = 3
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    is_neuralese = args.mode == "neuralese"
    adapters = attach_neuralese_adapters(
        model,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank * 2.0,
        layer_start=6,
        layer_end=24,
        with_bridge=is_neuralese,
        max_k=16,
        bottleneck=1024,
    )
    bridge = adapters["bridge"]
    probe = adapters["probe"]
    print(f"[{args.mode}] embed_rms={adapters['embed_rms']:.4f} | params={adapters['param_counts']}", flush=True)

    # Verify left-padding invariance on first sample
    p_ids, s_ids = format_prompt_and_suffix(tokenizer, train_items[0]["question"])
    with torch.no_grad():
        o1 = model.model(input_ids=torch.tensor([p_ids], device="mps"), use_cache=False).last_hidden_state[0, -1].float()
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 200006)
        p_pad = torch.tensor([[pad_id] * 8 + p_ids], device="mps")
        m_pad = torch.tensor([[0] * 8 + [1] * len(p_ids)], device="mps")
        o2 = model.model(input_ids=p_pad, attention_mask=m_pad, use_cache=False).last_hidden_state[0, -1].float()
        diff = float((o1 - o2).abs().max().item())
    print(f"Left-padding invariance max abs diff: {diff:.6f}", flush=True)
    use_microbatch_1 = diff > 0.05
    if use_microbatch_1:
        print("WARNING: Left-padding has >0.05 diff on sconv; automatically switching to unpadded B=1 micro-batches!", flush=True)

    # Higher LR for bridge/probe than LoRA
    lora_params = [p for m in adapters["lora_modules"].values() for p in (m.lora_A, m.lora_B)]
    param_groups = [{"params": lora_params, "lr": args.lr, "weight_decay": 0.01}]
    if is_neuralese:
        param_groups.append({"params": list(bridge.parameters()) + list(probe.parameters()), "lr": args.lr * 2.5, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    warmup = max(15, args.steps // 10)
    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    # Initial zero-shot check
    init_val = quick_eval(model, bridge, tokenizer, gsm_val, ms_val, K=args.default_k if is_neuralese else 0)
    print(f"[{args.mode}] Step 0 val: {init_val}", flush=True)

    ckpt_path = str(CKPT_DIR / ("neuralese_k8.pt" if is_neuralese else "neuralese_direct_k0.pt"))
    hist_path = RESULTS_DIR / (f"train_{args.mode}_history.json")
    best_score = -1.0
    history = [{"step": 0, "val": init_val}]

    eff_bs = args.batch_size * args.grad_accum
    micro_bs = 1 if use_microbatch_1 else args.batch_size
    n_micro = eff_bs // micro_bs

    t_train_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)

        # Curriculum for K and auxiliary working-memory supervision weight
        if not is_neuralese:
            K_step = 0
            aux_w = 0.0
        elif step <= int(args.steps * 0.30):
            K_step = args.default_k
            aux_w = 0.35
        elif step <= int(args.steps * 0.75):
            K_step = rng.choice([6, 8, 8, 8, 10])
            aux_w = 0.20
        else:
            K_step = rng.choice([4, 6, 8, 8, 8, 12])
            aux_w = 0.10

        step_stats = {"loss_total": 0.0, "loss_ans": 0.0, "loss_aux": 0.0}
        t_s0 = time.perf_counter()

        for _ in range(n_micro):
            batch_items = [rng.choice(train_items) for _ in range(micro_bs)]
            p_t, p_m, s_t, a_t, aux_t = collate_batch(tokenizer, batch_items, K_step, "mps")
            loss, st = forward_neuralese_step_batch(
                model,
                bridge,
                probe,
                p_t,
                p_m,
                s_t,
                a_t,
                K=K_step,
                aux_targets=aux_t,
                aux_weight=aux_w,
            )
            (loss / n_micro).backward()
            for k in step_stats:
                step_stats[k] += st[k] / n_micro

        grad_norm = float(torch.nn.utils.clip_grad_norm_(adapters["trainable_params"], 1.0).item())
        opt.step()
        sched.step()
        torch.mps.synchronize()
        dt_step = time.perf_counter() - t_s0

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed_m = (time.perf_counter() - t_train_start) / 60.0
            print(
                f"[{args.mode:9s}] step {step:3d}/{args.steps} (K={K_step:2d}) | "
                f"loss={step_stats['loss_total']:.3f} (ans={step_stats['loss_ans']:.3f}, aux={step_stats['loss_aux']:.3f}) | "
                f"gnorm={grad_norm:.2f} | lr={sched.get_last_lr()[0]:.1e} | {dt_step:.2f}s/st ({elapsed_m:.1f}m)",
                flush=True,
            )
            history.append({"step": step, "K": K_step, **step_stats, "grad_norm": round(grad_norm, 3)})

        if step % 55 == 0 or step == args.steps:
            val = quick_eval(model, bridge, tokenizer, gsm_val, ms_val, K=args.default_k if is_neuralese else 0)
            print(f"  >>> [{args.mode}] Step {step} VAL: {val}", flush=True)
            history.append({"step": step, "val": val})
            hist_path.write_text(json.dumps(history, indent=2))
            if val["combined_acc"] >= best_score:
                best_score = val["combined_acc"]
                save_neuralese_checkpoint(
                    adapters,
                    ckpt_path,
                    meta={"mode": args.mode, "step": step, "best_val": val, "default_k": args.default_k},
                )
                print(f"  >>> Saved new best checkpoint to {ckpt_path} (combined={best_score*100:.1f}%)", flush=True)

    print(f"\n[{args.mode}] Training complete in {(time.perf_counter()-t_train_start)/60:.1f} min. Best val={best_score*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
