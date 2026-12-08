"""
Zero-Degradation Variable-Depth Loop Extrapolation Trainer for Inkling-2-Mini.

Trains Inkling-2-Mini-Heretic-BF16 to operate cleanly and accurately at ANY
loop depth L in {1, 2, 3, 4, 5, 6} (and extrapolate smoothly to L = 7, 8)
while keeping intelligence and quality loss at L = 3 near zero.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

from eval_suite import evaluate_mcqs, evaluate_ppl_and_kl
from varloop_model import (
    compute_anchor_loss,
    configure_varloop_training,
    forward_multi_depth,
)

WORKSPACE = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b")
DATA_DIR = WORKSPACE / "data"
CKPT_DIR = WORKSPACE / "checkpoints"
RESULTS_DIR = WORKSPACE / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16"


def compute_top64_kl(
    student_logits: torch.Tensor,  # [T-1, V] fp32
    t_ids: torch.Tensor,           # [T-1, K] long
    t_p: torch.Tensor,             # [T-1, K] fp32
    t_logp: torch.Tensor,          # [T-1, K] fp32
    t_tail: torch.Tensor,          # [T-1] fp32
) -> torch.Tensor:
    logp = F.log_softmax(student_logits, dim=-1)
    s_logp = logp.gather(-1, t_ids)
    s_p_sum = s_logp.exp().sum(dim=-1).clamp(max=1.0 - 1e-6)
    s_tail_logp = torch.log((1.0 - s_p_sum).clamp(min=1e-6))
    kl_tok = (t_p * (t_logp - s_logp)).sum(dim=-1) + t_tail * (torch.log(t_tail) - s_tail_logp)
    return kl_tok.clamp(min=0.0).mean()


def save_trainable_checkpoint(model, path: Path, meta: dict) -> None:
    state = {
        name: p.detach().cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }
    torch.save({"state": state, "meta": meta}, path)


def run_validation(model, tok, eval_suite_data: dict, step: int) -> dict:
    model.eval()
    ts = time.time()
    ppl_res = evaluate_ppl_and_kl(
        model,
        tok,
        eval_suite_data["ppl_passages"],
        depths=(1, 2, 3, 4, 5, 6, 7, 8),
        save_stock_ref=False,
    )
    mcq_res = evaluate_mcqs(
        model,
        tok,
        eval_suite_data["mcqs"],
        depths=(1, 2, 3, 4, 5, 6),
    )
    dt = time.time() - ts

    mcq_mean_1_6 = sum(mcq_res[str(L)]["accuracy"] for L in range(1, 7)) / 6.0
    mcq_mean_3_6 = sum(mcq_res[str(L)]["accuracy"] for L in range(3, 7)) / 4.0
    mcq_L3 = mcq_res["3"]["accuracy"]
    kl_L3 = ppl_res["3"]["kl_vs_stock_L3"]
    kl_mean_1_6 = sum(ppl_res[str(L)]["kl_vs_stock_L3"] for L in range(1, 7)) / 6.0
    kl_mean_4_6 = sum(ppl_res[str(L)]["kl_vs_stock_L3"] for L in range(4, 7)) / 3.0
    wiki_nll_L3 = ppl_res["3"]["by_domain_nll"]["wiki"]

    # Composite quality score: higher is better
    # Rewards high MCQ across L=1..6 and L=3..6, while penalizing KL drift at L=3 and across L=1..6
    score = (
        100.0 * mcq_mean_1_6
        + 60.0 * mcq_L3
        + 40.0 * mcq_mean_3_6
        - 80.0 * kl_L3
        - 25.0 * kl_mean_1_6
        - 20.0 * kl_mean_4_6
    )

    print(f"\n================ VALIDATION @ STEP {step} ({dt:.1f}s) | score={score:.2f} ================", flush=True)
    for L in range(1, 9):
        r = ppl_res[str(L)]
        mcq_s = f"{mcq_res[str(L)]['accuracy']*100:5.1f}%" if L <= 6 else "  n/a "
        print(
            f"  L={L}: MCQ={mcq_s} | WikiNLL={r['by_domain_nll']['wiki']:.4f} | "
            f"KL_vs_S3={r['kl_vs_stock_L3']:.4f} | Top1={r['top1_agree_vs_stock_L3']*100:5.1f}% | "
            f"dH={str(r['rel_hidden_step']):>7s}",
            flush=True,
        )
    print(
        f"  Summary: MCQ_L3={mcq_L3*100:.1f}% | MCQ_avg(1..6)={mcq_mean_1_6*100:.1f}% | "
        f"MCQ_avg(3..6)={mcq_mean_3_6*100:.1f}% | KL_L3={kl_L3:.4f} | KL_avg(1..6)={kl_mean_1_6:.4f}",
        flush=True,
    )
    model.train()
    return {
        "step": step,
        "score": round(score, 4),
        "mcq_L3": mcq_L3,
        "mcq_mean_1_6": round(mcq_mean_1_6, 4),
        "mcq_mean_3_6": round(mcq_mean_3_6, 4),
        "kl_L3": kl_L3,
        "kl_mean_1_6": round(kl_mean_1_6, 5),
        "kl_mean_4_6": round(kl_mean_4_6, 5),
        "wiki_nll_L3": wiki_nll_L3,
        "ppl_and_kl": ppl_res,
        "mcq": mcq_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200, help="Optimizer steps (accum=4 => 800 examples)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lr-ctrl", type=float, default=1.2e-4)
    ap.add_argument("--lr-attn-res", type=float, default=2.5e-4)
    ap.add_argument("--lr-lora", type=float, default=1.2e-4)
    ap.add_argument("--w-fp", type=float, default=0.05, help="Fixed-point hidden-state contraction weight")
    ap.add_argument("--w-anchor", type=float, default=1.0, help="L2 anchor weight toward stock controllers")
    ap.add_argument("--resume", type=str, default="", help="Optional path to trainable checkpoint to resume from")
    ap.add_argument("--mode", choices=("phase1", "phase2"), default="phase1")
    ap.add_argument("--tag", type=str, default="phase1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Loading precomputed teacher distributions...", flush=True)
    teacher_records = torch.load(DATA_DIR / "teacher_top64.pt", map_location="cpu", weights_only=False)
    eval_suite_data = json.loads((DATA_DIR / "eval_suite.json").read_text())
    print(f"Loaded {len(teacher_records)} training examples with teacher top-64 distributions", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map={"": "mps"}, low_cpu_mem_usage=True
    )

    param_groups, anchor_init, counts = configure_varloop_training(
        model,
        lora_rank=args.lora_rank,
        lora_alpha=float(args.lora_rank),
        lr_ctrl=args.lr_ctrl,
        lr_attn_res=args.lr_attn_res,
        lr_lora=args.lr_lora,
    )
    print(f"Configured varloop training: {counts}", flush=True)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
        assert len(unexpected) == 0, f"Unexpected keys when resuming: {unexpected}"
        print(f"Resumed trainable weights from {args.resume} (meta={ckpt.get('meta', {}).get('step')})", flush=True)

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    warmup_steps = min(15, max(5, args.steps // 12))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(args.steps - warmup_steps, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if args.mode == "phase2":
        # Phase-2 intelligence-preservation polish:
        # Heavy pure-KL anchor on L=3..6, gentle L=1 maintenance so L=1 stays coherent
        # without pulling shared attention weights off the stock L=3 manifold.
        DEPTH_WEIGHTS = {
            # L: (w_kl, w_ce_easy, w_ce_hard)
            1: (0.30, 0.00, 0.00),
            2: (1.20, 0.00, 0.00),
            3: (5.00, 0.00, 0.00),
            4: (2.00, 0.00, 0.02),
            5: (2.00, 0.00, 0.02),
            6: (2.00, 0.00, 0.02),
        }
    else:
        # Phase-1: strong multi-depth adaptation across all L=1..6
        DEPTH_WEIGHTS = {
            # L: (w_kl, w_ce_easy, w_ce_hard)
            1: (1.00, 0.08, 0.10),
            2: (1.00, 0.08, 0.10),
            3: (2.20, 0.03, 0.05),
            4: (1.20, 0.10, 0.18),
            5: (1.20, 0.10, 0.18),
            6: (1.20, 0.10, 0.18),
        }
    TOTAL_W = sum(v[0] + v[1] for v in DEPTH_WEIGHTS.values())

    history = []
    best_score = -1e9
    best_step = 0

    model.train()
    optimizer.zero_grad(set_to_none=True)

    order = list(range(len(teacher_records)))
    random.shuffle(order)
    cursor = 0

    t_train_start = time.time()
    for step in range(1, args.steps + 1):
        t_step = time.time()
        acc_kl = {L: 0.0 for L in range(1, 7)}
        acc_ce = {L: 0.0 for L in range(1, 7)}
        acc_fp = 0.0
        acc_loss = 0.0

        for micro in range(args.accum):
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            rec = teacher_records[order[cursor]]
            cursor += 1

            ids = rec["input_ids"].to("mps", dtype=torch.long).unsqueeze(0)  # [1, T]
            labels = ids[0, 1:]  # [T-1]
            t_ids = rec["top_ids"].to("mps", dtype=torch.long)
            t_p = rec["top_p"].to("mps", dtype=torch.float32)
            t_logp = rec["top_logp"].to("mps", dtype=torch.float32)
            t_tail = rec["tail_p"].to("mps", dtype=torch.float32)
            is_hard = bool(rec["is_hard"])

            outs = forward_multi_depth(
                model,
                ids,
                depths=(1, 2, 3, 4, 5, 6),
                use_checkpointing=True,
                freeze_pre_loop=True,
            )

            loss_micro = None
            h_normed = {}
            for L in range(1, 7):
                logits_L, h_L = outs[L]
                shift_logits = logits_L[0, :-1, :].float()
                kl_L = compute_top64_kl(shift_logits, t_ids, t_p, t_logp, t_tail)
                ce_L = F.cross_entropy(shift_logits, labels)

                w_kl, w_ce_e, w_ce_h = DEPTH_WEIGHTS[L]
                w_ce = w_ce_h if is_hard else w_ce_e
                term = (w_kl * kl_L + w_ce * ce_L) / TOTAL_W
                loss_micro = term if loss_micro is None else (loss_micro + term)

                acc_kl[L] += kl_L.item() / args.accum
                acc_ce[L] += ce_L.item() / args.accum
                h_normed[L] = F.normalize(h_L[0].float(), dim=-1)

            # Fixed-point contraction regularizer:
            # Attract L=4,5,6 toward stopgrad(h^(3)) and shrink step ||h^(6)-h^(5)||
            h3_det = h_normed[3].detach()
            fp_loss = (
                ((h_normed[4] - h3_det).pow(2).sum(dim=-1).mean()
                 + (h_normed[5] - h3_det).pow(2).sum(dim=-1).mean()
                 + (h_normed[6] - h3_det).pow(2).sum(dim=-1).mean()) / 3.0
                + 0.5 * (h_normed[6] - h_normed[5]).pow(2).sum(dim=-1).mean()
            )
            loss_micro = loss_micro + args.w_fp * fp_loss
            acc_fp += fp_loss.item() / args.accum

            if micro == args.accum - 1 and args.w_anchor > 0:
                anchor_loss = compute_anchor_loss(model, anchor_init)
                loss_micro = loss_micro + args.w_anchor * anchor_loss

            (loss_micro / args.accum).backward()
            acc_loss += loss_micro.item() / args.accum

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], max_norm=1.0
        ).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        dt_step = time.time() - t_step
        if step == 1 or step % 10 == 0 or step == args.steps:
            lr_now = scheduler.get_last_lr()[0]
            kl_str = " ".join(f"L{L}:{acc_kl[L]:.3f}" for L in range(1, 7))
            print(
                f"[step {step:3d}/{args.steps}] loss={acc_loss:.4f} | fp={acc_fp:.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr_now:.2e} | {dt_step:.1f}s | KL({kl_str})",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val = run_validation(model, tok, eval_suite_data, step)
            history.append(val)
            (RESULTS_DIR / f"train_history_{args.tag}.json").write_text(json.dumps(history, indent=2))
            save_trainable_checkpoint(model, CKPT_DIR / f"{args.tag}_step_{step:04d}.pt", val)
            if val["score"] > best_score:
                best_score = val["score"]
                best_step = step
                save_trainable_checkpoint(model, CKPT_DIR / f"best_{args.tag}.pt", val)
                print(f"  >>> NEW BEST CHECKPOINT ({args.tag}) @ step {step} (score={best_score:.2f})", flush=True)

    print(
        f"\nTraining complete in {(time.time()-t_train_start)/60:.1f} min | "
        f"Best step={best_step} (score={best_score:.2f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
