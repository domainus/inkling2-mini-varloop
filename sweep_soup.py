"""
Evaluate Model Soup / WiSE-FT blends of saved Phase-1 and Phase-2 checkpoints
to find the Pareto-optimal checkpoint minimizing L=3 intelligence loss while
maximizing L=1..6 accuracy and fixed-point convergence.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

from eval_suite import evaluate_mcqs, evaluate_ppl_and_kl
from varloop_model import configure_varloop_training

WORKSPACE = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b")
DATA_DIR = WORKSPACE / "data"
CKPT_DIR = WORKSPACE / "checkpoints"
RESULTS_DIR = WORKSPACE / "results"
MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16"


def load_state(p: Path) -> dict[str, torch.Tensor]:
    return torch.load(p, map_location="cpu", weights_only=False)["state"]


def blend_states(
    base_init: dict[str, torch.Tensor],
    weights_and_states: list[tuple[float, dict[str, torch.Tensor]]],
    lora_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    out = {}
    keys = weights_and_states[0][1].keys()
    w_sum = sum(w for w, _ in weights_and_states)
    rem = 1.0 - w_sum
    for k in keys:
        acc = torch.zeros_like(weights_and_states[0][1][k], dtype=torch.float32)
        for w, st in weights_and_states:
            acc += w * st[k].float()
        if rem > 0 and k in base_init:
            acc += rem * base_init[k].float()
        if ("lora_B" in k) and lora_scale != 1.0:
            acc = acc * lora_scale
        out[k] = acc.to(weights_and_states[0][1][k].dtype)
    return out


def eval_candidate(model, tok, eval_data, name: str, state: dict[str, torch.Tensor]) -> dict:
    model.load_state_dict(state, strict=False)
    model.eval()
    ts = time.time()
    ppl_res = evaluate_ppl_and_kl(model, tok, eval_data["ppl_passages"], depths=(1, 2, 3, 4, 5, 6, 7, 8))
    mcq_res = evaluate_mcqs(model, tok, eval_data["mcqs"], depths=(1, 2, 3, 4, 5, 6))
    dt = time.time() - ts

    mcq_mean_1_6 = sum(mcq_res[str(L)]["accuracy"] for L in range(1, 7)) / 6.0
    mcq_mean_3_6 = sum(mcq_res[str(L)]["accuracy"] for L in range(3, 7)) / 4.0
    mcq_L3 = mcq_res["3"]["accuracy"]
    kl_L3 = ppl_res["3"]["kl_vs_stock_L3"]
    kl_mean_1_6 = sum(ppl_res[str(L)]["kl_vs_stock_L3"] for L in range(1, 7)) / 6.0
    kl_mean_4_6 = sum(ppl_res[str(L)]["kl_vs_stock_L3"] for L in range(4, 7)) / 3.0
    score = (
        100.0 * mcq_mean_1_6
        + 60.0 * mcq_L3
        + 40.0 * mcq_mean_3_6
        - 80.0 * kl_L3
        - 25.0 * kl_mean_1_6
        - 20.0 * kl_mean_4_6
    )

    mcqs_s = " ".join(f"L{L}:{mcq_res[str(L)]['accuracy']*100:4.1f}%" for L in range(1, 7))
    kls_s = " ".join(f"L{L}:{ppl_res[str(L)]['kl_vs_stock_L3']:.3f}" for L in range(1, 7))
    print(
        f"[{name:24s}] score={score:6.2f} | WikiL3={ppl_res['3']['by_domain_nll']['wiki']:.4f} | "
        f"KL3={kl_L3:.4f} | avg1-6={mcq_mean_1_6*100:4.1f}% | avg3-6={mcq_mean_3_6*100:4.1f}% | {dt:.0f}s\n"
        f"    MCQ: {mcqs_s}\n"
        f"    KL : {kls_s} | dH(4..8): {[ppl_res[str(L)]['rel_hidden_step'] for L in range(4,9)]}",
        flush=True,
    )
    return {
        "name": name,
        "score": round(score, 4),
        "mcq_L3": mcq_L3,
        "mcq_mean_1_6": round(mcq_mean_1_6, 4),
        "mcq_mean_3_6": round(mcq_mean_3_6, 4),
        "kl_L3": kl_L3,
        "kl_mean_1_6": round(kl_mean_1_6, 5),
        "kl_mean_4_6": round(kl_mean_4_6, 5),
        "wiki_nll_L3": ppl_res["3"]["by_domain_nll"]["wiki"],
        "ppl_and_kl": ppl_res,
        "mcq": mcq_res,
    }


def main():
    eval_data = json.loads((DATA_DIR / "eval_suite.json").read_text())
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map={"": "mps"}, low_cpu_mem_usage=True
    )
    _, anchor_init, _ = configure_varloop_training(model, lora_rank=16, lora_alpha=16.0)

    # Snapshot exact initial trainable state (including zero lora_B)
    base_init = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    s50 = load_state(CKPT_DIR / "step_0050.pt")
    s200 = load_state(CKPT_DIR / "best_varloop.pt")
    sp2 = load_state(CKPT_DIR / "best_phase2.pt")

    candidates = [
        ("soup_s50_s200_50_50", blend_states(base_init, [(0.5, s50), (0.5, s200)])),
        ("soup_s200_p2_50_50", blend_states(base_init, [(0.5, s200), (0.5, sp2)])),
        ("soup_s50_p2_50_50", blend_states(base_init, [(0.5, s50), (0.5, sp2)])),
        ("s200_lora05", blend_states(base_init, [(1.0, s200)], lora_scale=0.5)),
        ("p2_lora05", blend_states(base_init, [(1.0, sp2)], lora_scale=0.5)),
    ]

    results = []
    best_res = None
    best_state = None

    for name, st in candidates:
        res = eval_candidate(model, tok, eval_data, name, st)
        results.append(res)
        if best_res is None or res["score"] > best_res["score"]:
            best_res = res
            best_state = st

    (RESULTS_DIR / "soup_sweep.json").write_text(json.dumps(results, indent=2))
    # Compare best soup against s200 (109.88) and sp2 (108.03)
    print(f"\nBest soup candidate: {best_res['name']} (score={best_res['score']:.2f})", flush=True)
    torch.save({"state": best_state, "meta": best_res}, CKPT_DIR / "best_soup.pt")


if __name__ == "__main__":
    main()
