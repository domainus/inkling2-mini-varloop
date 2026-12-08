"""
Precompute untouched stock L=3 teacher top-64 log-probs & tail probabilities
for all training examples so training gets exact self-distillation KL with
zero extra teacher memory or forward passes.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
import torch.nn.functional as F
from transformers import Inkling2LoopForCausalLM

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16"
DATA_DIR = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b/data")
TRAIN_JSONL = DATA_DIR / "train_dataset.jsonl"
OUT_PT = DATA_DIR / "teacher_top64.pt"
TOP_K = 64


@torch.no_grad()
def main():
    t0 = time.time()
    examples = [json.loads(line) for line in TRAIN_JSONL.open()]
    print(f"Precomputing stock L=3 top-{TOP_K} teacher distributions for {len(examples)} examples...", flush=True)

    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map={"": "mps"}, low_cpu_mem_usage=True
    )
    model.eval()
    model.config.loop_num_passes = 3
    print(f"Loaded stock model in {time.time() - t0:.1f}s", flush=True)

    records = []
    t_start = time.time()
    for i, ex in enumerate(examples):
        ids = ex["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="mps")
        logits = model(input_ids=x, use_cache=False).logits[0, :-1, :].float()  # [T-1, V]
        logp = F.log_softmax(logits, dim=-1)
        top_logp, top_ids = torch.topk(logp, k=TOP_K, dim=-1)
        top_p = top_logp.exp()
        tail_p = (1.0 - top_p.sum(dim=-1)).clamp(min=1e-7)

        records.append({
            "input_ids": torch.tensor(ids, dtype=torch.int32),
            "domain": ex["domain"],
            "is_hard": ex["is_hard"],
            "top_ids": top_ids.to(torch.int32).cpu(),
            "top_p": top_p.to(torch.float16).cpu(),
            "top_logp": top_logp.to(torch.float16).cpu(),
            "tail_p": tail_p.to(torch.float16).cpu(),
        })

        if (i + 1) % 100 == 0 or (i + 1) == len(examples):
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (len(examples) - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i+1:3d}/{len(examples)}] {rate:.2f} ex/s | elapsed={elapsed:.1f}s | eta={eta:.1f}s", flush=True)

    torch.save(records, OUT_PT)
    sz_mb = OUT_PT.stat().st_size / (1024**2)
    print(f"Saved {OUT_PT} ({sz_mb:.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
