"""
Export a trained Variable-Depth Loop checkpoint into a standalone, 100% stock
transformers-compatible multimodal BF16 model directory (preserving vision tower,
MTP head, tokenizer, and all frozen MoE experts byte-identically).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopForConditionalGeneration

from varloop_model import (
    configure_varloop_training,
    merge_varloop_lora,
    restore_controller_dtypes_for_export,
)

BASE_MODEL = Path("/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16")


def export_model(ckpt_path: Path, out_dir: Path, lora_rank: int = 16, default_num_passes: int = 3):
    t0 = time.time()
    print(f"Loading checkpoint {ckpt_path}...", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    trainable_state = ckpt["state"]
    meta = ckpt.get("meta", {})
    print(f"Checkpoint meta: step={meta.get('step')} score={meta.get('score')} | {len(trainable_state)} tensors", flush=True)

    # 1. Load CausalLM on CPU, inject wrappers, load trained weights, merge LoRA & restore BF16
    print("Loading base Inkling2LoopForCausalLM on CPU for clean LoRA merge...", flush=True)
    lm = Inkling2LoopForCausalLM.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    configure_varloop_training(lm, lora_rank=lora_rank, lora_alpha=float(lora_rank))

    missing, unexpected = lm.load_state_dict(trainable_state, strict=False)
    # Every key in trainable_state must be loaded with 0 unexpected
    assert len(unexpected) == 0, f"Unexpected keys in checkpoint: {unexpected}"
    loaded_names = set(trainable_state.keys())
    all_trainable = {n for n, p in lm.named_parameters() if p.requires_grad}
    assert loaded_names == all_trainable, f"Trainable key mismatch: diff={loaded_names ^ all_trainable}"

    n_merged = merge_varloop_lora(lm, layer_start=6, layer_end=24)
    restore_controller_dtypes_for_export(lm)
    print(f"Merged {n_merged} LoRA layers into BF16 and restored controller dtypes.", flush=True)

    # Extract merged text model + lm_head state dict
    merged_text_sd = lm.model.state_dict()
    merged_lm_head_sd = lm.lm_head.state_dict()
    del lm

    # 2. Load full ConditionalGeneration (includes vision tower!) on CPU and transplant merged text weights
    print("Loading full Inkling2LoopForConditionalGeneration on CPU to preserve vision tower...", flush=True)
    vlm = Inkling2LoopForConditionalGeneration.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    )
    vlm.model.language_model.load_state_dict(merged_text_sd, strict=True)
    vlm.lm_head.load_state_dict(merged_lm_head_sd, strict=True)
    vlm.config.text_config.loop_num_passes = default_num_passes
    del merged_text_sd, merged_lm_head_sd

    # 3. Save to out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged BF16 multimodal model to {out_dir}...", flush=True)
    vlm.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="4500MB")
    del vlm

    # 4. Copy non-weight auxiliary files (MTP head, tokenizer, chat template, processor, etc.)
    for fname in (
        "mtp.safetensors",
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tiktoken",
    ):
        src = BASE_MODEL / fname
        dst = out_dir / fname
        if src.exists():
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)

    # Also record varloop metadata in config.json cleanly (while preserving stock transformers compatibility)
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["loop_num_passes"] = default_num_passes
        if "loop_config" in cfg["text_config"]:
            cfg["text_config"]["loop_config"]["num_passes"] = default_num_passes
            cfg["text_config"]["loop_config"]["is_varloop"] = True
            cfg["text_config"]["loop_config"]["supported_passes"] = [1, 2, 3, 4, 5, 6]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"Export complete in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--default-passes", type=int, default=3)
    args = ap.parse_args()
    export_model(Path(args.ckpt), Path(args.out), lora_rank=args.lora_rank, default_num_passes=args.default_passes)
