"""
Transplant trained VarLoop BF16/F32 non-expert weights directly onto the original
18.8 GB NVFP4/MXFP8 checkpoint (Inkling-2-Mini-Heretic), producing a lossless
native-quantized Inkling-2-Mini-Heretic-VarLoop-NVFP4 checkpoint that runs
natively on Apple M5 Max Metal 4 via mlx-lm (PR #2086) and vLLM.

Because all 48 MoE expert tensors (40 NVFP4 + 8 MXFP8) were 100% frozen during
VarLoop training, keeping the original NVFP4/MXFP8 expert tensors introduces
ZERO additional quantization error!
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC_NVFP4 = Path("/Users/ryan/Models/Inkling-2-Mini-Heretic")
SRC_VARLOOP_BF16 = Path("/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-BF16")
DST_NVFP4 = Path("/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4")


def main():
    t0 = time.time()
    if DST_NVFP4.exists():
        shutil.rmtree(DST_NVFP4)
    DST_NVFP4.mkdir(parents=True, exist_ok=True)

    # Copy all auxiliary files from SRC_NVFP4 (including hf_quant_config.json, mtp.safetensors, tokenizer, etc.)
    for item in SRC_NVFP4.iterdir():
        if item.name in ("model-00001-of-00001.safetensors", "config.json", ".cache") or item.name.startswith("."):
            continue
        dst = DST_NVFP4 / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Copy config.json from SRC_NVFP4 and add is_varloop metadata
    cfg = json.loads((SRC_NVFP4 / "config.json").read_text())
    cfg["text_config"]["loop_config"]["is_varloop"] = True
    cfg["text_config"]["loop_config"]["supported_passes"] = [1, 2, 3, 4, 5, 6]
    (DST_NVFP4 / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # Build key -> shard map of SRC_VARLOOP_BF16 (note: save_pretrained saved in transformers format or original format?
    # Let's check exact key names in SRC_VARLOOP_BF16!)
    vl_idx = json.loads((SRC_VARLOOP_BF16 / "model.safetensors.index.json").read_text())["weight_map"]
    vl_shards = {}
    for k, s in vl_idx.items():
        vl_shards.setdefault(s, []).append(k)

    # Inspect SRC_NVFP4 keys vs SRC_VARLOOP_BF16 keys
    nv_st = SRC_NVFP4 / "model-00001-of-00001.safetensors"
    with safe_open(str(nv_st), framework="pt", device="cpu") as f_nv:
        nv_keys = set(f_nv.keys())

    vl_keys = set(vl_idx.keys())
    overlap = nv_keys & vl_keys
    print(f"SRC_NVFP4 keys: {len(nv_keys)} | SRC_VARLOOP_BF16 keys: {len(vl_keys)} | direct overlap: {len(overlap)}", flush=True)
    if len(overlap) < 500:
        # Show sample keys from each to map cleanly
        print("Sample NV keys:", sorted(nv_keys)[:10])
        print("Sample VL keys:", sorted(vl_keys)[:10])
        raise RuntimeError("Key naming conventions differ — need explicit reverse mapping!")

    # Load only the non-expert tensors from SRC_VARLOOP_BF16
    vl_tensors = {}
    for s, keys in vl_shards.items():
        wanted = [k for k in keys if k in nv_keys and ".mlp.experts." not in k]
        if not wanted:
            continue
        with safe_open(str(SRC_VARLOOP_BF16 / s), framework="pt", device="cpu") as f_vl:
            for k in wanted:
                vl_tensors[k] = f_vl.get_tensor(k)

    # Merge: take expert tensors from SRC_NVFP4, non-expert tensors from SRC_VARLOOP_BF16
    out_tensors = {}
    replaced = 0
    changed_count = 0
    kept_experts = 0
    with safe_open(str(nv_st), framework="pt", device="cpu") as f_nv:
        for k in f_nv.keys():
            if ".mlp.experts." in k:
                out_tensors[k] = f_nv.get_tensor(k)
                kept_experts += 1
            elif k in vl_tensors:
                orig = f_nv.get_tensor(k)
                new_t = vl_tensors[k].to(orig.dtype)
                assert orig.shape == new_t.shape, f"Shape mismatch for {k}: {orig.shape} vs {new_t.shape}"
                if not torch.equal(orig, new_t):
                    changed_count += 1
                out_tensors[k] = new_t
                replaced += 1
            else:
                out_tensors[k] = f_nv.get_tensor(k)

    print(
        f"Assembled {len(out_tensors)} tensors: kept_experts={kept_experts}, "
        f"replaced_from_varloop={replaced} (actually_modified={changed_count})",
        flush=True,
    )
    save_file(out_tensors, str(DST_NVFP4 / "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    print(f"Saved {DST_NVFP4} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
