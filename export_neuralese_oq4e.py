"""Merge trained MLX Neuralese v4 LoRA + VarLoop gates directly into our fast M5 Max oQ4e NAX checkpoint.

Produces `/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-oQ4e` (`16.9 GB`):
  - Exact untouched native NVFP4 core experts + 4-bit prelude/coda experts + 8-bit lm_head/embed
  - Merged 24-layer rank-32 attention LoRA cleanly folded into 8-bit NAX-aligned attention weights
  - Updated FP32 VarLoop loop_down, loop_gain_forget, loop_message.query
  - Preserves mtp.safetensors (DSpark) and vision tower!
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx

SRC_OQ4E = Path("/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e")
DST_OQ4E = Path("/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-oQ4e")


def lora_delta(weights: dict, prefix: str, scale: float) -> mx.array | None:
    ka = f"{prefix}.lora_a"
    kb = f"{prefix}.lora_b"
    if ka not in weights or kb not in weights:
        return None
    # MLXLoRALinear computes x @ lora_a @ lora_b * scale -> transposed Linear weight delta is (lora_a @ lora_b).T * scale
    a = weights[ka].astype(mx.float32)
    b = weights[kb].astype(mx.float32)
    return (a @ b).T * float(scale)


def deq_8bit(w, s, b, group_size=64, bits=8):
    return mx.dequantize(w, s, b, group_size=group_size, bits=bits, mode="affine").astype(mx.float32)


def req_8bit(w_fp32, group_size=64, bits=8):
    w_q, s, b = mx.quantize(w_fp32.astype(mx.bfloat16), group_size=group_size, bits=bits, mode="affine")
    return w_q, s, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="checkpoints/mlx_neuralese_v4_adaptive.safetensors")
    ap.add_argument("--lora-scale", type=float, default=2.0)  # alpha=64 / rank=32 = 2.0
    ap.add_argument("--dst", default=str(DST_OQ4E))
    args = ap.parse_args()

    t0 = time.perf_counter()
    dst = Path(args.dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    # Copy all non-shard metadata & bundled mtp.safetensors
    for f in SRC_OQ4E.iterdir():
        if f.is_file() and not re_is_model_shard(f.name):
            shutil.copy2(f, dst / f.name)

    adapter = mx.load(args.adapter)
    index = json.loads((SRC_OQ4E / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    shards = sorted(set(wmap.values()))

    # Group tensor keys by shard
    by_shard: dict[str, list[str]] = {s: [] for s in shards}
    for k, s in wmap.items():
        by_shard[s].append(k)

    # Load all tensors that we will modify across shards (clean & fast: only ~1.5 GB total!)
    # Actually process shard-by-shard, loading needed keys from each shard directly.
    full_layers = {5, 11, 17, 23}
    H = 2304
    Q_DIM = 24 * 128   # 3072
    KV_DIM = 8 * 128   # 1024
    R_DIM = 24 * 16    # 384

    merged_count = 0
    for shard_name in shards:
        tensors = dict(mx.load(str(SRC_OQ4E / shard_name)))
        keys_here = set(tensors.keys())

        for idx in range(24):
            pre = f"model.layers.{idx}."

            # 1. o_proj (present in every layer)
            op_w = pre + "attn.o_proj.weight"
            if op_w in keys_here:
                d_o = lora_delta(adapter, f"lora.l{idx}_o_proj", args.lora_scale)
                if d_o is not None:
                    w_fp = deq_8bit(tensors[op_w], tensors[pre + "attn.o_proj.scales"], tensors[pre + "attn.o_proj.biases"])
                    w_fp = w_fp + d_o
                    tensors[op_w], tensors[pre + "attn.o_proj.scales"], tensors[pre + "attn.o_proj.biases"] = req_8bit(w_fp)
                    merged_count += 1

            # 2. Sliding layer stacked attn.in_proj = [q(3072), k(1024), v(1024), r(384), gate(3072), sink(24)]
            ip_w = pre + "attn.in_proj.weight"
            if ip_w in keys_here:
                d_q = lora_delta(adapter, f"lora.l{idx}_q_proj", args.lora_scale)
                d_k = lora_delta(adapter, f"lora.l{idx}_k_proj", args.lora_scale)
                d_v = lora_delta(adapter, f"lora.l{idx}_v_proj", args.lora_scale)
                d_g = lora_delta(adapter, f"lora.l{idx}_gate_proj", args.lora_scale)
                if any(x is not None for x in (d_q, d_k, d_v, d_g)):
                    w_fp = deq_8bit(tensors[ip_w], tensors[pre + "attn.in_proj.scales"], tensors[pre + "attn.in_proj.biases"])
                    parts = [
                        w_fp[0:Q_DIM] + (d_q if d_q is not None else 0),
                        w_fp[Q_DIM : Q_DIM + KV_DIM] + (d_k if d_k is not None else 0),
                        w_fp[Q_DIM + KV_DIM : Q_DIM + 2 * KV_DIM] + (d_v if d_v is not None else 0),
                        w_fp[Q_DIM + 2 * KV_DIM : Q_DIM + 2 * KV_DIM + R_DIM],
                        w_fp[Q_DIM + 2 * KV_DIM + R_DIM : 2 * Q_DIM + 2 * KV_DIM + R_DIM] + (d_g if d_g is not None else 0),
                        w_fp[2 * Q_DIM + 2 * KV_DIM + R_DIM :],
                    ]
                    w_new = mx.concatenate(parts, axis=0)
                    tensors[ip_w], tensors[pre + "attn.in_proj.scales"], tensors[pre + "attn.in_proj.biases"] = req_8bit(w_new)
                    merged_count += 1

            # 3. Full-attention layers (5, 11, 17, 23): separate q_proj([q,r,gate,sink]), k_proj([k,dyn]), v_proj([v,dyn])
            qp_w = pre + "attn.q_proj.weight"
            if qp_w in keys_here:
                d_q = lora_delta(adapter, f"lora.l{idx}_q_proj", args.lora_scale)
                d_g = lora_delta(adapter, f"lora.l{idx}_gate_proj", args.lora_scale)
                if d_q is not None or d_g is not None:
                    w_fp = deq_8bit(tensors[qp_w], tensors[pre + "attn.q_proj.scales"], tensors[pre + "attn.q_proj.biases"])
                    parts = [
                        w_fp[0:Q_DIM] + (d_q if d_q is not None else 0),
                        w_fp[Q_DIM : Q_DIM + R_DIM],
                        w_fp[Q_DIM + R_DIM : 2 * Q_DIM + R_DIM] + (d_g if d_g is not None else 0),
                        w_fp[2 * Q_DIM + R_DIM :],
                    ]
                    tensors[qp_w], tensors[pre + "attn.q_proj.scales"], tensors[pre + "attn.q_proj.biases"] = req_8bit(mx.concatenate(parts, axis=0))
                    merged_count += 1

            for kv_name, lora_key in (("k_proj", "k_proj"), ("v_proj", "v_proj")):
                kv_w = pre + f"attn.{kv_name}.weight"
                if kv_w in keys_here:
                    d_kv = lora_delta(adapter, f"lora.l{idx}_{lora_key}", args.lora_scale)
                    if d_kv is not None:
                        w_fp = deq_8bit(tensors[kv_w], tensors[pre + f"attn.{kv_name}.scales"], tensors[pre + f"attn.{kv_name}.biases"])
                        w_new = mx.concatenate([w_fp[:KV_DIM] + d_kv, w_fp[KV_DIM:]], axis=0)
                        tensors[kv_w], tensors[pre + f"attn.{kv_name}.scales"], tensors[pre + f"attn.{kv_name}.biases"] = req_8bit(w_new)
                        merged_count += 1

            # 4. VarLoop loop_down, loop_gain_forget, loop_message.query (core layers 6..17)
            ld_k = pre + "loop_down"
            lgf_k = pre + "loop_gain_forget"
            if f"varloop_mods.l{idx}_q_message_gate.down_proj.weight" in adapter:
                if ld_k in keys_here:
                    downs = []
                    for mname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                        dw = adapter[f"varloop_mods.l{idx}_{mname}.down_proj.weight"].astype(mx.float32)
                        r = dw.shape[0]
                        downs.append(dw.reshape(r, 2, -1).transpose(1, 2, 0))
                    tensors[ld_k] = mx.stack(downs)
                    merged_count += 1
                if lgf_k in keys_here:
                    gates = []
                    for mname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                        gw = adapter[f"varloop_mods.l{idx}_{mname}.message_gate_proj.weight"].astype(mx.float32)
                        fw = adapter[f"varloop_mods.l{idx}_{mname}.forget_gate_proj.weight"].astype(mx.float32)
                        gates.append(mx.concatenate([gw.T, fw.T], axis=1))
                    tensors[lgf_k] = mx.stack(gates)
                    merged_count += 1

            lmq_k = pre + "loop_message.query"
            if lmq_k in keys_here and "varloop_mods.message_input.query" in adapter and 6 <= idx < 18:
                tensors[lmq_k] = adapter["varloop_mods.message_input.query"][idx - 6].astype(mx.float32)
                merged_count += 1

        mx.eval(tensors)
        mx.save_safetensors(str(dst / shard_name), tensors)
        print(f"  Wrote {shard_name} ({len(tensors)} tensors)", flush=True)

    # Tag config.json with neuralese metadata
    cfg_p = dst / "config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["neuralese_config"] = {
        "variant": "v4_adaptive_soft_neuralese",
        "top_m": 16,
        "temp": 0.45,
        "halt_prob_thresh": 0.50,
        "source_adapter": args.adapter,
    }
    cfg_p.write_text(json.dumps(cfg, indent=2))
    sz_gb = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e9
    print(f"Exported {dst} in {time.perf_counter()-t0:.1f}s | merged_groups={merged_count} | size={sz_gb:.2f} GB", flush=True)


def re_is_model_shard(name: str) -> bool:
    return name.startswith("model-") and name.endswith(".safetensors")


if __name__ == "__main__":
    main()
