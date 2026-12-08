"""Profile exact per-token bandwidth, component timing, and DIVERSE-prompt batched throughput on oQ4e."""
import json
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
DATA_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("results/oq4e_batched_and_profile.json")


def set_loop_passes(model, num_passes: int):
    model.args.text.loop_config["num_passes"] = int(num_passes)
    model.model.args.loop_config["num_passes"] = int(num_passes)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def build_diverse_prompts(tokenizer, suite, count: int, seq_len: int = 48) -> list[list[int]]:
    """Build `count` genuinely distinct tokenized prompts from MCQ + GSM8K + PPL passages."""
    texts = []
    for q in suite["mcqs"]:
        texts.append(q["question"] + " " + " ".join(q["choices"]))
    for g in suite["gen_gsm"]:
        texts.append(g["question"])
    for p in suite["ppl_passages"]:
        texts.append(p["text"])
    # Ensure we have `count` distinct prompts by slicing different offsets if count > len(texts)
    prompts = []
    for i in range(count):
        base = texts[i % len(texts)]
        prefix = f"Query #{i+1} [{['science','math','code','history','logic'][i%5]}]: "
        ids = tokenizer.encode(prefix + base, add_special_tokens=False)
        if len(ids) < seq_len:
            ids = (ids * ((seq_len // max(len(ids), 1)) + 2))[:seq_len]
        else:
            ids = ids[:seq_len]
        prompts.append(ids)
    # Verify uniqueness
    uniq = len({tuple(p) for p in prompts})
    assert uniq == count, f"Expected {count} unique prompts, got {uniq}"
    return prompts


def main():
    suite = json.loads(DATA_PATH.read_text())
    model, tokenizer = load_text_model(MODEL_PATH)
    mx.eval(model.parameters())

    # 1. Analytical byte footprint per token at L=1, 2, 3, 4
    def tensor_bytes(arr):
        return arr.nbytes

    def module_bytes(mod):
        tot = 0
        for _, v in mod.parameters().items():
            if isinstance(v, mx.array):
                tot += v.nbytes
            elif isinstance(v, dict):
                def _walk(d):
                    s = 0
                    for vv in d.values():
                        if isinstance(vv, mx.array):
                            s += vv.nbytes
                        elif isinstance(vv, dict):
                            s += _walk(vv)
                        elif isinstance(vv, list):
                            for item in vv:
                                if isinstance(item, dict):
                                    s += _walk(item)
                                elif isinstance(item, mx.array):
                                    s += item.nbytes
                    return s
                tot += _walk(v)
        return tot

    lm_head_mb = module_bytes(model.lm_head) / 1e6
    embed_mb = module_bytes(model.model.embed) / 1e6
    # Per-layer attn + active 8/128 experts bytes
    attn_bytes = [module_bytes(l.attn) for l in model.model.layers]
    exp_active_bytes = [module_bytes(l.mlp.experts) * (8.0 / 128.0) for l in model.model.layers]
    router_bytes = [module_bytes(l.mlp) - module_bytes(l.mlp.experts) for l in model.model.layers]

    bw_profile = {
        "lm_head_mb": round(lm_head_mb, 1),
        "embed_mb": round(embed_mb, 1),
        "per_depth_active_gb": {},
    }
    print(f"oQ4e lm_head={lm_head_mb:.1f} MB | embed={embed_mb:.1f} MB", flush=True)
    for L in [1, 2, 3, 4]:
        set_loop_passes(model, L)
        sched = model.model._schedule
        tot_attn = sum(attn_bytes[i] for i, _ in sched)
        tot_exp = sum(exp_active_bytes[i] for i, _ in sched)
        tot_other = sum(router_bytes[i] for i, _ in sched) + lm_head_mb * 1e6
        tot_gb = (tot_attn + tot_exp + tot_other) / 1e9
        sol_tps = 497.5 / tot_gb  # M5 Max 497.5 GB/s speed-of-light ceiling
        bw_profile["per_depth_active_gb"][f"L{L}"] = {
            "active_gb_per_tok": round(tot_gb, 3),
            "attn_gb": round(tot_attn / 1e9, 3),
            "active_experts_gb": round(tot_exp / 1e9, 3),
            "lm_head_and_misc_gb": round(tot_other / 1e9, 3),
            "dram_sol_tok_s_at_497_5_gbs": round(sol_tps, 1),
        }
        print(
            f"  L={L} ({len(sched):2d} visits): {tot_gb:.3f} GB/tok "
            f"(attn={tot_attn/1e9:.2f}, exp8={tot_exp/1e9:.2f}, lm_head={lm_head_mb/1e3:.2f}) "
            f"-> M5 Max DRAM speed-of-light = {sol_tps:.1f} tok/s",
            flush=True,
        )

    # 2. DIVERSE-prompt batched decode scaling: B=1, 4, 8, 16, 32, 64, 128 across L=1, 2, 3
    print("\n=== DIVERSE-Prompt Batched Decode on oQ4e (all rows distinct prompts) ===", flush=True)
    batched_res = {}
    for L in [1, 2, 3]:
        set_loop_passes(model, L)
        batched_res[f"L{L}"] = {}
        for B in [1, 4, 8, 16, 32, 64, 128]:
            try:
                prompts = build_diverse_prompts(tokenizer, suite, B, seq_len=48)
                x = mx.array(prompts, dtype=mx.int32)
                cache = model.make_cache()
                logits = model(x, cache=cache)
                tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                mx.eval(tok)

                # Warmup 4 steps
                for _ in range(4):
                    logits = model(tok, cache=cache)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)

                n_steps = 32 if B >= 64 else 48
                t0 = time.perf_counter()
                gen_first_row = []
                for _ in range(n_steps):
                    logits = model(tok, cache=cache)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)
                    gen_first_row.append(int(tok[0, 0].item()))
                dt = time.perf_counter() - t0
                agg_tps = (B * n_steps) / dt
                per_seq = n_steps / dt
                uniq_last = len({int(tok[i, 0].item()) for i in range(B)})
                batched_res[f"L{L}"][f"B{B}"] = {
                    "agg_tok_s": round(agg_tps, 1),
                    "per_seq_tok_s": round(per_seq, 2),
                    "speedup_vs_mps_L3": round(agg_tps / 16.85, 2),
                    "unique_last_tokens": uniq_last,
                }
                print(
                    f"  L={L} B={B:3d}: {agg_tps:7.1f} agg tok/s ({per_seq:6.2f}/seq) "
                    f"| {agg_tps/16.85:6.1f}x vs MPS BF16 L=3 | uniq_toks={uniq_last}/{B}",
                    flush=True,
                )
                del cache
                mx.clear_cache()
            except Exception as e:
                print(f"  L={L} B={B:3d}: ERROR ({e})", flush=True)
                batched_res[f"L{L}"][f"B{B}"] = {"error": str(e)}

    # 3. Prefill scaling: seq=256, 1024, 2048, 4096 at L=1, 2, 3
    print("\n=== Prefill Throughput on oQ4e ===", flush=True)
    prefill_res = {}
    base_ids = build_diverse_prompts(tokenizer, suite, 1, seq_len=4096)[0]
    for L in [1, 2, 3]:
        set_loop_passes(model, L)
        prefill_res[f"L{L}"] = {}
        for seq_len in [256, 1024, 2048, 4096]:
            x = mx.array([base_ids[:seq_len]], dtype=mx.int32)
            c = model.make_cache()
            mx.eval(model(x, cache=c))
            del c
            mx.clear_cache()
            times = []
            for _ in range(3):
                c = model.make_cache()
                t0 = time.perf_counter()
                mx.eval(model(x, cache=c))
                times.append(time.perf_counter() - t0)
                del c
                mx.clear_cache()
            med = sorted(times)[1]
            tps = seq_len / med
            prefill_res[f"L{L}"][str(seq_len)] = {
                "tok_s": round(tps, 1),
                "ms": round(med * 1000, 1),
                "speedup_vs_mps_prefill": round(tps / 525.5, 2),
            }
            print(f"  Prefill L={L} seq={seq_len:4d}: {tps:7.1f} tok/s ({med*1000:6.1f} ms) | {tps/525.5:5.2f}x vs MPS prefill", flush=True)

    full = {
        "bandwidth_profile": bw_profile,
        "diverse_batched_decode": batched_res,
        "prefill": prefill_res,
    }
    OUT_PATH.write_text(json.dumps(full, indent=2))
    print(f"\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
