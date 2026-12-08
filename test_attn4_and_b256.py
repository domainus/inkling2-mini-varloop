"""Test (1) B=256 diverse-prompt scaling on oQ4e, and (2) surgical 4-bit attn / 6-bit lm_head speed + intelligence ablation."""
import asyncio
import json
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from omlx.utils.model_loading import load_text_model

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
DATA_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("results/oq4e_b256_and_attn4_ablation.json")


def set_loop_passes(model, num_passes: int):
    model.args.text.loop_config["num_passes"] = int(num_passes)
    model.model.args.loop_config["num_passes"] = int(num_passes)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def build_diverse_prompts(tokenizer, suite, count: int, seq_len: int = 48) -> list[list[int]]:
    texts = [q["question"] + " " + " ".join(q["choices"]) for q in suite["mcqs"]]
    texts += [g["question"] for g in suite["gen_gsm"]]
    texts += [p["text"] for p in suite["ppl_passages"]]
    prompts = []
    for i in range(count):
        base = texts[i % len(texts)]
        prefix = f"Task #{i+1} [{['sci','math','code','hist','log','bio','phys'][i%7]}]: "
        ids = tokenizer.encode(prefix + base, add_special_tokens=False)
        if len(ids) < seq_len:
            ids = (ids * ((seq_len // max(len(ids), 1)) + 2))[:seq_len]
        else:
            ids = ids[:seq_len]
        prompts.append(ids)
    return prompts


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
    m = re.search(r"\\boxed\{([-+]?[\d,\.]+)\}", cleaned)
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


def requantize_qlinear(mod: nn.QuantizedLinear, new_bits: int, new_group: int = 64) -> nn.QuantizedLinear:
    w_fp = mx.dequantize(mod.weight, mod.scales, mod.biases, mod.group_size, mod.bits, mode=mod.mode)
    lin = nn.Linear(w_fp.shape[1], w_fp.shape[0], bias=hasattr(mod, "bias") and mod.bias is not None)
    lin.weight = w_fp
    if hasattr(mod, "bias") and mod.bias is not None:
        lin.bias = mod.bias
    ql = nn.QuantizedLinear.from_linear(lin, group_size=new_group, bits=new_bits, mode="affine")
    mx.eval(ql.parameters())
    return ql


def main():
    suite = json.loads(DATA_PATH.read_text())
    model, tokenizer = load_text_model(MODEL_PATH)
    mx.eval(model.parameters())

    res = {"b256_oq4e": {}, "attn4_lmhead6_ablation": {}}

    # 1. Test B=256 diverse-prompt decode on oQ4e at L=1, 2, 3
    print("=== oQ4e B=256 Diverse-Prompt Batched Decode ===", flush=True)
    for L in [1, 2, 3]:
        set_loop_passes(model, L)
        for B in [192, 256]:
            try:
                prompts = build_diverse_prompts(tokenizer, suite, B, seq_len=48)
                x = mx.array(prompts, dtype=mx.int32)
                cache = model.make_cache()
                logits = model(x, cache=cache)
                tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                mx.eval(tok)
                for _ in range(3):
                    logits = model(tok, cache=cache)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)
                n_steps = 24
                t0 = time.perf_counter()
                for _ in range(n_steps):
                    logits = model(tok, cache=cache)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)
                dt = time.perf_counter() - t0
                agg = (B * n_steps) / dt
                per_seq = n_steps / dt
                uniq = len({int(tok[i, 0].item()) for i in range(B)})
                res["b256_oq4e"][f"L{L}_B{B}"] = {
                    "agg_tok_s": round(agg, 1),
                    "per_seq_tok_s": round(per_seq, 2),
                    "speedup_vs_mps_L3": round(agg / 16.85, 2),
                    "unique_last_tokens": uniq,
                }
                print(f"  L={L} B={B}: {agg:7.1f} agg tok/s ({per_seq:5.2f}/seq) | {agg/16.85:6.1f}x vs MPS | uniq={uniq}/{B}", flush=True)
                del cache
                mx.clear_cache()
            except Exception as e:
                print(f"  L={L} B={B}: ERROR {e}", flush=True)
                res["b256_oq4e"][f"L{L}_B{B}"] = {"error": str(e)}

    # 2. Surgical ablation: re-quantize attn in_proj/o_proj from 8-bit -> 4-bit AND lm_head from 8-bit -> 4-bit (in-memory!)
    print("\n=== Ablation: 4-bit attn + 4-bit lm_head (keeping native NVFP4 experts & FP32 loop gates) ===", flush=True)
    for layer in model.model.layers:
        for attr in ("in_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
            sub = getattr(layer.attn, attr, None)
            if isinstance(sub, nn.QuantizedLinear):
                setattr(layer.attn, attr, requantize_qlinear(sub, new_bits=4, new_group=64))
    if isinstance(model.lm_head, nn.QuantizedLinear):
        model.lm_head = requantize_qlinear(model.lm_head, new_bits=4, new_group=64)
    mx.eval(model.parameters())
    active_gb = mx.get_active_memory() / 1e9
    print(f"Re-quantized in-memory! active_mem={active_gb:.2f} GB", flush=True)

    # Measure B=1 decode speed L=1..4
    prompt_ids = tokenizer.encode(
        "Explain the physical and algorithmic reasons why sparse Mixture-of-Experts "
        "transformers with recurrent depth loops exhibit different memory bandwidth profiles."
    )
    ab = {"active_mem_gb": round(active_gb, 3), "decode_b1": {}, "mcq": {}, "nll_L3": {}, "gsm8k_L3_L4": {}}
    for L in [1, 2, 3, 4]:
        set_loop_passes(model, L)
        c = model.make_cache()
        logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=c)
        tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(tok)
        for _ in range(8):
            logits = model(tok, cache=c)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
        n_gen = 128
        t0 = time.perf_counter()
        for _ in range(n_gen):
            logits = model(tok, cache=c)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
        dt = time.perf_counter() - t0
        tps = n_gen / dt
        ab["decode_b1"][f"L{L}"] = {"tok_s": round(tps, 2), "ms_per_tok": round(1000 * dt / n_gen, 2), "speedup_vs_mps": round(tps / 16.85, 2)}
        print(f"  [Attn4+Head4] L={L}: {tps:6.2f} tok/s ({1000*dt/n_gen:5.2f} ms/tok) | {tps/16.85:5.2f}x vs MPS", flush=True)
        del c
        mx.clear_cache()

    # Check intelligence: 90-Q MCQ L=2, 3, 4 + Wiki NLL L=3 + GSM8K L=3, 4
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    letter_mx = mx.array(letter_ids, dtype=mx.int32)
    mcq_inputs = []
    for q in suite["mcqs"]:
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(q["choices"]))
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n{q['question']}\n\n{opts}"}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>The correct answer is "
        mcq_inputs.append((tokenizer.encode(p, add_special_tokens=False), q["answer_idx"]))

    for L in [2, 3, 4]:
        set_loop_passes(model, L)
        ok = 0
        for ids, gold in mcq_inputs:
            logits = model(mx.array([ids], dtype=mx.int32))
            ok += int(int(mx.argmax(logits[0, -1, letter_mx]).item()) == gold)
        ab["mcq"][f"L{L}"] = {"accuracy": round(ok / 90, 4), "correct": ok}
        print(f"  [Attn4+Head4] MCQ L={L}: {100*ok/90:5.1f}% ({ok}/90)", flush=True)

    # NLL L=3
    set_loop_passes(model, 3)
    dom_nll = {"wiki": 0.0, "math": 0.0, "code": 0.0}
    dom_cnt = {"wiki": 0, "math": 0, "code": 0}
    for p in suite["ppl_passages"]:
        ids = tokenizer.encode(p["text"], add_special_tokens=False)[:384]
        logits = model(mx.array([ids], dtype=mx.int32))[0, :-1, :].astype(mx.float32)
        labels = mx.array(ids[1:], dtype=mx.int32)
        dom_nll[p["domain"]] += float(mx.sum(nn.losses.cross_entropy(logits, labels)).item())
        dom_cnt[p["domain"]] += len(ids) - 1
    ab["nll_L3"] = {
        "overall": round(sum(dom_nll.values()) / sum(dom_cnt.values()), 4),
        "by_domain": {d: round(dom_nll[d] / dom_cnt[d], 4) for d in dom_nll},
    }
    print(f"  [Attn4+Head4] NLL L=3: {ab['nll_L3']}", flush=True)

    # GSM8K L=3, 4
    eos_id = int(getattr(model.args, "eos_token_id", 200006))
    for L in [3, 4]:
        set_loop_passes(model, L)
        ok = 0
        for item in suite["gen_gsm"][:10]:
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Solve this math problem concisely and end with #### <number>.\n\n{item['question']}"}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
            ids = tokenizer.encode(p, add_special_tokens=False)
            c = model.make_cache()
            logits = model(mx.array([ids], dtype=mx.int32), cache=c)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            gen = [int(tok.item())]
            if gen[-1] != eos_id:
                for _ in range(223):
                    logits = model(tok, cache=c)
                    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
                    mx.eval(tok)
                    t = int(tok.item())
                    gen.append(t)
                    if t == eos_id:
                        break
            del c
            mx.clear_cache()
            txt = tokenizer.decode(gen, skip_special_tokens=False)
            ok += int(numbers_match(extract_number(txt), item["gold"]))
        ab["gsm8k_L3_L4"][f"L{L}"] = {"accuracy": round(ok / 10, 3), "correct": ok}
        print(f"  [Attn4+Head4] GSM8K L={L}: {ok}/10 ({ok*10}%)", flush=True)

    res["attn4_lmhead6_ablation"] = ab
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
