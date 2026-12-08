"""Comprehensive speed + intelligence benchmark for VarLoop oQ4e and oQ8e checkpoints."""
import asyncio
import json
import math
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from omlx.utils.model_loading import load_text_model
from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter
from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig

DATA_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("results/oq_eval_and_bench.json")

MODELS = [
    ("oQ4e", "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"),
    ("oQ8e", "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ8e"),
]


def set_loop_passes(model, num_passes: int):
    model.args.text.loop_config["num_passes"] = int(num_passes)
    model.model.args.loop_config["num_passes"] = int(num_passes)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def ngram_repetition_ratio(text: str, n: int = 4) -> float:
    toks = text.split()
    if len(toks) < n + 4:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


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
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def numbers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def greedy_generate(model, tokenizer, prompt_ids: list[int], max_new_tokens: int = 224) -> str:
    eos_id = getattr(model.args, "eos_token_id", 200006)
    eos_set = set(eos_id) if isinstance(eos_id, list) else {int(eos_id)}
    cache = model.make_cache()
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    gen = [int(tok.item())]
    if gen[-1] not in eos_set:
        for _ in range(max_new_tokens - 1):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            t = int(tok.item())
            gen.append(t)
            if t in eos_set:
                break
    del cache
    mx.clear_cache()
    return tokenizer.decode(gen, skip_special_tokens=False)


def bench_model_direct(label: str, model_path: str, suite: dict) -> dict:
    print(f"\n================ {label}: {model_path} ================", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load_text_model(model_path)
    mx.eval(model.parameters())
    load_sec = time.perf_counter() - t0
    active_gb = mx.get_active_memory() / 1e9
    print(f"[{label}] Loaded in {load_sec:.2f}s | active_mem={active_gb:.2f} GB", flush=True)

    res = {
        "load_sec": round(load_sec, 3),
        "active_mem_gb": round(active_gb, 3),
        "decode_b1": {},
        "prefill": {},
        "mcq": {},
        "mcq_loopcd": {},
        "nll_L3": {},
        "gsm8k": {},
    }

    prompt_text = (
        "Explain the physical and algorithmic reasons why sparse Mixture-of-Experts "
        "transformers with recurrent depth loops exhibit different memory bandwidth "
        "profiles during prefill versus autoregressive decode on Apple Silicon."
    )
    prompt_ids = tokenizer.encode(prompt_text)

    # 1. Batch=1 decode L=1..6
    print(f"[{label}] Batch=1 decode (128 tokens)...", flush=True)
    for L in [1, 2, 3, 4, 5, 6]:
        set_loop_passes(model, L)
        cache = model.make_cache()
        x = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(x, cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(tok)
        for _ in range(8):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
        n_gen = 128
        ts = time.perf_counter()
        for _ in range(n_gen):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
        dt = time.perf_counter() - ts
        tps = n_gen / dt
        res["decode_b1"][f"L{L}"] = {
            "tok_s": round(tps, 2),
            "ms_per_tok": round(1000 * dt / n_gen, 2),
            "speedup_vs_mps_L3": round(tps / 16.85, 2),
        }
        print(f"  L={L}: {tps:6.2f} tok/s ({1000*dt/n_gen:5.2f} ms/tok) | {tps/16.85:5.2f}x vs MPS", flush=True)
        del cache
        mx.clear_cache()

    # 2. Prefill L=1, 2, 3
    print(f"[{label}] Prefill...", flush=True)
    for L in [1, 2, 3]:
        set_loop_passes(model, L)
        res["prefill"][f"L{L}"] = {}
        for seq_len in [256, 1024]:
            ids = (prompt_ids * ((seq_len // len(prompt_ids)) + 2))[:seq_len]
            x = mx.array([ids], dtype=mx.int32)
            c = model.make_cache()
            mx.eval(model(x, cache=c))
            del c
            mx.clear_cache()
            times = []
            for _ in range(3):
                c = model.make_cache()
                ts = time.perf_counter()
                mx.eval(model(x, cache=c))
                times.append(time.perf_counter() - ts)
                del c
                mx.clear_cache()
            med = sorted(times)[1]
            res["prefill"][f"L{L}"][str(seq_len)] = {"tok_s": round(seq_len / med, 1), "ms": round(med * 1000, 1)}
            print(f"  L={L} seq={seq_len}: {seq_len/med:7.1f} tok/s ({med*1000:5.1f} ms)", flush=True)

    # 3. 90-Q STEM/CS/Physics/Logic MCQ across L=1..6
    print(f"[{label}] 90-Q MCQ evaluation (L=1..6)...", flush=True)
    letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    letter_mx = mx.array(letter_ids, dtype=mx.int32)
    mcqs = suite["mcqs"]
    mcq_inputs = []
    for q in mcqs:
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(q["choices"]))
        user_msg = (
            f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n"
            f"{q['question']}\n\n{opts}"
        )
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        p = p + "<|content_thinking|><|end_message|><|message_model|><|content_text|>The correct answer is "
        mcq_inputs.append((tokenizer.encode(p, add_special_tokens=False), q["answer_idx"]))

    for L in [1, 2, 3, 4, 5, 6]:
        set_loop_passes(model, L)
        ok = 0
        for ids, gold in mcq_inputs:
            x = mx.array([ids], dtype=mx.int32)
            logits = model(x)
            scores = logits[0, -1, letter_mx]
            pred = int(mx.argmax(scores).item())
            ok += int(pred == gold)
        acc = ok / len(mcq_inputs)
        res["mcq"][f"L{L}"] = {"accuracy": round(acc, 4), "correct": ok, "total": len(mcq_inputs)}
        print(f"  MCQ L={L}: {acc*100:5.1f}% ({ok}/{len(mcq_inputs)})", flush=True)

    # Also test LoopCD on L=2 and L=3!
    if hasattr(model, "enable_loopcd"):
        print(f"[{label}] 90-Q MCQ with LoopCD-Logits (L=2, L=3)...", flush=True)
        for L in [2, 3]:
            set_loop_passes(model, L)
            model.enable_loopcd(skip_thinking=False)
            ok = 0
            for ids, gold in mcq_inputs:
                x = mx.array([ids], dtype=mx.int32)
                logits = model(x)
                scores = logits[0, -1, letter_mx]
                pred = int(mx.argmax(scores).item())
                ok += int(pred == gold)
            acc = ok / len(mcq_inputs)
            res["mcq_loopcd"][f"L{L}"] = {"accuracy": round(acc, 4), "correct": ok, "total": len(mcq_inputs)}
            print(f"  MCQ L={L} + LoopCD: {acc*100:5.1f}% ({ok}/{len(mcq_inputs)})", flush=True)
            # Disable loopcd
            model.model._reference_visits = ()
            model.model._caches_thinking_flags = False

    # 4. NLL at L=3 across WikiText-2 / Math / Code
    print(f"[{label}] Held-out NLL at L=3...", flush=True)
    set_loop_passes(model, 3)
    dom_nll = {"wiki": 0.0, "math": 0.0, "code": 0.0}
    dom_cnt = {"wiki": 0, "math": 0, "code": 0}
    for p in suite["ppl_passages"]:
        ids = tokenizer.encode(p["text"], add_special_tokens=False)[:384]
        if len(ids) < 2:
            continue
        x = mx.array([ids], dtype=mx.int32)
        logits = model(x)[0, :-1, :].astype(mx.float32)
        labels = mx.array(ids[1:], dtype=mx.int32)
        ce = float(mx.sum(nn.losses.cross_entropy(logits, labels)).item())
        dom = p["domain"]
        dom_nll[dom] += ce
        dom_cnt[dom] += len(ids) - 1
    tot_nll = sum(dom_nll.values()) / max(sum(dom_cnt.values()), 1)
    res["nll_L3"] = {
        "overall_nll": round(tot_nll, 4),
        "by_domain": {d: round(dom_nll[d] / max(dom_cnt[d], 1), 4) for d in dom_nll},
    }
    print(f"  L=3 NLL: overall={tot_nll:.4f} | {res['nll_L3']['by_domain']}", flush=True)

    # 5. Greedy GSM8K (10 problems) across L=1..6
    print(f"[{label}] Greedy GSM8K (10 problems, L=1..6)...", flush=True)
    gsm_items = suite["gen_gsm"][:10]
    gsm_prompts = []
    for item in gsm_items:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Solve this math problem concisely and end with #### <number>.\n\n{item['question']}"}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        gsm_prompts.append((tokenizer.encode(p, add_special_tokens=False), item["gold"]))

    for L in [1, 2, 3, 4, 5, 6]:
        set_loop_passes(model, L)
        ok = 0
        reps = []
        for ids, gold in gsm_prompts:
            txt = greedy_generate(model, tokenizer, ids, max_new_tokens=224)
            pred = extract_number(txt)
            ok += int(numbers_match(pred, gold))
            reps.append(ngram_repetition_ratio(txt))
        degen = sum(1 for r in reps if r > 0.35) / len(reps)
        res["gsm8k"][f"L{L}"] = {
            "accuracy": round(ok / len(gsm_prompts), 3),
            "correct": ok,
            "total": len(gsm_prompts),
            "degen_rate": round(degen, 3),
        }
        print(f"  GSM8K L={L}: {ok}/{len(gsm_prompts)} ({100*ok/len(gsm_prompts):.0f}%) | degen={degen*100:.0f}%", flush=True)

    del model
    mx.clear_cache()
    return res


async def bench_dspark_depths(label: str, model_path: str) -> dict:
    print(f"\n--- [{label}] DSpark Speculative Depth Sweep (L=3) ---", flush=True)
    prompts = {
        "math_gsm8k": (
            "Solve step by step: A store sells notebooks for $4 each and pens for $1.50 each. "
            "Maya buys 7 notebooks and 12 pens. She pays with a $50 bill. How much change does she get?"
        ),
        "code_python": (
            "Write a clean, well-documented Python implementation of an LRU cache with O(1) get "
            "and put operations using a doubly linked list and dictionary, without using OrderedDict."
        ),
        "prose_tech": (
            "Write a concise technical explanation of how speculative decoding guarantees exact "
            "lossless output equivalence with the target autoregressive language model."
        ),
    }

    out_res = {"no_dspark": {}, "dspark_sweep": {}}
    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(model_path, scheduler_config=cfg)
    await eng.start()
    _ = await eng.generate("Hello!", max_tokens=16, temperature=0.0)

    baselines = {}
    for name, p in prompts.items():
        ts = time.perf_counter()
        o = await eng.generate(p, max_tokens=200, temperature=0.0)
        dt = time.perf_counter() - ts
        baselines[name] = o.text
        out_res["no_dspark"][name] = {"tokens": o.completion_tokens, "tok_s": round(o.completion_tokens / dt, 2)}
        print(f"  [{label} No-DSpark] {name:12s}: {o.completion_tokens/dt:6.2f} tok/s", flush=True)

    target = eng.prepare_dflash_target()
    for mode_label, depth, fixed in [
        ("adaptive_d7", 7, False),
        ("fixed_d5", 5, True),
        ("fixed_d4", 4, True),
        ("fixed_d3", 3, True),
    ]:
        drafter = load_inkling2_dspark_drafter(model_path, target, depth=depth, fixed=fixed)
        eng.set_dflash_drafter(drafter)
        _ = await eng.generate("Hello!", max_tokens=32, temperature=0.0)
        out_res["dspark_sweep"][mode_label] = {}
        for name, p in prompts.items():
            ts = time.perf_counter()
            o = await eng.generate(p, max_tokens=200, temperature=0.0)
            dt = time.perf_counter() - ts
            tps = o.completion_tokens / dt
            exact = o.text == baselines[name]
            out_res["dspark_sweep"][mode_label][name] = {
                "tokens": o.completion_tokens,
                "tok_s": round(tps, 2),
                "speedup_vs_no_dspark": round(tps / out_res["no_dspark"][name]["tok_s"], 2),
                "speedup_vs_mps_L3": round(tps / 16.85, 2),
                "exact_parity": exact,
            }
            print(
                f"  [{label} {mode_label:11s}] {name:12s}: {tps:6.2f} tok/s "
                f"({tps/16.85:4.2f}x MPS) | parity={exact}",
                flush=True,
            )

    await eng.stop()
    return out_res


def main():
    suite = json.loads(DATA_PATH.read_text())
    results = {}
    for label, path in MODELS:
        direct = bench_model_direct(label, path, suite)
        dspark = asyncio.run(bench_dspark_depths(label, path))
        results[label] = {"direct": direct, "dspark": dspark}
        OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved complete oQ4e/oQ8e results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
