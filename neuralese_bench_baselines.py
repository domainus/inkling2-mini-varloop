"""Benchmark Explicit CoT (low / medium) vs. Untrained No-CoT (L=3, L=6) on 160 held-out test problems."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
DATA_PATH = Path("data/neuralese_data.json")
OUT_PATH = Path("results/neuralese_baselines.json")


def set_loop_passes(model, L: int):
    model.args.text.loop_config["num_passes"] = int(L)
    model.model.args.loop_config["num_passes"] = int(L)
    model.model._schedule = tuple(model.model.args.layer_schedule())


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


def greedy_generate(model, tokenizer, prompt_ids: list[int], max_new_tokens: int) -> tuple[str, int, float]:
    eos_id = int(getattr(model.args, "eos_token_id", 200006))
    t0 = time.perf_counter()
    cache = model.make_cache()
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    gen = [int(tok.item())]
    if gen[-1] != eos_id:
        for _ in range(max_new_tokens - 1):
            logits = model(tok, cache=cache)
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            t = int(tok.item())
            gen.append(t)
            if t == eos_id:
                break
    dt = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return tokenizer.decode(gen, skip_special_tokens=False), len(gen), dt


def eval_mode(model, tokenizer, items: list[dict], mode: str, L: int, max_tokens: int) -> dict:
    set_loop_passes(model, L)
    correct = 0
    total_toks = 0
    total_sec = 0.0
    samples = []

    for i, item in enumerate(items):
        q = item["question"]
        if mode == "cot_low":
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Solve this math problem concisely and end with #### <number>.\n\n{q}"}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
        elif mode == "cot_med":
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Solve this math problem step by step and end with #### <number>.\n\n{q}"}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="medium",
            )
        elif mode == "nocot_direct":
            p = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Give ONLY the final numeric answer as #### <number>.\n\n{q}"}],
                tokenize=False,
                add_generation_prompt=True,
            ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>#### "
        else:
            raise ValueError(mode)

        ids = tokenizer.encode(p, add_special_tokens=False)
        txt, n_tok, dt = greedy_generate(model, tokenizer, ids, max_new_tokens=max_tokens)
        pred_src = ("#### " + txt) if mode == "nocot_direct" else txt
        pred = extract_number(pred_src)
        ok = numbers_match(pred, item["gold"])
        correct += int(ok)
        total_toks += n_tok
        total_sec += dt
        if i < 3:
            samples.append({"id": item["id"], "gold": item["gold"], "pred": pred, "ok": ok, "toks": n_tok, "ms": round(dt * 1000, 1), "text": txt[:140]})

    n = len(items)
    acc = correct / n
    avg_tok = total_toks / n
    avg_ms = 1000.0 * total_sec / n
    correct_per_sec = correct / max(total_sec, 1e-6)
    toks_per_correct = total_toks / max(correct, 1)
    return {
        "mode": mode,
        "L": L,
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "avg_tokens": round(avg_tok, 1),
        "avg_latency_ms": round(avg_ms, 1),
        "total_sec": round(total_sec, 2),
        "correct_per_sec": round(correct_per_sec, 3),
        "tokens_per_correct": round(toks_per_correct, 1),
        "samples": samples,
    }


def main():
    data = json.loads(DATA_PATH.read_text())
    gsm = data["test_gsm8k"]
    ms = data["test_multistep"]

    model, tokenizer = load_text_model(MODEL_PATH)
    mx.eval(model.parameters())
    # Warmup
    _ = greedy_generate(model, tokenizer, tokenizer.encode("Hello"), 8)

    configs = [
        ("nocot_L3", "nocot_direct", 3, 16),
        ("nocot_L6", "nocot_direct", 6, 16),
        ("cot_low_L3", "cot_low", 3, 384),
        ("cot_med_L3", "cot_med", 3, 512),
    ]

    results = {}
    for label, mode, L, max_tok in configs:
        print(f"\n=== Running baseline: {label} ===", flush=True)
        r_gsm = eval_mode(model, tokenizer, gsm, mode, L, max_tok)
        print(
            f"  GSM8K (100):     acc={r_gsm['accuracy']*100:5.1f}% ({r_gsm['correct']:2d}/100) | "
            f"avg_tok={r_gsm['avg_tokens']:5.1f} | avg_ms={r_gsm['avg_latency_ms']:6.1f} ms | "
            f"correct/s={r_gsm['correct_per_sec']:.3f}",
            flush=True,
        )
        r_ms = eval_mode(model, tokenizer, ms, mode, L, max_tok)
        print(
            f"  MultiStep (60):  acc={r_ms['accuracy']*100:5.1f}% ({r_ms['correct']:2d}/60)  | "
            f"avg_tok={r_ms['avg_tokens']:5.1f} | avg_ms={r_ms['avg_latency_ms']:6.1f} ms | "
            f"correct/s={r_ms['correct_per_sec']:.3f}",
            flush=True,
        )
        results[label] = {"gsm8k": r_gsm, "multistep": r_ms}
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print(f"\nSaved baselines to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
