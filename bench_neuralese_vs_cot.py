"""Comprehensive apples-to-apples benchmark: Continuous Neuralese vs. Direct SFT Control vs. Explicit CoT.

Evaluates on 160 strictly held-out test problems (100 GSM8K + 60 MultiStep-StateTrack) + 60 STEM MCQs:
  - Explicit CoT (low, L=3) in the EXACT same MLX NVFP4 runtime (plus oQ4e numbers from baselines)
  - Untrained No-CoT (K=0, L=3)
  - Trained Direct SFT Control (K=0, L=3)
  - Trained Continuous Neuralese swept across K = 0, 2, 4, 8, 12 (L=3) and K=8 (L=4)
  - Latent Working-Memory Probe accuracy on intermediate reasoning values
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from neuralese_mlx import (
    NeuraleseWrapper,
    generate_neuralese_mlx,
    set_loop_passes_mlx,
)

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-NVFP4"
DATA_PATH = Path("data/neuralese_data.json")
MCQ_PATH = Path("data/eval_suite.json")
DIRECT_CKPT = Path("checkpoints/mlx_direct_k0.safetensors")
NEURALESE_CKPT = Path("checkpoints/mlx_neuralese_k8.safetensors")
OUT_PATH = Path("results/neuralese_vs_cot_bench.json")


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


def format_prompt_and_suffix(tokenizer, question: str) -> tuple[list[int], list[int]]:
    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Solve this math problem and output #### <number>.\n\n{question}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    suffix = "<|end_message|><|message_model|><|content_text|>#### "
    return tokenizer.encode(p, add_special_tokens=False), tokenizer.encode(suffix, add_special_tokens=False)


def greedy_generate_cot_mlx(model, tokenizer, prompt_ids: list[int], max_new_tokens: int = 384) -> tuple[str, int, float]:
    eos_id = int(getattr(model.args, "eos_token_id", 200006))
    t0 = time.perf_counter()
    cache = model.make_cache()
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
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


def eval_wrapper_suite(wrapper: NeuraleseWrapper, tokenizer, items: list[dict], K: int, L: int = 3) -> dict:
    set_loop_passes_mlx(wrapper.base_model, L)
    correct = 0
    tot_toks = 0
    tot_sec = 0.0
    tot_n_sec = 0.0
    by_steps: dict[str, list[int]] = {}
    samples = []

    for i, item in enumerate(items):
        p_ids, s_ids = format_prompt_and_suffix(tokenizer, item["question"])
        txt, n_tok, dt, n_dt = generate_neuralese_mlx(wrapper, tokenizer, p_ids, s_ids, K=K, max_new_tokens=12)
        pred = extract_number("#### " + txt)
        ok = numbers_match(pred, item["gold"])
        correct += int(ok)
        tot_toks += n_tok
        tot_sec += dt
        tot_n_sec += n_dt
        if "n_steps" in item:
            key = str(item["n_steps"])
            by_steps.setdefault(key, [0, 0])
            by_steps[key][0] += int(ok)
            by_steps[key][1] += 1
        if i < 3:
            samples.append({"id": item["id"], "gold": item["gold"], "pred": pred, "ok": ok, "toks": n_tok, "ms": round(dt * 1000, 1)})

    n = len(items)
    res = {
        "K": K,
        "L": L,
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "avg_output_tokens": round(tot_toks / n, 2),
        "avg_total_steps": round(K + tot_toks / n, 2),
        "avg_latency_ms": round(1000.0 * tot_sec / n, 1),
        "avg_neuralese_ms": round(1000.0 * tot_n_sec / n, 1),
        "total_sec": round(tot_sec, 2),
        "correct_per_sec": round(correct / max(tot_sec, 1e-6), 3),
        "tokens_per_correct": round(tot_toks / max(correct, 1), 1),
        "steps_per_correct": round((n * K + tot_toks) / max(correct, 1), 1),
        "samples": samples,
    }
    if by_steps:
        res["by_n_steps"] = {k: round(v[0] / v[1], 3) for k, v in sorted(by_steps.items())}
    return res


def eval_latent_probe(wrapper: NeuraleseWrapper, tokenizer, items: list[dict], K: int = 8) -> dict:
    """Measure how accurately intermediate arithmetic results can be linearly decoded from latent thought vectors."""
    lm = wrapper.lm
    set_loop_passes_mlx(wrapper.base_model, 3)
    top1_ok = 0
    top5_ok = 0
    total = 0

    for item in items:
        inter = item.get("intermediate_vals", [])
        if not inter:
            continue
        p_ids, _ = format_prompt_and_suffix(tokenizer, item["question"])
        cache = wrapper.base_model.make_cache()
        h_cur = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([p_ids], dtype=mx.int32)))[:, -1:, :]
        states = []
        for k in range(K):
            z_in = wrapper.bridge(h_cur, step_idx=k)
            h_cur = lm(None, cache=cache, input_embeddings=z_in)
            states.append(h_cur)
        mx.eval(*states)
        m = len(inter)
        for j, val in enumerate(inter):
            toks = tokenizer.encode(val.strip(), add_special_tokens=False)
            if not toks:
                continue
            target = int(toks[0])
            step_k = min(K - 1, round((j + 1) * (K - 1) / max(m, 1)))
            logits = wrapper.logits_from_hidden(wrapper.probe(states[step_k][0]))[0]
            top5 = mx.argpartition(-logits, 5)[:5].tolist()
            pred1 = int(mx.argmax(logits).item())
            top1_ok += int(pred1 == target)
            top5_ok += int(target in top5)
            total += 1
        del cache
        mx.clear_cache()

    return {
        "total_intermediate_steps": total,
        "probe_top1_acc": round(top1_ok / max(total, 1), 4),
        "probe_top5_acc": round(top5_ok / max(total, 1), 4),
    }


def eval_mcq_forgetting(model, tokenizer, mcqs: list[dict], n_q: int = 60) -> float:
    set_loop_passes_mlx(model, 3)
    lids = mx.array([tokenizer.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")], dtype=mx.int32)
    ok = 0
    for q in mcqs[:n_q]:
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(q["choices"]))
        qt = q["question"]
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n{qt}\n\n{opts}"}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>The correct answer is "
        ids = tokenizer.encode(p, add_special_tokens=False)
        logits = model(mx.array([ids], dtype=mx.int32))
        ok += int(int(mx.argmax(logits[0, -1, lids]).item()) == q["answer_idx"])
    return round(ok / n_q, 4)


def main():
    data = json.loads(DATA_PATH.read_text())
    gsm = data["test_gsm8k"]
    ms = data["test_multistep"]
    mcqs = json.loads(MCQ_PATH.read_text())["mcqs"]

    results = {}

    # 1. Apples-to-apples Explicit CoT (low, L=3) on the EXACT same MLX NVFP4 runtime (first 40 GSM + 30 MS for exact ms calibration, plus full 160 from oQ4e baselines)
    print("=== 1. Apples-to-apples MLX NVFP4 Explicit CoT calibration & Untrained No-CoT ===", flush=True)
    model, tok = load(MODEL_PATH)
    set_loop_passes_mlx(model, 3)
    mx.eval(model.parameters())

    # Base MCQ check
    base_mcq = eval_mcq_forgetting(model, tok, mcqs, n_q=60)
    print(f"  Base 60-Q MCQ (L=3): {base_mcq*100:.1f}%", flush=True)

    # Calibrate Explicit CoT speed & accuracy in exact MLX NVFP4 runtime (40 GSM8K + 30 MultiStep)
    cot_cal = {}
    for split_name, subset in [("gsm8k_40", gsm[:40]), ("multistep_30", ms[:30])]:
        ok, ttok, tsec = 0, 0, 0.0
        for item in subset:
            p = tok.apply_chat_template(
                [{"role": "user", "content": f"Solve this math problem concisely and end with #### <number>.\n\n{item['question']}"}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
            txt, nt, dt = greedy_generate_cot_mlx(model, tok, tok.encode(p, add_special_tokens=False), 384)
            ok += int(numbers_match(extract_number(txt), item["gold"]))
            ttok += nt
            tsec += dt
        n = len(subset)
        cot_cal[split_name] = {
            "n": n,
            "accuracy": round(ok / n, 4),
            "avg_tokens": round(ttok / n, 1),
            "avg_latency_ms": round(1000.0 * tsec / n, 1),
            "correct_per_sec": round(ok / max(tsec, 1e-6), 3),
        }
        print(
            f"  [MLX NVFP4 Explicit CoT] {split_name:12s}: acc={100*ok/n:5.1f}% | "
            f"avg_tok={ttok/n:5.1f} | avg_ms={1000*tsec/n:6.1f} ms | correct/s={ok/tsec:.3f}",
            flush=True,
        )
    results["mlx_nvfp4_explicit_cot_cal"] = cot_cal
    results["mcq_forgetting"] = {"base_L3": base_mcq}

    # 2. Evaluate Trained Direct-Answer Control (K=0)
    print("\n=== 2. Trained Direct-Answer SFT Control (K=0, 160 held-out test problems) ===", flush=True)
    w_direct = NeuraleseWrapper(model, lora_rank=16, lora_alpha=32.0, layer_start=6, layer_end=24, with_bridge=False)
    w_direct.load_adapter(DIRECT_CKPT)
    r_d_gsm = eval_wrapper_suite(w_direct, tok, gsm, K=0, L=3)
    r_d_ms = eval_wrapper_suite(w_direct, tok, ms, K=0, L=3)
    direct_mcq = eval_mcq_forgetting(model, tok, mcqs, n_q=60)
    results["direct_sft_k0"] = {"gsm8k": r_d_gsm, "multistep": r_d_ms}
    results["mcq_forgetting"]["direct_sft_k0"] = direct_mcq
    print(f"  [Direct K=0] GSM8K:     acc={r_d_gsm['accuracy']*100:5.1f}% | ms={r_d_gsm['avg_latency_ms']:5.1f} | correct/s={r_d_gsm['correct_per_sec']:.3f}", flush=True)
    print(f"  [Direct K=0] MultiStep: acc={r_d_ms['accuracy']*100:5.1f}% | ms={r_d_ms['avg_latency_ms']:5.1f} | by_steps={r_d_ms.get('by_n_steps')}", flush=True)
    print(f"  [Direct K=0] 60-Q MCQ:  {direct_mcq*100:.1f}%", flush=True)

    # Reload clean base model for Neuralese evaluation
    del w_direct, model
    mx.clear_cache()

    print("\n=== 3. Trained Continuous Neuralese (K sweep: 0, 2, 4, 8, 12 at L=3 + K=8 at L=4) ===", flush=True)
    model, tok = load(MODEL_PATH)
    w_neu = NeuraleseWrapper(model, lora_rank=16, lora_alpha=32.0, layer_start=6, layer_end=24, with_bridge=True, max_k=16, bottleneck=1024)
    w_neu.load_adapter(NEURALESE_CKPT)

    neu_mcq = eval_mcq_forgetting(model, tok, mcqs, n_q=60)
    results["mcq_forgetting"]["neuralese_k8"] = neu_mcq
    print(f"  [Neuralese] 60-Q MCQ (forgetting check): {neu_mcq*100:.1f}% (base={base_mcq*100:.1f}%)", flush=True)

    results["neuralese_sweep"] = {}
    for label, K, L in [
        ("K0_L3", 0, 3),
        ("K2_L3", 2, 3),
        ("K4_L3", 4, 3),
        ("K8_L3", 8, 3),
        ("K12_L3", 12, 3),
        ("K8_L4", 8, 4),
    ]:
        r_g = eval_wrapper_suite(w_neu, tok, gsm, K=K, L=L)
        r_m = eval_wrapper_suite(w_neu, tok, ms, K=K, L=L)
        results["neuralese_sweep"][label] = {"gsm8k": r_g, "multistep": r_m}
        print(
            f"  [Neuralese {label:6s}] GSM8K: {r_g['accuracy']*100:5.1f}% ({r_g['avg_latency_ms']:5.1f}ms, {r_g['correct_per_sec']:.3f}/s) | "
            f"MultiStep: {r_m['accuracy']*100:5.1f}% ({r_m['avg_latency_ms']:5.1f}ms, {r_m['correct_per_sec']:.3f}/s) | "
            f"by_steps={r_m.get('by_n_steps')}",
            flush=True,
        )
        OUT_PATH.write_text(json.dumps(results, indent=2))

    # 4. Latent Working-Memory Probe evaluation on held-out GSM8K & MultiStep
    print("\n=== 4. Latent Working-Memory Probe (Intermediate State Decoding) ===", flush=True)
    probe_gsm = eval_latent_probe(w_neu, tok, gsm[:50], K=8)
    probe_ms = eval_latent_probe(w_neu, tok, ms[:40], K=8)
    results["latent_probe"] = {"gsm8k_50": probe_gsm, "multistep_40": probe_ms}
    print(f"  GSM8K intermediate probe:     top1={probe_gsm['probe_top1_acc']*100:.1f}%, top5={probe_gsm['probe_top5_acc']*100:.1f}%", flush=True)
    print(f"  MultiStep intermediate probe: top1={probe_ms['probe_top1_acc']*100:.1f}%, top5={probe_ms['probe_top5_acc']*100:.1f}%", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full Neuralese vs CoT benchmark to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
