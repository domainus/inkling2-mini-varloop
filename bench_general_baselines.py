"""Benchmark Untrained No-CoT, Terse Symbolic CoT, Full Explicit CoT (oQ4e) + v1 Neuralese across all 490 held-out problems."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

SUITE_PATH = Path("data/general_neuralese_suite.json")
OUT_PATH = Path("results/general_neuralese_baselines.json")
OQ4E_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"


def extract_answer(text: str, answer_type: str) -> str | None:
    cleaned = text
    # Strip trailing sampling/control markers before isolating final answer segment
    for stop_tok in ("<|content_model_end_sampling|>", "<|end_of_text|>", "<|eot_id|>"):
        cleaned = cleaned.replace(stop_tok, "")
    # If there is a thinking block followed by a final text block, take the final text block
    if "<|content_text|>" in cleaned:
        cleaned = cleaned.split("<|content_text|>")[-1]
    elif "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    cleaned = cleaned.split("<|end_message|>")[0].strip()
    if not cleaned:
        cleaned = re.sub(r"<\|[^>]+\|>", " ", text).strip()

    if answer_type == "number":
        m = re.search(r"####\s*([-+]?[\d,\.]+)", cleaned)
        if m:
            return m.group(1).replace(",", "").rstrip(".")
        m = re.search(r"\\boxed\{([-+]?[\d,\.]+)\}", cleaned)
        if m:
            return m.group(1).replace(",", "").rstrip(".")
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
        return nums[-1].replace(",", "").rstrip(".") if nums else None
    elif answer_type == "letter":
        m = re.search(r"####\s*([A-Ea-e])\b", cleaned)
        if m:
            return m.group(1).upper()
        m = re.search(r"^\s*([A-Ea-e])\b", cleaned)
        if m:
            return m.group(1).upper()
        ms = re.findall(r"\b([A-E])\b", cleaned)
        return ms[-1].upper() if ms else None
    else:  # exact_word (True/False, Name, Direction)
        m = re.search(r"####\s*([A-Za-z]+)", cleaned)
        if m:
            return m.group(1).strip()
        toks = re.findall(r"[A-Za-z]+", cleaned)
        return toks[-1].strip() if toks else None


def answers_match(pred: str | None, gold: str, answer_type: str) -> bool:
    if pred is None:
        return False
    if answer_type == "number":
        try:
            return abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            return pred.strip() == gold.strip()
    return pred.strip().lower() == gold.strip().lower()


def greedy_gen_omlx(model, tok, ids: list[int], max_tok: int) -> tuple[str, int, float]:
    eos_ids = {int(getattr(model.args, "eos_token_id", 200006)), 200006, 200007}
    t0 = time.perf_counter()
    c = model.make_cache()
    t = mx.argmax(model(mx.array([ids], dtype=mx.int32), cache=c)[:, -1, :], axis=-1, keepdims=True)
    mx.eval(t)
    gen = [int(t.item())]
    if gen[-1] not in eos_ids:
        for _ in range(max_tok - 1):
            t = mx.argmax(model(t, cache=c)[:, -1, :], axis=-1, keepdims=True)
            mx.eval(t)
            v = int(t.item())
            gen.append(v)
            if v in eos_ids:
                break
    dt = time.perf_counter() - t0
    del c
    mx.clear_cache()
    return tok.decode(gen, skip_special_tokens=False), len(gen), dt


def run_suite_mode(model, tok, suite_test: dict, mode: str) -> dict:
    res = {}
    tot_ok, tot_n, tot_tok, tot_sec = 0, 0, 0, 0.0
    for domain, items in suite_test.items():
        ok, d_tok, d_sec = 0, 0, 0.0
        for it in items:
            q = it["question"]
            atype = it["answer_type"]
            if mode == "nocot":
                p = tok.apply_chat_template(
                    [{"role": "user", "content": f"Output ONLY the final answer with no explanation.\n\n{q}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>#### "
                max_t = 10
            elif mode == "terse_cot":
                p = tok.apply_chat_template(
                    [{"role": "user", "content": f"Solve using ONLY terse equations or brief symbolic steps (no prose), then end with #### <answer>.\n\n{q}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>"
                max_t = 96
            elif mode == "full_cot":
                p = tok.apply_chat_template(
                    [{"role": "user", "content": f"Solve carefully and end with #### <answer>.\n\n{q}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="low",
                )
                max_t = 320
            else:
                raise ValueError(mode)

            txt, nt, dt = greedy_gen_omlx(model, tok, tok.encode(p, add_special_tokens=False), max_t)
            src = ("#### " + txt) if mode == "nocot" else txt
            pred = extract_answer(src, atype)
            ok += int(answers_match(pred, it["gold"], atype))
            d_tok += nt
            d_sec += dt

        n = len(items)
        tot_ok += ok
        tot_n += n
        tot_tok += d_tok
        tot_sec += d_sec
        res[domain] = {
            "n": n,
            "correct": ok,
            "accuracy": round(ok / n, 4),
            "avg_tokens": round(d_tok / n, 1),
            "avg_ms": round(1000.0 * d_sec / n, 1),
            "correct_per_sec": round(ok / max(d_sec, 1e-6), 3),
        }
        print(
            f"  [{mode:9s}] {domain:16s}: {100*ok/n:5.1f}% ({ok:2d}/{n:3d}) | "
            f"tok={d_tok/n:5.1f} | {1000*d_sec/n:6.1f}ms | {ok/max(d_sec,1e-6):.3f} ok/s",
            flush=True,
        )
    res["_overall"] = {
        "n": tot_n,
        "correct": tot_ok,
        "accuracy": round(tot_ok / tot_n, 4),
        "macro_accuracy": round(sum(res[d]["accuracy"] for d in suite_test) / len(suite_test), 4),
        "avg_tokens": round(tot_tok / tot_n, 1),
        "avg_ms": round(1000.0 * tot_sec / tot_n, 1),
        "correct_per_sec": round(tot_ok / max(tot_sec, 1e-6), 3),
    }
    print(
        f"  >>> [{mode:9s}] OVERALL: micro={res['_overall']['accuracy']*100:.1f}% "
        f"macro={res['_overall']['macro_accuracy']*100:.1f}% | tok={res['_overall']['avg_tokens']} | "
        f"ms={res['_overall']['avg_ms']} | ok/s={res['_overall']['correct_per_sec']}",
        flush=True,
    )
    return res


def main():
    suite = json.loads(SUITE_PATH.read_text())["test"]
    model, tok = load_text_model(OQ4E_PATH)
    mx.eval(model.parameters())
    _ = greedy_gen_omlx(model, tok, tok.encode("Hi"), 4)

    out = {}
    for mode in ["nocot", "terse_cot"]:
        print(f"\n=== Baseline (oQ4e L=3): {mode} (all 490 problems) ===", flush=True)
        out[mode] = run_suite_mode(model, tok, suite, mode)
        OUT_PATH.write_text(json.dumps(out, indent=2))
    # Full CoT on 210 stratified problems (30 per domain) for crisp comparison in ~3 min
    sub_suite = {k: v[:30] for k, v in suite.items()}
    print("\n=== Baseline (oQ4e L=3): full_cot (210 stratified problems, 30/domain) ===", flush=True)
    out["full_cot"] = run_suite_mode(model, tok, sub_suite, "full_cot")
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved general baselines to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
