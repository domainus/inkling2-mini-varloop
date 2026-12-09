"""Build strictly disjoint train & held-out test datasets for Neuralese vs. Explicit CoT benchmarking.

Train:
  - 2,200 GSM8K train problems (with parsed CoT steps + <<expr=val>> intermediate results)
  - 800 synthetic MultiStep-StateTrack problems (3..6 sequential arithmetic/state steps)
Held-out Test:
  - 100 GSM8K test problems (strictly from openai/gsm8k 'test' split)
  - 60 synthetic MultiStep-StateTrack problems (20 x 3-step, 20 x 4-step, 20 x 5-6 step)
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from datasets import load_dataset

OUT_PATH = Path("data/neuralese_data.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def parse_gsm8k_item(item: dict, idx: int) -> dict:
    raw = item["answer"]
    parts = raw.split("####")
    cot = parts[0].strip()
    gold = parts[-1].strip().replace(",", "")
    # Extract intermediate computed results inside <<expr=val>>
    inter_vals = [m.replace(",", "").strip() for m in re.findall(r"<<[^=>]+=([^>]+)>>", cot)]
    # Clean sentences
    steps = [s.strip() for s in cot.split("\n") if s.strip()]
    return {
        "id": f"gsm_{idx}",
        "domain": "gsm8k",
        "question": item["question"].strip(),
        "cot": cot,
        "steps": steps,
        "intermediate_vals": inter_vals,
        "gold": gold,
    }


def make_multistep_problem(rng: random.Random, n_steps: int, idx: int, split: str) -> dict:
    """Generate a deterministic multi-step working-memory arithmetic & variable-tracking problem."""
    templates = [
        ("warehouse", "boxes", ["adds", "ships out", "doubles", "receives a batch of"]),
        ("bakery", "cupcakes", ["bakes", "sells", "doubles", "adds"]),
        ("library", "books", ["acquires", "lends out", "doubles", "adds"]),
        ("arcade", "tokens", ["earns", "spends", "doubles", "finds"]),
        ("garden", "seeds", ["plants", "gives away", "doubles", "buys"]),
    ]
    place, noun, _ = rng.choice(templates)
    start = rng.randint(12, 48)
    val = start
    clauses = [f"A {place} starts with {start} {noun}."]
    cot_lines = [f"Start: {start}."]
    inter_vals = [str(start)]

    for s in range(n_steps):
        # Pick operation keeping numbers cleanly bounded & integer
        ops = ["add", "sub", "mul_small", "add_mul"]
        if val > 180:
            ops = ["sub", "div2_or_sub", "add"]
        elif val < 15:
            ops = ["add", "mul_small"]
        op = rng.choice(ops)

        if op == "add":
            k = rng.randint(7, 39)
            nxt = val + k
            clauses.append(f"Step {s+1}: {k} more {noun} arrive.")
            cot_lines.append(f"Step {s+1}: {val} + {k} = <<{val}+{k}={nxt}>>{nxt}.")
            val = nxt
        elif op == "sub":
            k = rng.randint(5, min(35, max(6, val - 4)))
            nxt = val - k
            clauses.append(f"Step {s+1}: {k} {noun} are removed.")
            cot_lines.append(f"Step {s+1}: {val} - {k} = <<{val}-{k}={nxt}>>{nxt}.")
            val = nxt
        elif op == "mul_small":
            m = rng.choice([2, 3])
            nxt = val * m
            clauses.append(f"Step {s+1}: The count is multiplied by {m}.")
            cot_lines.append(f"Step {s+1}: {val} * {m} = <<{val}*{m}={nxt}>>{nxt}.")
            val = nxt
        elif op == "div2_or_sub":
            if val % 2 == 0:
                nxt = val // 2
                clauses.append(f"Step {s+1}: Half of the {noun} are removed.")
                cot_lines.append(f"Step {s+1}: {val} / 2 = <<{val}/2={nxt}>>{nxt}.")
                val = nxt
            else:
                k = rng.randint(11, 45)
                nxt = val - k
                clauses.append(f"Step {s+1}: {k} {noun} are removed.")
                cot_lines.append(f"Step {s+1}: {val} - {k} = <<{val}-{k}={nxt}>>{nxt}.")
                val = nxt
        else:  # add_mul: two sub-items
            a = rng.randint(2, 6)
            b = rng.randint(3, 9)
            nxt = val + a * b
            clauses.append(f"Step {s+1}: {a} crates of {b} {noun} each are added.")
            cot_lines.append(f"Step {s+1}: {val} + {a}*{b} = {val} + {a*b} = <<{val}+{a*b}={nxt}>>{nxt}.")
            val = nxt

        inter_vals.append(str(val))

    question = " ".join(clauses) + f" How many {noun} are there at the end?"
    return {
        "id": f"ms_{split}_{idx}",
        "domain": "multistep",
        "n_steps": n_steps,
        "question": question,
        "cot": "\n".join(cot_lines),
        "steps": cot_lines,
        "intermediate_vals": inter_vals[1:],  # post-step states
        "gold": str(val),
    }


def main():
    rng = random.Random(42)
    ds = load_dataset("openai/gsm8k", "main")

    # Train: 2,400 GSM8K train + 800 MultiStep (3..6 steps)
    gsm_train_all = [parse_gsm8k_item(ds["train"][i], i) for i in range(len(ds["train"]))]
    rng.shuffle(gsm_train_all)
    gsm_train = gsm_train_all[:2400]

    ms_train = []
    for i in range(800):
        n_steps = [3, 4, 5, 6][i % 4]
        ms_train.append(make_multistep_problem(rng, n_steps, i, "train"))

    train = gsm_train + ms_train
    rng.shuffle(train)

    # Held-out test: 100 GSM8K test + 60 MultiStep test (strictly disjoint RNG seed!)
    rng_test = random.Random(99991)
    gsm_test_indices = list(range(len(ds["test"])))
    rng_test.shuffle(gsm_test_indices)
    gsm_test = [parse_gsm8k_item(ds["test"][i], i) for i in gsm_test_indices[:100]]

    ms_test = []
    for i in range(60):
        n_steps = [3, 4, 5, 6][i % 4]
        ms_test.append(make_multistep_problem(rng_test, n_steps, i, "test"))

    payload = {
        "train": train,
        "test_gsm8k": gsm_test,
        "test_multistep": ms_test,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(
        f"Saved {OUT_PATH}: train={len(train)} (gsm={len(gsm_train)}, ms={len(ms_train)}), "
        f"test_gsm8k={len(gsm_test)}, test_multistep={len(ms_test)}"
    )
    print("Sample MultiStep:", ms_test[0]["question"], "->", ms_test[0]["gold"], "| inter:", ms_test[0]["intermediate_vals"])


if __name__ == "__main__":
    main()
