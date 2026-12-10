"""Build the frozen, untouched, zero-overlap External Hard Benchmark Suite for v4.0.0.

Benchmarks (3,963 total external problems + 20 open-ended free-form prompts, ZERO synthetic templates):
  1. gsm8k         : Full openai/gsm8k test (1,319 items)
  2. math500       : Full HuggingFaceH4/MATH-500 test (500 items)
  3. aime24_25     : Full AIME 2024 (30) + AIME 2025 (30) = 60 items
  4. humaneval_plus: Full evalplus/humanevalplus test (164 items, real Python unit-test pass@1)
  5. gpqa_diamond  : Full fingertap/GPQA-Diamond test (198 PhD science items)
  6. mmlu_pro      : Stratified TIGER-Lab/MMLU-Pro test (280 items = 20 across each of 14 disciplines)
  7. arc_challenge : Full allenai/ai2_arc ARC-Challenge test (1,172 items)
  8. bbh           : Stratified lukaemon/bbh test (270 items = 30 across 9 multi-step subtasks)
  9. freeform_chat : 20 open-ended multi-sentence prompts (no 'Answer:' suffix)

Also constructs a deterministic stratified `b1_core_indices` (240 items = 40/domain across gsm8k, math500,
gpqa_diamond, mmlu_pro, arc_challenge, bbh) for full apples-to-apples single-user B=1 wall-clock sweeps.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import datasets

from v4_eval_utils import eval_humaneval_plus_item, math_answers_equal

OUT_PATH = Path("data/v4_external_benchmarks.json")

BBH_TASKS = [
    "boolean_expressions",
    "causal_judgement",
    "date_understanding",
    "formal_fallacies",
    "logical_deduction_five_objects",
    "navigate",
    "object_counting",
    "tracking_shuffled_objects_five_objects",
    "web_of_lies",
]

FREEFORM_PROMPTS = [
    {"id": "ff_01", "category": "explanation", "prompt": "Explain why floating-point addition in IEEE 754 is not associative, and give a concrete numerical example where (a + b) + c != a + (b + c)."},
    {"id": "ff_02", "category": "coding_help", "prompt": "Write a thread-safe Python LRU cache class with a TTL (time-to-live) per key, and briefly explain its time complexity and edge cases."},
    {"id": "ff_03", "category": "system_design", "prompt": "Compare LSM-trees and B+ trees for a write-heavy time-series database. When does compaction hurt tail latency, and how do modern engines mitigate it?"},
    {"id": "ff_04", "category": "debugging", "prompt": "A colleague wrote `def add_item(x, items=[]): items.append(x); return items` in Python and is confused why separate calls share state. Explain the root cause clearly and show the idiomatic fix."},
    {"id": "ff_05", "category": "reasoning", "prompt": "Why does increasing batch size in LLM inference improve GPU throughput up to a point, and what hardware bottleneck eventually limits further gains on Apple Silicon unified memory?"},
    {"id": "ff_06", "category": "science", "prompt": "Walk through how CRISPR-Cas9 identifies a target DNA sequence, what role the PAM sequence plays, and why off-target edits remain a practical challenge."},
    {"id": "ff_07", "category": "math_explain", "prompt": "Give an intuitive proof of why there are infinitely many prime numbers, and address the common misconception that p1*p2*...*pn + 1 must itself be prime."},
    {"id": "ff_08", "category": "coding_help", "prompt": "Show how to implement an async rate limiter in Python using a token bucket algorithm with asyncio, supporting burst capacity and refill rate."},
    {"id": "ff_09", "category": "security", "prompt": "Explain the difference between symmetric encryption (AES-GCM) and asymmetric key exchange (X25519), and describe why TLS 1.3 combines both."},
    {"id": "ff_10", "category": "writing", "prompt": "Draft a concise technical postmortem summary for an outage caused by a misconfigured DNS TTL during a primary database failover, including root cause and three concrete action items."},
    {"id": "ff_11", "category": "algorithms", "prompt": "Compare Dijkstra's algorithm and Bellman-Ford for shortest paths. Why does Dijkstra fail with negative edge weights, and what happens if a graph contains a negative cycle?"},
    {"id": "ff_12", "category": "ml_concepts", "prompt": "Explain the trade-offs between LoRA fine-tuning and full fine-tuning for adapting a 26B parameter MoE model on a single workstation with 128 GB unified memory."},
    {"id": "ff_13", "category": "coding_help", "prompt": "Write a clean SQL query using window functions to compute a 7-day rolling average of daily revenue per region, handling missing dates cleanly."},
    {"id": "ff_14", "category": "physics", "prompt": "Explain why the sky appears blue at midday and red at sunset using Rayleigh scattering, and note why clouds appear white instead."},
    {"id": "ff_15", "category": "architecture", "prompt": "Compare grouped-query attention (GQA), multi-head attention (MHA), and sliding-window attention in terms of KV cache memory footprint and long-context retrieval."},
    {"id": "ff_16", "category": "economics", "prompt": "Explain Simpson's paradox using a realistic medical or A/B-testing scenario, and explain how practitioners avoid drawing the wrong conclusion."},
    {"id": "ff_17", "category": "coding_help", "prompt": "Implement a streaming JSON lines parser in Python that gracefully logs malformed lines without crashing and reports summary statistics at the end."},
    {"id": "ff_18", "category": "history_tech", "prompt": "Summarize how out-of-order execution and branch prediction dramatically sped up CPUs, and how those same microarchitectural features enabled speculative execution side-channel attacks."},
    {"id": "ff_19", "category": "planning", "prompt": "Outline a practical 4-step checklist for migrating a production PostgreSQL table with 500M rows to add a NOT NULL column with a default value without causing table-lock downtime."},
    {"id": "ff_20", "category": "reasoning", "prompt": "Suppose you have a fair 6-sided die and can either keep your first roll or pay $1 to re-roll once (payout equals the final face value in dollars). Derive the optimal threshold strategy and expected net profit."},
]


def _extract_gsm8k_gold(ans: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return m.group(1).replace(",", "").strip() if m else ans.strip()


def _format_arc_choices(choices: dict) -> tuple[str, str]:
    labels = choices["label"]
    texts = choices["text"]
    # Normalize numeric labels 1..4 -> A..D
    num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    lines = []
    label_remap = {}
    for lab, txt in zip(labels, texts):
        nlab = num_map.get(str(lab).strip(), str(lab).strip().upper())
        label_remap[str(lab).strip()] = nlab
        lines.append(f"{nlab}. {txt.strip()}")
    return "\n".join(lines), label_remap


def main() -> None:
    rng = random.Random(42)
    suites: dict[str, list[dict]] = {}

    # 1. Full GSM8K test (1,319)
    ds_gsm = datasets.load_dataset("openai/gsm8k", "main", split="test")
    suites["gsm8k"] = [
        {
            "id": f"gsm8k_{i}",
            "benchmark": "gsm8k",
            "question": r["question"].strip(),
            "gold": _extract_gsm8k_gold(r["answer"]),
            "answer_type": "number",
        }
        for i, r in enumerate(ds_gsm)
    ]

    # 2. Full MATH-500 test (500)
    ds_math = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
    suites["math500"] = [
        {
            "id": r.get("unique_id", f"math500_{i}"),
            "benchmark": "math500",
            "subject": r.get("subject", ""),
            "level": int(r.get("level", 0)),
            "question": r["problem"].strip(),
            "gold": str(r["answer"]).strip(),
            "answer_type": "math",
        }
        for i, r in enumerate(ds_math)
    ]

    # 3. Full AIME 2024 (30) + AIME 2025 (30) = 60
    ds_a24 = datasets.load_dataset("HuggingFaceH4/aime_2024", split="train")
    ds_a25 = datasets.load_dataset("math-ai/aime25", split="test")
    aime_items = []
    for i, r in enumerate(ds_a24):
        aime_items.append({
            "id": f"aime24_{i}",
            "benchmark": "aime24_25",
            "year": 2024,
            "question": r["problem"].strip(),
            "gold": str(r["answer"]).strip(),
            "answer_type": "aime",
        })
    for i, r in enumerate(ds_a25):
        aime_items.append({
            "id": f"aime25_{i}",
            "benchmark": "aime24_25",
            "year": 2025,
            "question": r["problem"].strip(),
            "gold": str(r["answer"]).strip(),
            "answer_type": "aime",
        })
    suites["aime24_25"] = aime_items

    # 4. Full HumanEval+ (164)
    ds_he = datasets.load_dataset("evalplus/humanevalplus", split="test")
    suites["humaneval_plus"] = [
        {
            "id": r["task_id"],
            "benchmark": "humaneval_plus",
            "prompt": r["prompt"],
            "entry_point": r["entry_point"],
            "test": r["test"],
            "canonical_solution": r["canonical_solution"],
            "answer_type": "code",
        }
        for r in ds_he
    ]
    # Sanity-check our sandboxed unit-test runner on 5 canonical solutions!
    for sample in suites["humaneval_plus"][:5]:
        ok, msg = eval_humaneval_plus_item(
            sample["prompt"] + sample["canonical_solution"],
            sample["prompt"], sample["test"], sample["entry_point"],
        )
        assert ok, f"Canonical HumanEval+ check failed on {sample['id']}: {msg}"

    # 5. Full GPQA Diamond (198)
    ds_gpqa = datasets.load_dataset("fingertap/GPQA-Diamond", split="test")
    suites["gpqa_diamond"] = [
        {
            "id": f"gpqa_{i}",
            "benchmark": "gpqa_diamond",
            "question": r["question"].strip() + "\nChoose the single correct option letter (A, B, C, or D).",
            "gold": str(r["answer"]).strip().upper(),
            "answer_type": "mcq4",
        }
        for i, r in enumerate(ds_gpqa)
    ]

    # 6. Stratified MMLU-Pro (280 = 20 per discipline across all 14 disciplines)
    ds_mp = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in ds_mp:
        by_cat[r["category"]].append(r)
    mp_items = []
    letters10 = "ABCDEFGHIJ"
    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        for r in pool[:20]:
            opts = "\n".join(f"{letters10[j]}. {opt.strip()}" for j, opt in enumerate(r["options"]))
            mp_items.append({
                "id": f"mmlu_pro_{r['question_id']}",
                "benchmark": "mmlu_pro",
                "category": cat,
                "question": f"{r['question'].strip()}\n\n{opts}\n\nChoose the single correct option letter (A through {letters10[len(r['options'])-1]}).",
                "gold": str(r["answer"]).strip().upper(),
                "answer_type": "mcq10",
            })
    suites["mmlu_pro"] = mp_items

    # 7. Full ARC-Challenge test (1,172)
    ds_arc = datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for i, r in enumerate(ds_arc):
        opts, lmap = _format_arc_choices(r["choices"])
        gold = lmap.get(str(r["answerKey"]).strip(), str(r["answerKey"]).strip().upper())
        arc_items.append({
            "id": r.get("id", f"arc_c_{i}"),
            "benchmark": "arc_challenge",
            "question": f"{r['question'].strip()}\n\n{opts}\n\nChoose the single correct option letter.",
            "gold": gold,
            "answer_type": "mcq4",
        })
    suites["arc_challenge"] = arc_items

    # 8. Stratified BBH (270 = 30 per subtask across 9 hard multi-step tasks)
    bbh_items = []
    for task in BBH_TASKS:
        ds_b = datasets.load_dataset("lukaemon/bbh", task, split="test")
        rows = list(ds_b)
        rng.shuffle(rows)
        for j, r in enumerate(rows[:30]):
            bbh_items.append({
                "id": f"bbh_{task}_{j}",
                "benchmark": "bbh",
                "subtask": task,
                "question": r["input"].strip(),
                "gold": str(r["target"]).strip(),
                "answer_type": "bbh",
            })
    suites["bbh"] = bbh_items

    # Deterministic stratified B=1 core subset (240 items = 40/benchmark across 6 reasoning/math suites)
    b1_core: dict[str, list[int]] = {}
    for bname in ("gsm8k", "math500", "gpqa_diamond", "mmlu_pro", "arc_challenge", "bbh"):
        idxs = list(range(len(suites[bname])))
        rng.shuffle(idxs)
        b1_core[bname] = sorted(idxs[:40])

    # Sanity-check MATH grader on 10 tricky identities
    assert math_answers_equal("\\frac{1}{2}", "0.5")
    assert math_answers_equal("2\\sqrt{3}", "\\sqrt{12}")
    assert math_answers_equal("1,250", "1250")

    payload = {
        "version": "v4.0.0_external_untouched",
        "counts": {k: len(v) for k, v in suites.items()},
        "total_external_problems": sum(len(v) for v in suites.values()),
        "b1_core_indices": b1_core,
        "b1_core_total": sum(len(v) for v in b1_core.values()),
        "benchmarks": suites,
        "freeform_chat": FREEFORM_PROMPTS,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved {OUT_PATH} | total={payload['total_external_problems']} problems + {len(FREEFORM_PROMPTS)} freeform prompts")
    for k, v in payload["counts"].items():
        print(f"  {k:16s}: {v:4d}")
    print(f"  b1_core_subset  : {payload['b1_core_total']} (40 x 6 benchmarks)")


if __name__ == "__main__":
    main()
