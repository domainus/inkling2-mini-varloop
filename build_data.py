"""
Build strictly separated training and evaluation datasets for Inkling-2-Mini
Variable-Depth Loop Extrapolation.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16"
DATA_DIR = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = random.Random(SEED)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)


def format_chat(user_text: str, assistant_text: str) -> str:
    msgs = [
        {"role": "user", "content": user_text.strip()},
        {"role": "assistant", "content": assistant_text.strip()},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none")


def format_thinking_chat(user_text: str, assistant_raw: str) -> str:
    if "####" in assistant_raw:
        rationale, final = assistant_raw.rsplit("####", 1)
        msgs = [
            {"role": "user", "content": user_text.strip()},
            {"role": "assistant", "reasoning_content": rationale.strip(), "content": f"The answer is {final.strip()}."},
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="medium")
    return format_chat(user_text, assistant_raw)


def format_prompt_only(user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text.strip()}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_gsm8k_answer(ans_str: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", ans_str)
    if m:
        return m.group(1).replace(",", "").strip()
    return ans_str.strip().split()[-1].replace(",", "")


def build_eval_suite() -> dict:
    print("Building strictly held-out eval suite...", flush=True)

    # 1. Held-out PPL / KL passages (48 total: 16 wiki, 16 gsm8k, 16 mbpp)
    ppl_passages = []

    wiki_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    buf = []
    wiki_chunks = []
    for row in wiki_test:
        txt = row["text"].strip()
        if not txt or txt.startswith("="):
            if len(" ".join(buf)) > 900:
                wiki_chunks.append(" ".join(buf))
                buf = []
            continue
        buf.append(txt)
        if len(" ".join(buf)) > 1100:
            wiki_chunks.append(" ".join(buf))
            buf = []
    for i, chunk in enumerate(wiki_chunks[:16]):
        ppl_passages.append({"id": f"wiki_{i}", "domain": "wiki", "text": chunk})

    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    # Use indices 20..36 for PPL passages, and 0..16 for generative eval (disjoint!)
    for i in range(20, 36):
        row = gsm_test[i]
        txt = format_thinking_chat(row["question"], row["answer"])
        ppl_passages.append({"id": f"gsm_ppl_{i}", "domain": "math", "text": txt})

    mbpp_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    # Use indices 20..36 for PPL passages, and 0..10 for generative coding eval
    for i in range(20, 36):
        row = mbpp_test[i]
        txt = format_chat(
            f"Write a Python function to solve the following task:\n{row['prompt']}",
            f"```python\n{row['code'].strip()}\n```",
        )
        ppl_passages.append({"id": f"mbpp_ppl_{i}", "domain": "code", "text": txt})

    # 2. MCQ Intelligence Benchmark (90 questions, exact log-likelihood scoring)
    mcqs = []
    arc_test = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_valid = [r for r in arc_test if len(r["choices"]["text"]) == 4 and r["answerKey"] in ("A", "B", "C", "D")]
    for i, row in enumerate(arc_valid[:30]):
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        gold_idx = labels.index(row["answerKey"])
        mcqs.append({
            "id": f"arc_{i}",
            "suite": "arc_challenge",
            "question": row["question"],
            "choices": texts,
            "answer_idx": gold_idx,
        })

    for subj, short in [
        ("college_computer_science", "mmlu_cs"),
        ("high_school_physics", "mmlu_physics"),
        ("logical_fallacies", "mmlu_logic"),
    ]:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i in range(20):
            row = ds[i]
            mcqs.append({
                "id": f"{short}_{i}",
                "suite": short,
                "question": row["question"],
                "choices": row["choices"],
                "answer_idx": int(row["answer"]),
            })

    # 3. Generative GSM8K (16 held-out problems, indices 0..15)
    gen_gsm = []
    for i in range(16):
        row = gsm_test[i]
        gen_gsm.append({
            "id": f"gsm_gen_{i}",
            "question": row["question"],
            "gold": extract_gsm8k_answer(row["answer"]),
        })

    # 4. Generative MBPP coding (10 held-out problems, indices 0..9)
    gen_mbpp = []
    for i in range(10):
        row = mbpp_test[i]
        gen_mbpp.append({
            "id": f"mbpp_gen_{i}",
            "prompt": row["prompt"],
            "test_imports": row["test_imports"],
            "test_list": row["test_list"],
            "reference_code": row["code"],
        })

    suite = {
        "ppl_passages": ppl_passages,
        "mcqs": mcqs,
        "gen_gsm": gen_gsm,
        "gen_mbpp": gen_mbpp,
    }
    out_path = DATA_DIR / "eval_suite.json"
    out_path.write_text(json.dumps(suite, indent=2))
    print(
        f"Saved eval_suite.json: {len(ppl_passages)} PPL passages, {len(mcqs)} MCQs, "
        f"{len(gen_gsm)} gen GSM8K, {len(gen_mbpp)} gen MBPP",
        flush=True,
    )
    return suite


def build_train_dataset() -> list[dict]:
    print("Building curated multi-difficulty training dataset (strictly train splits)...", flush=True)
    examples: list[dict] = []

    # 1. Math (220 GSM8K train)
    gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_train)
    for row in gsm_train[:220]:
        txt = format_chat(
            f"Solve this math problem step by step and give the final answer.\n\n{row['question']}",
            row["answer"],
        )
        examples.append({"domain": "math", "is_hard": True, "text": txt})

    # 2. Code (200 python_code_instructions train)
    code_train = list(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train"))
    rng.shuffle(code_train)
    added_code = 0
    for row in code_train:
        if added_code >= 200:
            break
        instr = row["instruction"].strip()
        inp = (row["input"] or "").strip()
        out = row["output"].strip()
        if len(out) < 60 or len(out) > 1800:
            continue
        user_msg = f"{instr}\n\nInput:\n{inp}" if inp else instr
        examples.append({"domain": "code", "is_hard": True, "text": format_chat(user_msg, out)})
        added_code += 1

    # 3. General instruction/chat (180 alpaca-cleaned train)
    alpaca_train = list(load_dataset("yahma/alpaca-cleaned", split="train"))
    rng.shuffle(alpaca_train)
    added_chat = 0
    for row in alpaca_train:
        if added_chat >= 180:
            break
        instr = row["instruction"].strip()
        inp = (row["input"] or "").strip()
        out = row["output"].strip()
        if len(out) < 80 or len(out) > 1600:
            continue
        user_msg = f"{instr}\n\n{inp}" if inp else instr
        examples.append({"domain": "chat", "is_hard": False, "text": format_chat(user_msg, out)})
        added_chat += 1

    # 4. General prose / LM (120 WikiText-2 train)
    wiki_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    buf = []
    wiki_chunks = []
    for row in wiki_train:
        txt = row["text"].strip()
        if not txt or txt.startswith("="):
            if len(" ".join(buf)) > 800:
                wiki_chunks.append(" ".join(buf))
                buf = []
            continue
        buf.append(txt)
        if len(" ".join(buf)) > 1100:
            wiki_chunks.append(" ".join(buf))
            buf = []
    rng.shuffle(wiki_chunks)
    for chunk in wiki_chunks[:120]:
        examples.append({"domain": "wiki", "is_hard": False, "text": chunk})

    # 5. STEM MCQ Reasoning (80 ARC-Challenge train)
    arc_train = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    rng.shuffle(arc_train)
    added_stem = 0
    for row in arc_train:
        if added_stem >= 80:
            break
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold_text = texts[labels.index(row["answerKey"])]
        opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        user_msg = f"Answer the following science question by selecting the correct option.\n\n{row['question']}\n\n{opts}"
        asst_msg = f"The correct answer is {row['answerKey']}: {gold_text}."
        examples.append({"domain": "stem", "is_hard": True, "text": format_chat(user_msg, asst_msg)})
        added_stem += 1

    rng.shuffle(examples)

    # Pre-tokenize and filter to reasonable lengths (64..320 tokens)
    final_examples = []
    for ex in examples:
        ids = tok.encode(ex["text"], add_special_tokens=False)
        if len(ids) < 48:
            continue
        ids = ids[:320]
        final_examples.append({
            "domain": ex["domain"],
            "is_hard": ex["is_hard"],
            "input_ids": ids,
        })

    out_path = DATA_DIR / "train_dataset.jsonl"
    with out_path.open("w") as f:
        for item in final_examples:
            f.write(json.dumps(item) + "\n")

    by_dom = {}
    for item in final_examples:
        by_dom[item["domain"]] = by_dom.get(item["domain"], 0) + 1
    avg_len = sum(len(x["input_ids"]) for x in final_examples) / max(len(final_examples), 1)
    print(f"Saved train_dataset.jsonl: {len(final_examples)} examples | avg_len={avg_len:.1f} tok | domains={by_dom}", flush=True)
    return final_examples


if __name__ == "__main__":
    build_eval_suite()
    build_train_dataset()
