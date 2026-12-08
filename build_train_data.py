"""
Regenerate train_dataset.jsonl with Inkling-2-Mini's native reasoning_effort /
reasoning_content chat template format (leaving eval_suite.json untouched!).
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
SEED = 42
rng = random.Random(SEED)
tok = AutoTokenizer.from_pretrained(MODEL_PATH)


def format_direct_chat(user_text: str, assistant_text: str) -> str:
    msgs = [
        {"role": "user", "content": user_text.strip()},
        {"role": "assistant", "content": assistant_text.strip()},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="none")


def format_thinking_chat(user_text: str, reasoning: str, answer: str) -> str:
    msgs = [
        {"role": "user", "content": user_text.strip()},
        {"role": "assistant", "reasoning_content": reasoning.strip(), "content": answer.strip()},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, reasoning_effort="medium")


def split_gsm8k(ans_str: str) -> tuple[str, str]:
    if "####" in ans_str:
        rationale, final = ans_str.rsplit("####", 1)
        return rationale.strip(), f"The answer is {final.strip()}."
    return ans_str.strip(), ans_str.strip()


def main():
    examples: list[dict] = []

    # 1. Math WITH native thinking traces (240 GSM8K train)
    gsm_train = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_train)
    for row in gsm_train[:240]:
        rationale, final = split_gsm8k(row["answer"])
        txt = format_thinking_chat(row["question"], rationale, final)
        examples.append({"domain": "math", "is_hard": True, "text": txt})

    # 2. Code direct-answer chat (200 python_code_instructions train)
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
        examples.append({"domain": "code", "is_hard": True, "text": format_direct_chat(user_msg, out)})
        added_code += 1

    # 3. General instruction/chat direct-answer (160 alpaca-cleaned train)
    alpaca_train = list(load_dataset("yahma/alpaca-cleaned", split="train"))
    rng.shuffle(alpaca_train)
    added_chat = 0
    for row in alpaca_train:
        if added_chat >= 160:
            break
        instr = row["instruction"].strip()
        inp = (row["input"] or "").strip()
        out = row["output"].strip()
        if len(out) < 80 or len(out) > 1600:
            continue
        user_msg = f"{instr}\n\n{inp}" if inp else instr
        examples.append({"domain": "chat", "is_hard": False, "text": format_direct_chat(user_msg, out)})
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

    # 5. STEM MCQ Reasoning (80 ARC-Challenge train — direct format matching MCQ eval style)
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
        user_msg = f"Answer the following multiple-choice question.\n\n{row['question']}\n\n{opts}"
        asst_msg = f"The correct answer is {row['answerKey']}: {gold_text}."
        examples.append({"domain": "stem", "is_hard": True, "text": format_direct_chat(user_msg, asst_msg)})
        added_stem += 1

    rng.shuffle(examples)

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
    print(f"Regenerated train_dataset.jsonl: {len(final_examples)} examples | avg_len={avg_len:.1f} tok | domains={by_dom}", flush=True)


if __name__ == "__main__":
    main()
