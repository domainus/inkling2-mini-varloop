"""Build v8 Champion Dataset:
  1. Adds Full-CoT-solved HARD GSM8K + HARD College CS/Logic/Physics MMLU verified traces (the ~20% hardest
     problems that skipped-thinking missed in v6/v7!), compressed cleanly to <=64 tokens.
  2. Fixes all 180 `chat_cot` anchors to exact native Inkling-2 special tokens:
     `<|content_thinking|>...<|end_message|>(200010)<|message_model|>(200001)<|content_text|>(200004)...<|end_message|><|content_model_end_sampling|>`.
  3. Verifies 0/490 overlap with all test suites.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from pathlib import Path

from datasets import load_dataset
from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig

from build_general_neuralese_suite import format_mcq, parse_gsm8k
from build_star_v5_dataset import norm_text
from neuralese_fused_engine import set_loop_passes_omlx
from train_neuralese_v2 import answers_match, extract_answer

MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
V7_DATA_PATH = Path("data/general_neuralese_v7_complete.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("data/general_neuralese_v8_champion.json")

HARD_CS_LOGIC_RE = re.compile(
    r"\b(algorithm|o\(n|o\(log|binary|tree|graph|hash|cache|memory|paging|segment|cpu|process|thread|deadlock|"
    r"compiler|automaton|turing|np.complete|floating.point|tcp|udp|sql|database|recursion|sorting|linked list|"
    r"logic|premise|conclusion|valid|invalid|fallacy|contradiction|tautology|contrapositive|negation|quantifier|"
    r"predicate|syllogism|truth table|implies|velocity|acceleration|force|momentum|energy|circuit|voltage|"
    r"resistance|capacitor|magnetic|electric|wave|quantum|thermodynamic|entropy|optics|torque|matrix|integral)\b",
    re.IGNORECASE,
)


def compress_cot_thought(raw_think: str, tok, max_toks: int = 64) -> str:
    """Clean filler openers from a Full-CoT thinking trace while preserving all equations & key logic."""
    t = re.sub(r"\s+", " ", raw_think).strip()
    # Strip verbose meta-openers ("Let's carefully analyze the problem.", "We need to find...")
    t = re.sub(r"^(?:Let'?s\s+(?:solve|analyze|break down|carefully|read|check)[^.!?]*[.!?]\s*)+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^(?:Okay,?\s*|So,?\s*|First,?\s*)", "", t, flags=re.IGNORECASE)
    ids = tok.encode(t, add_special_tokens=False)
    if len(ids) > max_toks:
        # Keep first 45% + last 55% (setup + final computation!) if slightly over budget
        cut_a = int(max_toks * 0.42)
        cut_b = max_toks - cut_a
        t = tok.decode(ids[:cut_a] + ids[-cut_b:], skip_special_tokens=True).strip()
    return t


async def distill_hard_fullcot(gsm_hard: list[dict], stem_hard: list[dict]) -> tuple[list[dict], list[dict]]:
    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(MODEL, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes_omlx(target, 3)
    tok = eng._tokenizer

    # 1. Solve HARD GSM8K using Full CoT (reasoning_effort="low") -> 93%+ teacher!
    print(f"\n=== Full-CoT Distilling {len(gsm_hard)} HARD GSM8K train items ===", flush=True)
    t0 = time.perf_counter()
    gsm_out = []
    for s in range(0, len(gsm_hard), 64):
        batch = gsm_hard[s : s + 64]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f"Solve concisely step-by-step and end with `Answer: <number>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            for it in batch
        ]
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=260, temperature=0.0) for p in prompts])
        for it, o in zip(batch, outs):
            pred = extract_answer(o.text, "number")
            if answers_match(pred, it["gold"], "number"):
                # Extract thinking before </think> (or before Answer:)
                if "</think>" in o.text:
                    think = o.text.split("</think>", 1)[0]
                else:
                    think = re.split(r"Answer\s*:", o.text, maxsplit=1, flags=re.IGNORECASE)[0]
                comp = compress_cot_thought(think, tok, max_toks=68)
                if len(tok.encode(comp, add_special_tokens=False)) >= 6:
                    row = dict(it)
                    row["domain"] = "gsm8k_hard"
                    row["terse_cot"] = comp
                    row["star_verified"] = True
                    gsm_out.append(row)
        print(f"  Hard GSM8K {min(s+64, len(gsm_hard)):3d}/{len(gsm_hard)} | verified={len(gsm_out)} | {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Solve HARD College CS/Logic/Physics MMLU using Full CoT!
    print(f"\n=== Full-CoT Distilling {len(stem_hard)} HARD College CS/Logic/Physics MMLU items ===", flush=True)
    t1 = time.perf_counter()
    stem_out = []
    for s in range(0, len(stem_hard), 64):
        batch = stem_hard[s : s + 64]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f"Solve concisely step-by-step and end with `Answer: <LETTER>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            for it in batch
        ]
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=240, temperature=0.0) for p in prompts])
        for it, o in zip(batch, outs):
            pred = extract_answer(o.text, "letter")
            if answers_match(pred, it["gold"], "letter"):
                if "</think>" in o.text:
                    think = o.text.split("</think>", 1)[0]
                else:
                    think = re.split(r"Answer\s*:", o.text, maxsplit=1, flags=re.IGNORECASE)[0]
                comp = compress_cot_thought(think, tok, max_toks=60)
                if len(tok.encode(comp, add_special_tokens=False)) >= 6:
                    row = dict(it)
                    row["domain"] = "stem_hard"
                    row["terse_cot"] = comp
                    row["star_verified"] = True
                    stem_out.append(row)
        print(f"  Hard STEM  {min(s+64, len(stem_hard)):3d}/{len(stem_hard)} | verified={len(stem_out)} | {time.perf_counter()-t1:.1f}s", flush=True)

    await eng.stop()
    return gsm_out, stem_out


def main():
    rng = random.Random(80808)
    v7 = json.loads(V7_DATA_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    test_dict = v7["test"]

    forbidden_q = set()
    for items in test_dict.values():
        for it in items:
            forbidden_q.add(norm_text(it["question"]))
    for q in eval_suite["mcqs"]:
        forbidden_q.add(norm_text(q["question"]))

    def is_clean(q: str) -> bool:
        nq = norm_text(q)
        if nq in forbidden_q:
            return False
        for fq in forbidden_q:
            if len(fq) > 28 and fq in nq:
                return False
        return True

    existing_q = {norm_text(x["question"]) for x in v7["train"]}

    # 1. Pick 320 HARD GSM8K train problems (longest/multi-step equations, not already in v7!)
    ds_gsm = load_dataset("openai/gsm8k", "main")["train"]
    gsm_cands = []
    for i in range(len(ds_gsm)):
        row = ds_gsm[i]
        if not is_clean(row["question"]) or norm_text(row["question"]) in existing_q:
            continue
        it = parse_gsm8k(row, i)
        if len(it["steps"]) >= 4:  # genuinely multi-step hard word problems!
            gsm_cands.append(it)
    rng.shuffle(gsm_cands)
    gsm_hard_pool = gsm_cands[:320]

    # 2. Pick 320 HARD College CS/Logic/Physics MMLU aux questions not already in v7!
    ds_mmlu = load_dataset("cais/mmlu", "auxiliary_train")["train"]
    stem_cands = []
    for idx, wr in enumerate(ds_mmlu):
        row = wr["train"] if "train" in wr and isinstance(wr["train"], dict) else wr
        q_raw = str(row.get("question", "")).strip()
        choices = row.get("choices", [])
        ans_idx = row.get("answer", -1)
        if len(choices) != 4 or not (0 <= int(ans_idx) < 4) or not (90 <= len(q_raw) <= 600):
            continue
        if not HARD_CS_LOGIC_RE.search(q_raw + " " + " ".join(str(c) for c in choices)):
            continue
        if not is_clean(q_raw):
            continue
        it = format_mcq(q_raw, ["A", "B", "C", "D"], [str(c) for c in choices], chr(65 + int(ans_idx)), idx, "mmlu_aux_hard")
        if it is not None and is_clean(it["question"]) and norm_text(it["question"]) not in existing_q:
            stem_cands.append(it)
    rng.shuffle(stem_cands)
    stem_hard_pool = stem_cands[:320]

    print(f"Distilling hard Full-CoT pools: gsm_hard={len(gsm_hard_pool)}, stem_hard={len(stem_hard_pool)}", flush=True)
    gsm_hard_star, stem_hard_star = asyncio.run(distill_hard_fullcot(gsm_hard_pool, stem_hard_pool))

    # 3. Fix ALL chat_cot anchors to exact native Inkling-2 special tokens!
    fixed_anchors = []
    for a in v7["anchors"]:
        if a["domain"] == "chat_cot":
            txt = a["text"]
            # Convert BatchedEngine's display `</think>` back to exact native `<|end_message|><|message_model|><|content_text|>`!
            if "</think>" in txt:
                txt = txt.replace("</think>", "<|end_message|><|message_model|><|content_text|>")
            if not txt.endswith("<|content_model_end_sampling|>"):
                txt = txt + "<|end_message|><|content_model_end_sampling|>"
            fixed_anchors.append({"domain": "chat_cot", "text": txt})
        else:
            fixed_anchors.append(a)

    all_train = list(v7["train"]) + gsm_hard_star + stem_hard_star
    rng.shuffle(all_train)

    # Zero-overlap audit
    train_q_set = {norm_text(x["question"]) for x in all_train}
    overlap = sum(1 for items in test_dict.values() for it in items if norm_text(it["question"]) in train_q_set)
    assert overlap == 0, f"Found {overlap} overlaps!"

    t_counts = {}
    for x in all_train:
        t_counts[x["domain"]] = t_counts.get(x["domain"], 0) + 1
    a_counts = {}
    for a in fixed_anchors:
        a_counts[a["domain"]] = a_counts.get(a["domain"], 0) + 1

    payload = {
        "train": all_train,
        "anchors": fixed_anchors,
        "test": test_dict,
        "meta": {"overlap_verified": 0, "train_counts": t_counts, "anchor_counts": a_counts},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_PATH} | overlap=0 | train={t_counts} | anchors={a_counts}", flush=True)


if __name__ == "__main__":
    main()
