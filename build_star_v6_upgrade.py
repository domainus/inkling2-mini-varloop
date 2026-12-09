"""Build v6 Goldilocks STaR dataset (strictly zero-overlap) + Real Wiki/Math/Code Zero-Forgetting Anchors.

Upgrades over v5:
  1. Goldilocks GSM8K (30-90 token 100% STaR-verified step-by-step traces — ZERO unlabeled fallbacks!).
  2. College STEM / CS / Physics / Logic MCQ STaR verified traces from `cais/mmlu` `auxiliary_train`
     (strictly filtered for 0/490 overlap with all test suites!), closing v5's only MCQ gap (mmlu_cs/logic/physics).
  3. Real Math prose (GSM8K train full natural solutions) + Real Python stdlib `.py` source files + Real WikiText-2
     anchors so ALL THREE NLL domains (wiki, math, code) stay <= base oQ4e (TRUE zero regression!).
"""
from __future__ import annotations

import asyncio
import inspect
import json
import random
import re
import time
from pathlib import Path

from datasets import load_dataset
from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig

from build_general_neuralese_suite import format_mcq, parse_gsm8k
from build_star_v5_dataset import extract_thought_and_ans, norm_text
from neuralese_fused_engine import set_loop_passes_omlx
from train_neuralese_v2 import answers_match

MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
V5_DATA_PATH = Path("data/general_neuralese_v5_star.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("data/general_neuralese_v6_star.json")

STEM_KEYWORDS = re.compile(
    r"\b(algorithm|complexity|o\(n|o\(log|binary|tree|graph|hash|cache|memory|cpu|register|pointer|stack|queue|"
    r"sorting|compiler|operating system|process|thread|deadlock|paging|segment|floating.point|bit|byte|boolean|"
    r"logic|proposition|premise|conclusion|valid|invalid|fallacy|contradiction|tautology|contrapositive|negation|"
    r"entails|quantifier|predicate|syllogism|truth table|iff|implies|"
    r"physics|velocity|acceleration|force|mass|momentum|energy|kinetic|potential|gravity|electric|magnetic|voltage|"
    r"current|resistance|capacitor|circuit|wave|frequency|wavelength|photon|quantum|thermodynamic|entropy|pressure|"
    r"ideal gas|torque|angular|friction|lens|optics|refraction|relativity|nucleus|proton|electron|isotope|"
    r"matrix|eigenvalue|derivative|integral|probability|variance|distribution|theorem|polynomial|logarithm|"
    r"equation|function|vector|prime|divisor|modulo|combinatorics|permutation|chemistry|molecule|acid|base|mole|"
    r"reaction|enzyme|dna|rna|protein|cell|mitosis|photosynthesis|genetics|allele)\b",
    re.IGNORECASE,
)


def collect_real_python_anchors(rng: random.Random, forbidden_ppl: set[str], target_n: int = 320) -> list[dict]:
    """Extract clean 350-1200 char real Python code snippets from Python 3.12 stdlib modules."""
    import collections, heapq, bisect, functools, itertools, json as _json, pathlib, fractions, statistics, difflib, graphlib, ipaddress, urllib.parse, csv, textwrap, dataclasses, argparse, heapq as _hq
    mods = [collections, heapq, bisect, functools, itertools, _json, pathlib, fractions, statistics, difflib, graphlib, ipaddress, urllib.parse, csv, textwrap, dataclasses, argparse]
    chunks = []
    seen = set()
    for mod in mods:
        try:
            src_path = Path(inspect.getsourcefile(mod) or "")
            if not src_path.is_file() or str(src_path) in seen:
                continue
            seen.add(str(src_path))
            lines = src_path.read_text(errors="ignore").splitlines()
            # Slice into ~25-40 line code blocks
            for start in range(0, max(0, len(lines) - 20), 28):
                block = "\n".join(lines[start : start + 34]).strip()
                if 320 <= len(block) <= 1300 and ("def " in block or "class " in block):
                    if norm_text(block)[:120] not in forbidden_ppl:
                        chunks.append({"domain": "code", "text": block})
        except Exception:
            continue
    rng.shuffle(chunks)
    return chunks[:target_n]


async def distill_v6(gsm_pool: list[dict], mmlu_pool: list[dict]) -> tuple[list[dict], list[dict]]:
    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(MODEL, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes_omlx(target, 3)
    tok = eng._tokenizer

    # 1. Goldilocks GSM8K (30-90 tok 100% STaR-verified, NO unlabeled fallback!)
    print(f"\n=== STaR Goldilocks GSM8K ({len(gsm_pool)} train items, max_tokens=116, L=3 B=64) ===", flush=True)
    t0 = time.perf_counter()
    gsm_verified = []
    chunk_sz = 128
    for start in range(0, len(gsm_pool), chunk_sz):
        batch = gsm_pool[start : start + chunk_sz]
        prompts = [
            tok.apply_chat_template(
                [{
                    "role": "user",
                    "content": (
                        "Solve concisely step-by-step (clearly naming each quantity, 20 to 65 words max, no fluff), "
                        "then on a new line write `Answer: <number>`.\n\n" + it["question"]
                    ),
                }],
                tokenize=False, add_generation_prompt=True,
            ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>"
            for it in batch
        ]
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=116, temperature=0.0) for p in prompts])
        for it, o in zip(batch, outs):
            thought, pred = extract_thought_and_ans(o.text, "number")
            th_toks = tok.encode(thought, add_special_tokens=False) if thought else []
            if answers_match(pred, it["gold"], "number") and 4 <= len(th_toks) <= 88:
                row = dict(it)
                row["terse_cot"] = thought
                row["star_verified"] = True
                row["n_thought_toks"] = len(th_toks)
                gsm_verified.append(row)
        done = min(start + chunk_sz, len(gsm_pool))
        if (start // chunk_sz) % 3 == 0 or done == len(gsm_pool):
            print(f"  GSM8K {done:4d}/{len(gsm_pool)} | verified={len(gsm_verified)} ({100*len(gsm_verified)/done:.1f}%) | {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. College STEM / CS / Physics / Logic MMLU auxiliary_train STaR!
    print(f"\n=== STaR College STEM MMLU ({len(mmlu_pool)} train items, max_tokens=96, L=3 B=64) ===", flush=True)
    t1 = time.perf_counter()
    mmlu_verified = []
    for start in range(0, len(mmlu_pool), chunk_sz):
        batch = mmlu_pool[start : start + chunk_sz]
        prompts = [
            tok.apply_chat_template(
                [{
                    "role": "user",
                    "content": (
                        "Solve concisely in 1-2 tight lines (12 to 50 words max: state the exact formula, "
                        "definition, or logic rule and eliminate distractors), then on a new line write "
                        "`Answer: <LETTER>`.\n\n" + it["question"]
                    ),
                }],
                tokenize=False, add_generation_prompt=True,
            ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>"
            for it in batch
        ]
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=96, temperature=0.0) for p in prompts])
        for it, o in zip(batch, outs):
            thought, pred = extract_thought_and_ans(o.text, "letter")
            th_toks = tok.encode(thought, add_special_tokens=False) if thought else []
            if answers_match(pred, it["gold"], "letter") and 4 <= len(th_toks) <= 72:
                row = dict(it)
                row["terse_cot"] = thought
                row["star_verified"] = True
                row["n_thought_toks"] = len(th_toks)
                mmlu_verified.append(row)
        done = min(start + chunk_sz, len(mmlu_pool))
        if (start // chunk_sz) % 3 == 0 or done == len(mmlu_pool):
            print(f"  MMLU  {done:4d}/{len(mmlu_pool)} | verified={len(mmlu_verified)} ({100*len(mmlu_verified)/done:.1f}%) | {time.perf_counter()-t1:.1f}s", flush=True)

    await eng.stop()
    return gsm_verified, mmlu_verified


def main():
    rng = random.Random(60606)
    v5 = json.loads(V5_DATA_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    test_dict = v5["test"]

    forbidden_q = set()
    for dname, items in test_dict.items():
        for it in items:
            forbidden_q.add(norm_text(it["question"]))
    for q in eval_suite["mcqs"]:
        forbidden_q.add(norm_text(q["question"]))
    forbidden_ppl = {norm_text(p["text"])[:120] for p in eval_suite["ppl_passages"]}

    def is_clean(q: str) -> bool:
        nq = norm_text(q)
        if nq in forbidden_q:
            return False
        for fq in forbidden_q:
            if len(fq) > 28 and fq in nq:
                return False
        return True

    # 1. Fresh 1,600 GSM8K train pool (full gold natural prose also saved for math anchors!)
    ds_gsm = load_dataset("openai/gsm8k", "main")["train"]
    gsm_indices = list(range(len(ds_gsm)))
    rng.shuffle(gsm_indices)
    gsm_pool = []
    real_math_anchors = []
    for i in gsm_indices:
        row = ds_gsm[i]
        if not is_clean(row["question"]):
            continue
        if len(gsm_pool) < 1600:
            gsm_pool.append(parse_gsm8k(row, i))
        elif len(real_math_anchors) < 320:
            # Real natural-language math solution prose (strip <<...>> markup for clean math prose!)
            sol = re.sub(r"<<[^>]+>>", "", row["answer"]).replace("####", "Therefore, the final answer is").strip()
            txt = f"Question: {row['question'].strip()}\n\nSolution:\n{sol}"
            if norm_text(txt)[:120] not in forbidden_ppl:
                real_math_anchors.append({"domain": "math", "text": txt})
        else:
            break

    # 2. College STEM / CS / Physics / Logic MCQ pool from cais/mmlu auxiliary_train!
    ds_mmlu = load_dataset("cais/mmlu", "auxiliary_train")["train"]
    mmlu_candidates = []
    for idx, wrapper_row in enumerate(ds_mmlu):
        row = wrapper_row["train"] if "train" in wrapper_row and isinstance(wrapper_row["train"], dict) else wrapper_row
        q_raw = str(row.get("question", "")).strip()
        choices = row.get("choices", [])
        ans_idx = row.get("answer", -1)
        if len(choices) != 4 or not (0 <= int(ans_idx) < 4) or len(q_raw) > 520:
            continue
        combined = q_raw + " " + " ".join(str(c) for c in choices)
        if not STEM_KEYWORDS.search(combined):
            continue
        if not is_clean(q_raw):
            continue
        it = format_mcq(q_raw, ["A", "B", "C", "D"], [str(c) for c in choices], chr(65 + int(ans_idx)), idx, "mmlu_aux_stem")
        if it is not None and is_clean(it["question"]):
            mmlu_candidates.append(it)
    rng.shuffle(mmlu_candidates)
    mmlu_pool = mmlu_candidates[:1500]
    print(f"Found {len(mmlu_candidates)} STEM MMLU aux candidates -> distilling {len(mmlu_pool)} + {len(gsm_pool)} GSM8K", flush=True)

    # Distill verified STaR traces!
    gsm_star, mmlu_star = asyncio.run(distill_v6(gsm_pool, mmlu_pool))

    # 3. Real balanced Zero-Forgetting Anchors: 300 Wiki + 300 Real Math Prose + 300 Real Python Stdlib!
    wiki_anchors = [a for a in v5["anchors"] if a["domain"] == "wiki"][:320]
    code_anchors = collect_real_python_anchors(rng, forbidden_ppl, target_n=320)
    anchors = wiki_anchors + real_math_anchors[:320] + code_anchors
    rng.shuffle(anchors)

    # 4. Merge with v5's verified general_qa + synthetic domains (keeping 100% verified traces!)
    v5_keep = [x for x in v5["train"] if x["domain"] != "gsm8k"]
    # Tag college STEM MMLU as its own domain `stem_mmlu` so we can directly upweight it in training!
    for x in mmlu_star:
        x["domain"] = "stem_mmlu"

    all_train = gsm_star + mmlu_star + v5_keep
    rng.shuffle(all_train)

    # Ironclad ZERO-OVERLAP AUDIT!
    train_q_set = {norm_text(x["question"]) for x in all_train}
    overlap = sum(
        1 for items in test_dict.values() for it in items
        if norm_text(it["question"]) in train_q_set
    )
    assert overlap == 0, f"Found {overlap} train/test overlaps!"

    by_dom = {}
    for x in all_train:
        by_dom[x["domain"]] = by_dom.get(x["domain"], 0) + 1
    anc_by_dom = {}
    for a in anchors:
        anc_by_dom[a["domain"]] = anc_by_dom.get(a["domain"], 0) + 1

    payload = {
        "train": all_train,
        "anchors": anchors,
        "test": test_dict,
        "meta": {"overlap_verified": 0, "train_counts": by_dom, "anchor_counts": anc_by_dom},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_PATH} | overlap=0 | train={by_dom} | anchors={anc_by_dom}", flush=True)
    for lbl, lst in [("GSM8K Goldilocks", gsm_star[:3]), ("MMLU STEM STaR", mmlu_star[:3])]:
        print(f"\nSample {lbl}:")
        for x in lst:
            print(f"  gold={x['gold']} ({x.get('n_thought_toks')} tok) | {x['terse_cot']!r}")


if __name__ == "__main__":
    main()
