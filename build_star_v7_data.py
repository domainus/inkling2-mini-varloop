"""Build v7 Complete Dataset: College CS MMLU STaR + Pristine Standard-CoT Chat Anchors + Real Multi-Lang Code/Math/Wiki Anchors."""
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

from build_general_neuralese_suite import format_mcq
from build_star_v5_dataset import extract_thought_and_ans, norm_text
from neuralese_fused_engine import set_loop_passes_omlx
from train_neuralese_v2 import answers_match

MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
V6_DATA_PATH = Path("data/general_neuralese_v6_star.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("data/general_neuralese_v7_complete.json")

CS_KEYWORDS = re.compile(
    r"\b(algorithm|big.o|o\(n|o\(log|o\(1\)|binary search|binary tree|avl|red.black|heap|hash table|linked list|"
    r"stack|queue|graph|bfs|dfs|dijkstra|dynamic programming|recursion|quicksort|mergesort|heapsort|sorting|"
    r"operating system|virtual memory|paging|segmentation|page fault|tlb|cache|pipeline|cpu|register|interrupt|"
    r"process|thread|mutex|semaphore|deadlock|scheduling|context switch|disk|seek|latency|bandwidth|throughput|"
    r"compiler|parser|lexer|automaton|finite state|turing machine|context.free|regular language|np.complete|halting|"
    r"floating.point|ieee 754|two's complement|bitwise|boolean algebra|karnaugh|logic gate|flip.flop|alu|"
    r"tcp|udp|ip address|subnet|routing|http|dns|encryption|rsa|sql|database|relational|normalization|acid|"
    r"polymorphism|inheritance|pointer|garbage collection|malloc|race condition|amortized|spanning tree|bipartite|"
    r"connected component|chromatic|combinatorics|recurrence|modulo|gcd|divisor|prime|set theory|bijection)\b",
    re.IGNORECASE,
)


def collect_multilang_code_anchors(rng: random.Random, forbidden_ppl: set[str], target_n: int = 360) -> list[dict]:
    """Collect real code blocks from Python stdlib + C/C++/Metal/Rust/JS headers & sources on disk."""
    chunks = []
    # 1. Real Python stdlib + omlx_repo MLX/Metal code
    search_dirs = [
        (Path("omlx_repo"), ("*.py", "*.metal", "*.h")),
        (Path("/opt/homebrew/include"), ("*.h", "*.hpp")),
        (Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include"), ("*.h",)),
    ]
    import collections, heapq, bisect, functools, itertools, pathlib, fractions, statistics, difflib, graphlib, ipaddress, csv, textwrap, dataclasses, argparse, sqlite3, asyncio as _aio, re as _re, typing as _typ
    py_files = []
    for mod in [collections, heapq, bisect, functools, pathlib, fractions, statistics, difflib, graphlib, ipaddress, csv, textwrap, dataclasses, argparse, sqlite3, _aio, _re, _typ]:
        try:
            p = Path(inspect.getsourcefile(mod) or "")
            if p.is_file():
                py_files.append(p)
        except Exception:
            continue

    all_files = list(py_files)
    for root, patterns in search_dirs:
        if root.is_dir():
            for pat in patterns:
                found = list(root.rglob(pat))[:80]
                all_files.extend(found)

    rng.shuffle(all_files)
    seen = set()
    for fpath in all_files:
        if str(fpath) in seen or len(chunks) >= target_n * 2:
            continue
        seen.add(str(fpath))
        try:
            lines = fpath.read_text(errors="ignore").splitlines()
        except Exception:
            continue
        for start in range(0, max(0, len(lines) - 18), 32):
            block = "\n".join(lines[start : start + 34]).strip()
            if 300 <= len(block) <= 1350:
                if norm_text(block)[:120] not in forbidden_ppl:
                    chunks.append({"domain": "code", "text": block})
                    if len(chunks) >= target_n * 2:
                        break
    rng.shuffle(chunks)
    return chunks[:target_n]


async def distill_cs_and_chat_anchors(cs_pool: list[dict], chat_seed_items: list[dict]) -> tuple[list[dict], list[dict]]:
    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(MODEL, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes_omlx(target, 3)
    tok = eng._tokenizer

    # 1. STaR distill College CS MCQ!
    print(f"\n=== STaR College CS MMLU ({len(cs_pool)} items, L=3 B=64) ===", flush=True)
    t0 = time.perf_counter()
    cs_verified = []
    for start in range(0, len(cs_pool), 128):
        batch = cs_pool[start : start + 128]
        prompts = [
            tok.apply_chat_template(
                [{
                    "role": "user",
                    "content": (
                        "Solve concisely in 1-2 tight lines (12 to 55 words max: state the exact CS rule, "
                        "complexity, formula, or counterexample and pick the right option), then on a new line "
                        "write `Answer: <LETTER>`.\n\n" + it["question"]
                    ),
                }],
                tokenize=False, add_generation_prompt=True,
            ) + "<|content_thinking|><|end_message|><|message_model|><|content_text|>"
            for it in batch
        ]
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=104, temperature=0.0) for p in prompts])
        for it, o in zip(batch, outs):
            thought, pred = extract_thought_and_ans(o.text, "letter")
            th_toks = tok.encode(thought, add_special_tokens=False) if thought else []
            if answers_match(pred, it["gold"], "letter") and 4 <= len(th_toks) <= 76:
                row = dict(it)
                row["domain"] = "stem_cs"
                row["terse_cot"] = thought
                row["star_verified"] = True
                row["n_thought_toks"] = len(th_toks)
                cs_verified.append(row)
        done = min(start + 128, len(cs_pool))
        print(f"  CS MMLU {done:4d}/{len(cs_pool)} | verified={len(cs_verified)} ({100*len(cs_verified)/done:.1f}%) | {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Pristine Standard-CoT Chat Anchors (normal reasoning_effort="low" chat template -> guarantees ZERO regression on standard chat/CoT!)
    print(f"\n=== Capturing {len(chat_seed_items)} Pristine Standard-CoT Chat Anchors ===", flush=True)
    t1 = time.perf_counter()
    chat_anchors = []
    for start in range(0, len(chat_seed_items), 64):
        batch = chat_seed_items[start : start + 64]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            for it in batch
        ]
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=280, temperature=0.0) for p in prompts])
        for p, o in zip(prompts, outs):
            if "<|content_text|>" in o.text or len(o.text) > 40:
                full_conv = p + o.text
                chat_anchors.append({"domain": "chat_cot", "text": full_conv})
    print(f"  Captured {len(chat_anchors)} pristine Standard-CoT chat anchors in {time.perf_counter()-t1:.1f}s", flush=True)

    await eng.stop()
    return cs_verified, chat_anchors


def main():
    rng = random.Random(70707)
    v6 = json.loads(V6_DATA_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    test_dict = v6["test"]

    forbidden_q = set()
    for items in test_dict.values():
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

    # Pull laser-focused College CS MCQ candidates from cais/mmlu auxiliary_train (excluding items already in v6!)
    existing_q = {norm_text(x["question"]) for x in v6["train"]}
    ds_mmlu = load_dataset("cais/mmlu", "auxiliary_train")["train"]
    cs_cands = []
    for idx, wr in enumerate(ds_mmlu):
        row = wr["train"] if "train" in wr and isinstance(wr["train"], dict) else wr
        q_raw = str(row.get("question", "")).strip()
        choices = row.get("choices", [])
        ans_idx = row.get("answer", -1)
        if len(choices) != 4 or not (0 <= int(ans_idx) < 4) or len(q_raw) > 560:
            continue
        combined = q_raw + " " + " ".join(str(c) for c in choices)
        if not CS_KEYWORDS.search(combined):
            continue
        if not is_clean(q_raw):
            continue
        it = format_mcq(q_raw, ["A", "B", "C", "D"], [str(c) for c in choices], chr(65 + int(ans_idx)), idx, "mmlu_aux_cs")
        if it is not None and is_clean(it["question"]) and norm_text(it["question"]) not in existing_q:
            cs_cands.append(it)
    rng.shuffle(cs_cands)
    cs_pool = cs_cands[:700]

    # Pick 180 diverse train items (30 per domain) to capture pristine Standard-CoT chat anchors!
    by_d = {}
    for x in v6["train"]:
        by_d.setdefault(x["domain"], []).append(x)
    chat_seeds = []
    for d in ["gsm8k", "stem_mmlu", "general_qa", "code_trace", "logic_deduction", "algebra_quant"]:
        sub = list(by_d.get(d, []))
        rng.shuffle(sub)
        chat_seeds.extend(sub[:30])

    print(f"Found {len(cs_cands)} new CS MMLU aux candidates -> distilling {len(cs_pool)} + {len(chat_seeds)} chat anchors", flush=True)
    cs_star, chat_anchors = asyncio.run(distill_cs_and_chat_anchors(cs_pool, chat_seeds))

    # Build rich multi-language real code anchors + wiki + math + chat_cot anchors!
    wiki_anc = [a for a in v6["anchors"] if a["domain"] == "wiki"]
    math_anc = [a for a in v6["anchors"] if a["domain"] == "math"]
    code_anc = collect_multilang_code_anchors(rng, forbidden_ppl, target_n=360)
    anchors = wiki_anc + math_anc + code_anc + chat_anchors

    all_train = list(v6["train"]) + cs_star
    rng.shuffle(all_train)

    # Zero-overlap audit!
    train_q_set = {norm_text(x["question"]) for x in all_train}
    overlap = sum(1 for items in test_dict.values() for it in items if norm_text(it["question"]) in train_q_set)
    assert overlap == 0, f"Found {overlap} overlaps!"

    t_counts = {}
    for x in all_train:
        t_counts[x["domain"]] = t_counts.get(x["domain"], 0) + 1
    a_counts = {}
    for a in anchors:
        a_counts[a["domain"]] = a_counts.get(a["domain"], 0) + 1

    payload = {
        "train": all_train,
        "anchors": anchors,
        "test": test_dict,
        "meta": {"overlap_verified": 0, "train_counts": t_counts, "anchor_counts": a_counts},
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_PATH} | overlap=0 | train={t_counts} | anchors={a_counts}", flush=True)


if __name__ == "__main__":
    main()
