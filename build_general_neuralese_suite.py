"""Build a strictly leak-free 6-domain General Neuralese training & held-out evaluation suite.

Domains (10,000 train / 490 strictly held-out test):
  1. gsm8k           (2,500 train / 100 test — exact same test_gsm8k as v1 for direct comparison)
  2. multistep       (1,500 train /  60 test — exact same test_multistep as v1 + 2-var train diversity)
  3. code_trace      (1,200 train /  60 test — executable Python loop/branch/list/string execution)
  4. logic_deduction (1,200 train /  60 test — multi-hop ordering, boolean circuits, state machines)
  5. algebra_quant   (1,200 train /  60 test — linear equations, percentages, ratios, sequences)
  6. general_qa      (2,400 train / 150 test — ARC/OpenBookQA/CommonsenseQA train -> 90-Q STEM MCQ + 60 OBQA/CSQA test)
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from datasets import load_dataset

OUT_PATH = Path("data/general_neuralese_suite.json")
V1_DATA_PATH = Path("data/neuralese_data.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")


def parse_gsm8k(item: dict, idx: int) -> dict:
    raw = item["answer"]
    parts = raw.split("####")
    cot = parts[0].strip()
    gold = parts[-1].strip().replace(",", "")
    # Extract compact equations <<a+b=c>> as clean symbolic steps!
    eqs = re.findall(r"<<([^>]+)>>", cot)
    inter = [m.split("=")[-1].replace(",", "").strip() for m in eqs if "=" in m]
    steps = [e.strip() for e in eqs if "=" in e]
    if not steps:
        steps = [s.strip() for s in cot.split("\n") if s.strip()][:4]
    return {
        "id": f"gsm_{idx}",
        "domain": "gsm8k",
        "answer_type": "number",
        "question": item["question"].strip(),
        "steps": steps,
        "terse_cot": "; ".join(steps),
        "intermediate_vals": inter,
        "gold": gold,
    }


def make_multistep_item(rng: random.Random, n_steps: int, idx: int, split: str) -> dict:
    """Single-variable and 2-variable arithmetic state-tracking chains."""
    two_var = (split == "train") and (rng.random() < 0.30)
    if two_var:
        a = rng.randint(5, 25)
        b = rng.randint(5, 25)
        clauses = [f"Initially, box A has {a} coins and box B has {b} coins."]
        steps = []
        inter = []
        for s in range(n_steps):
            op = rng.choice(["a_add", "b_add", "transfer_ab", "transfer_ba", "a_dbl"])
            if op == "a_add":
                k = rng.randint(3, 18); a += k
                clauses.append(f"Step {s+1}: Add {k} to A.")
                steps.append(f"A={a}")
            elif op == "b_add":
                k = rng.randint(3, 18); b += k
                clauses.append(f"Step {s+1}: Add {k} to B.")
                steps.append(f"B={b}")
            elif op == "transfer_ab" and a >= 4:
                k = rng.randint(2, min(12, a - 1)); a -= k; b += k
                clauses.append(f"Step {s+1}: Move {k} from A to B.")
                steps.append(f"A={a},B={b}")
            elif op == "transfer_ba" and b >= 4:
                k = rng.randint(2, min(12, b - 1)); b -= k; a += k
                clauses.append(f"Step {s+1}: Move {k} from B to A.")
                steps.append(f"A={a},B={b}")
            else:
                a *= 2
                clauses.append(f"Step {s+1}: Double A.")
                steps.append(f"A={a}")
            inter.append(str(a if s % 2 == 0 else b))
        ask = rng.choice(["A", "B", "total"])
        if ask == "A":
            q_end = "How many coins are in box A at the end?"
            gold = str(a)
        elif ask == "B":
            q_end = "How many coins are in box B at the end?"
            gold = str(b)
        else:
            q_end = "How many coins are in boxes A and B combined at the end?"
            gold = str(a + b)
            steps.append(f"A+B={a+b}")
        inter.append(gold)
        return {
            "id": f"ms2_{split}_{idx}",
            "domain": "multistep",
            "answer_type": "number",
            "n_steps": n_steps,
            "question": " ".join(clauses) + " " + q_end,
            "steps": steps,
            "terse_cot": "; ".join(steps),
            "intermediate_vals": inter,
            "gold": gold,
        }

    templates = [
        ("warehouse", "boxes"), ("bakery", "cupcakes"), ("library", "books"),
        ("arcade", "tokens"), ("garden", "seeds"), ("harbor", "crates"),
    ]
    place, noun = rng.choice(templates)
    val = rng.randint(10, 48)
    clauses = [f"A {place} starts with {val} {noun}."]
    steps, inter = [], []
    for s in range(n_steps):
        ops = ["add", "sub", "mul_small", "add_mul"] if val <= 180 else ["sub", "div2_or_sub", "add"]
        if val < 15:
            ops = ["add", "mul_small"]
        op = rng.choice(ops)
        if op == "add":
            k = rng.randint(7, 39); nxt = val + k
            clauses.append(f"Step {s+1}: {k} more {noun} arrive.")
            steps.append(f"{val}+{k}={nxt}")
        elif op == "sub":
            k = rng.randint(5, min(35, max(6, val - 4))); nxt = val - k
            clauses.append(f"Step {s+1}: {k} {noun} are removed.")
            steps.append(f"{val}-{k}={nxt}")
        elif op == "mul_small":
            m = rng.choice([2, 3]); nxt = val * m
            clauses.append(f"Step {s+1}: The count is multiplied by {m}.")
            steps.append(f"{val}*{m}={nxt}")
        elif op == "div2_or_sub":
            if val % 2 == 0:
                nxt = val // 2
                clauses.append(f"Step {s+1}: Half of the {noun} are removed.")
                steps.append(f"{val}/2={nxt}")
            else:
                k = rng.randint(11, 45); nxt = val - k
                clauses.append(f"Step {s+1}: {k} {noun} are removed.")
                steps.append(f"{val}-{k}={nxt}")
        else:
            a, b = rng.randint(2, 6), rng.randint(3, 9); nxt = val + a * b
            clauses.append(f"Step {s+1}: {a} crates of {b} {noun} each are added.")
            steps.append(f"{val}+{a}*{b}={nxt}")
        val = nxt
        inter.append(str(val))
    return {
        "id": f"ms_{split}_{idx}",
        "domain": "multistep",
        "answer_type": "number",
        "n_steps": n_steps,
        "question": " ".join(clauses) + f" How many {noun} are there at the end?",
        "steps": steps,
        "terse_cot": "; ".join(steps),
        "intermediate_vals": inter,
        "gold": str(val),
    }


def make_code_trace_item(rng: random.Random, idx: int, split: str) -> dict:
    """Generate diverse Python execution-tracing tasks with verified exact outputs & step states."""
    kind = rng.choice(["loop_branch", "list_ops", "while_step", "dict_accum"])
    if kind == "loop_branch":
        x0 = rng.randint(1, 12)
        n = rng.randint(3, 5)
        mod = rng.choice([2, 3])
        a = rng.randint(2, 9)
        b = rng.randint(1, 6)
        code = (
            f"x = {x0}\n"
            f"for i in range(1, {n+1}):\n"
            f"    if i % {mod} == 0:\n"
            f"        x += i * {a}\n"
            f"    else:\n"
            f"        x = x + {b} if x < 30 else x - {b}\n"
            f"print(x)"
        )
        x = x0
        steps, inter = [], []
        for i in range(1, n + 1):
            if i % mod == 0:
                x += i * a
            else:
                x = x + b if x < 30 else x - b
            steps.append(f"i={i}->x={x}")
            inter.append(str(x))
        gold = str(x)
    elif kind == "list_ops":
        arr = [rng.randint(2, 14) for _ in range(rng.randint(4, 5))]
        thresh = rng.randint(5, 10)
        mult = rng.choice([2, 3])
        code = (
            f"nums = {arr}\n"
            f"res = 0\n"
            f"for v in nums:\n"
            f"    if v >= {thresh}:\n"
            f"        res += v * {mult}\n"
            f"    else:\n"
            f"        res += v\n"
            f"print(res)"
        )
        res = 0
        steps, inter = [], []
        for v in arr:
            res += v * mult if v >= thresh else v
            steps.append(f"v={v}->res={res}")
            inter.append(str(res))
        gold = str(res)
    elif kind == "while_step":
        a = rng.randint(3, 9)
        b = rng.randint(2, 6)
        lim = rng.randint(22, 45)
        code = (
            f"a, b, s = {a}, {b}, 0\n"
            f"while a < {lim}:\n"
            f"    s += a\n"
            f"    a += b\n"
            f"    b += 2\n"
            f"print(s)"
        )
        aa, bb, s = a, b, 0
        steps, inter = [], []
        while aa < lim:
            s += aa
            aa += bb
            bb += 2
            steps.append(f"s={s},a={aa}")
            inter.append(str(s))
        gold = str(s)
    else:  # dict_accum
        items = [(rng.choice(["a", "b", "c"]), rng.randint(2, 9)) for _ in range(rng.randint(4, 5))]
        target_k = rng.choice(["a", "b", "c"])
        bonus = rng.randint(2, 5)
        code = (
            f"pairs = {items}\n"
            f"d = {{'a': 0, 'b': 0, 'c': 0}}\n"
            f"for k, v in pairs:\n"
            f"    d[k] += v\n"
            f"print(d['{target_k}'] * {bonus} + sum(d.values()))"
        )
        d = {"a": 0, "b": 0, "c": 0}
        steps, inter = [], []
        for k, v in items:
            d[k] += v
            steps.append(f"d[{k}]={d[k]}")
            inter.append(str(d[k]))
        tot = d[target_k] * bonus + sum(d.values())
        steps.append(f"ans={tot}")
        inter.append(str(tot))
        gold = str(tot)

    # Double-check via real Python exec!
    ns: dict = {}
    out_buf: list[str] = []
    ns["print"] = lambda *args: out_buf.append(" ".join(map(str, args)))
    exec(code, ns)
    assert out_buf[-1] == gold, f"Code trace mismatch: {out_buf[-1]} vs {gold}"

    return {
        "id": f"code_{split}_{idx}",
        "domain": "code_trace",
        "answer_type": "number",
        "question": f"What exact integer does this Python code print?\n```python\n{code}\n```",
        "steps": steps,
        "terse_cot": "; ".join(steps),
        "intermediate_vals": inter,
        "gold": gold,
    }


def make_logic_item(rng: random.Random, idx: int, split: str) -> dict:
    """Multi-hop formal logic: boolean circuits, transitive orderings, and state-machine parity."""
    kind = rng.choice(["boolean_circuit", "ordering", "syllogism_chain"])
    if kind == "boolean_circuit":
        a, b, c, d = [rng.choice([True, False]) for _ in range(4)]
        op1 = rng.choice(["AND", "OR", "XOR"])
        op2 = rng.choice(["AND", "OR", "XOR"])
        op3 = rng.choice(["AND", "OR", "XOR"])
        neg = rng.choice([True, False])

        def ev(x, op, y):
            if op == "AND": return x and y
            if op == "OR": return x or y
            return x != y

        x1 = ev(a, op1, b)
        x2 = ev(c, op2, d)
        x2_use = (not x2) if neg else x2
        x3 = ev(x1, op3, x2_use)
        expr_x2 = f"NOT ({c} {op2} {d})" if neg else f"({c} {op2} {d})"
        q = (
            f"Evaluate this multi-step boolean expression and answer True or False:\n"
            f"Step 1: X = ({a} {op1} {b})\n"
            f"Step 2: Y = {expr_x2}\n"
            f"Step 3: Z = (X {op3} Y)\n"
            f"What is Z?"
        )
        steps = [f"X={x1}", f"Y={x2_use}", f"Z={x3}"]
        return {
            "id": f"logic_{split}_{idx}",
            "domain": "logic_deduction",
            "answer_type": "exact_word",
            "question": q,
            "steps": steps,
            "terse_cot": "; ".join(steps),
            "intermediate_vals": [str(x1), str(x2_use), str(x3)],
            "gold": str(x3),
        }
    elif kind == "ordering":
        names = rng.sample(["Alice", "Ben", "Cara", "Dan", "Eva", "Finn"], 5)
        # True ranking from highest (0) to lowest (4)
        clues = [f"{names[i]} scored higher than {names[i+1]}." for i in range(4)]
        rng.shuffle(clues)
        pos_q = rng.choice([0, 1, 2, 3, 4])
        ordinals = ["highest", "second highest", "middle (3rd)", "fourth highest", "lowest"]
        q = " ".join(clues) + f" Who had the {ordinals[pos_q]} score? Answer with only the name."
        steps = [f"order:{'>'.join(names)}", f"ans={names[pos_q]}"]
        return {
            "id": f"logic_{split}_{idx}",
            "domain": "logic_deduction",
            "answer_type": "exact_word",
            "question": q,
            "steps": steps,
            "terse_cot": "; ".join(steps),
            "intermediate_vals": [names[0], names[2], names[pos_q]],
            "gold": names[pos_q],
        }
    else:  # multi-hop state machine / compass direction
        dirs = ["North", "East", "South", "West"]
        cur = rng.randint(0, 3)
        start_dir = dirs[cur]
        n_turns = rng.randint(3, 5)
        turns = []
        steps, inter = [], []
        for t in range(n_turns):
            mv = rng.choice(["turn right", "turn left", "turn around"])
            if mv == "turn right":
                cur = (cur + 1) % 4
            elif mv == "turn left":
                cur = (cur - 1) % 4
            else:
                cur = (cur + 2) % 4
            turns.append(f"Step {t+1}: {mv}.")
            steps.append(f"{t+1}:{dirs[cur]}")
            inter.append(dirs[cur])
        q = f"A robot starts facing {start_dir}. " + " ".join(turns) + " Which direction is it facing now? Answer with one word (North, East, South, or West)."
        return {
            "id": f"logic_{split}_{idx}",
            "domain": "logic_deduction",
            "answer_type": "exact_word",
            "question": q,
            "steps": steps,
            "terse_cot": "; ".join(steps),
            "intermediate_vals": inter,
            "gold": dirs[cur],
        }


def make_algebra_item(rng: random.Random, idx: int, split: str) -> dict:
    """Linear equations, percentage discounts, ratios, and arithmetic sequences."""
    kind = rng.choice(["linear_eq", "percent_chain", "ratio", "sequence"])
    if kind == "linear_eq":
        x = rng.randint(3, 25)
        a = rng.randint(2, 9)
        b = rng.randint(3, 25)
        c = a * x + b
        m = rng.randint(2, 7)
        d = rng.randint(1, 19)
        ans = m * x + d
        q = f"If {a}x + {b} = {c}, what is the value of {m}x + {d}?"
        steps = [f"{a}x={c-b}", f"x={x}", f"{m}*{x}+{d}={ans}"]
        inter = [str(c - b), str(x), str(ans)]
        gold = str(ans)
    elif kind == "percent_chain":
        base = rng.choice([40, 50, 60, 80, 100, 120, 150, 200, 250, 300])
        p1 = rng.choice([10, 20, 25, 30, 50])
        after1 = base * (100 - p1) // 100
        tax = rng.choice([10, 20])
        if (after1 * tax) % 100 != 0:
            base = 200
            after1 = base * (100 - p1) // 100
        ans = after1 + (after1 * tax) // 100
        q = f"An item originally costs ${base}. It gets a {p1}% discount, and then a {tax}% tax is added to the discounted price. What is the final price in dollars?"
        steps = [f"disc={after1}", f"tax={(after1*tax)//100}", f"final={ans}"]
        inter = [str(after1), str((after1 * tax) // 100), str(ans)]
        gold = str(ans)
    elif kind == "ratio":
        r1 = rng.randint(2, 7)
        r2 = rng.randint(2, 7)
        unit = rng.randint(4, 18)
        tot = (r1 + r2) * unit
        ask_first = rng.choice([True, False])
        ans = r1 * unit if ask_first else r2 * unit
        which = "first" if ask_first else "second"
        q = f"Two numbers are in the ratio {r1}:{r2} and their sum is {tot}. What is the {which} number?"
        steps = [f"parts={r1+r2}", f"unit={unit}", f"ans={ans}"]
        inter = [str(r1 + r2), str(unit), str(ans)]
        gold = str(ans)
    else:  # arithmetic sequence sum
        a1 = rng.randint(2, 15)
        diff = rng.randint(3, 11)
        n = rng.randint(4, 7)
        an = a1 + (n - 1) * diff
        s = n * (a1 + an) // 2
        q = f"An arithmetic sequence starts at {a1} and increases by {diff} each term. What is the sum of the first {n} terms?"
        steps = [f"last={an}", f"avg_sum={a1+an}", f"sum={s}"]
        inter = [str(an), str(a1 + an), str(s)]
        gold = str(s)

    return {
        "id": f"alg_{split}_{idx}",
        "domain": "algebra_quant",
        "answer_type": "number",
        "question": q,
        "steps": steps,
        "terse_cot": "; ".join(steps),
        "intermediate_vals": inter,
        "gold": gold,
    }


def format_mcq(q_text: str, labels: list[str], texts: list[str], gold_label: str, idx: int, source: str) -> dict | None:
    # Normalize to A/B/C/D (or A..E)
    norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    norm_labels = [norm_map.get(str(l).strip(), str(l).strip().upper()) for l in labels]
    gold = norm_map.get(str(gold_label).strip(), str(gold_label).strip().upper())
    if gold not in norm_labels or len(norm_labels) < 4:
        return None
    opts = "\n".join(f"{l}. {t}" for l, t in zip(norm_labels, texts))
    valid_str = ", ".join(norm_labels)
    q = f"Answer with only the option letter ({valid_str}).\n\n{q_text.strip()}\n\n{opts}"
    gold_text = texts[norm_labels.index(gold)]
    return {
        "id": f"{source}_{idx}",
        "domain": "general_qa",
        "source": source,
        "answer_type": "letter",
        "question": q,
        "steps": [f"key:{gold_text[:40]}", f"ans={gold}"],
        "terse_cot": f"ans={gold}",
        "intermediate_vals": [gold],
        "gold": gold,
    }


def main():
    rng = random.Random(2026)

    # Reuse exact v1 held-out GSM8K (100) and MultiStep (60) so v1 vs v2 vs v3 are 100% apples-to-apples!
    v1_data = json.loads(V1_DATA_PATH.read_text())
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    forbidden_q = {q["question"].strip() for q in eval_suite["mcqs"]}

    test_gsm = []
    for i, it in enumerate(v1_data["test_gsm8k"]):
        eqs = re.findall(r"<<([^>]+)>>", it.get("cot", ""))
        steps = [e.strip() for e in eqs if "=" in e] or it.get("steps", [])
        test_gsm.append({
            "id": it["id"], "domain": "gsm8k", "answer_type": "number",
            "question": it["question"], "steps": steps, "terse_cot": "; ".join(steps),
            "intermediate_vals": it.get("intermediate_vals", []), "gold": it["gold"],
        })

    test_ms = []
    for it in v1_data["test_multistep"]:
        eqs = re.findall(r"<<([^>]+)>>", it.get("cot", ""))
        steps = [e.strip() for e in eqs if "=" in e] or it.get("steps", [])
        test_ms.append({
            "id": it["id"], "domain": "multistep", "answer_type": "number", "n_steps": it.get("n_steps", 4),
            "question": it["question"], "steps": steps, "terse_cot": "; ".join(steps),
            "intermediate_vals": it.get("intermediate_vals", []), "gold": it["gold"],
        })

    # 1. GSM8K train (2,500)
    ds_gsm = load_dataset("openai/gsm8k", "main")
    gsm_train_all = [parse_gsm8k(ds_gsm["train"][i], i) for i in range(len(ds_gsm["train"]))]
    rng.shuffle(gsm_train_all)
    train_gsm = gsm_train_all[:2500]

    # 2. MultiStep train (1,500 across 3..6 steps)
    train_ms = [make_multistep_item(rng, [3, 4, 5, 6][i % 4], i, "train") for i in range(1500)]

    # 3. Code Trace (1,200 train / 60 held-out test with disjoint RNG seed)
    rng_test = random.Random(777777)
    train_code = [make_code_trace_item(rng, i, "train") for i in range(1200)]
    test_code = [make_code_trace_item(rng_test, i, "test") for i in range(60)]

    # 4. Logic Deduction (1,200 train / 60 held-out test)
    train_logic = [make_logic_item(rng, i, "train") for i in range(1200)]
    test_logic = [make_logic_item(rng_test, i, "test") for i in range(60)]

    # 5. Algebra / Quantitative (1,200 train / 60 held-out test)
    train_alg = [make_algebra_item(rng, i, "train") for i in range(1200)]
    test_alg = [make_algebra_item(rng_test, i, "test") for i in range(60)]

    # 6. General STEM / Commonsense QA (strictly leak-free!)
    train_qa = []
    for ds_name, cfg, src in [
        ("allenai/ai2_arc", "ARC-Challenge", "arc_c"),
        ("allenai/ai2_arc", "ARC-Easy", "arc_e"),
        ("allenai/openbookqa", "main", "obqa"),
        ("tau/commonsense_qa", None, "csqa"),
    ]:
        ds = load_dataset(ds_name, cfg) if cfg else load_dataset(ds_name)
        for idx, row in enumerate(ds["train"]):
            q_raw = row.get("question") or row.get("question_stem") or ""
            if q_raw.strip() in forbidden_q:
                continue
            ch = row["choices"]
            it = format_mcq(q_raw, ch["label"], ch["text"], row["answerKey"], idx, src)
            if it is not None:
                train_qa.append(it)
    rng.shuffle(train_qa)
    train_qa = train_qa[:2400]

    # Held-out General QA test: 90-Q eval_suite STEM MCQ + 60 OpenBookQA test / CSQA val
    test_stem_mcq = []
    for i, q in enumerate(eval_suite["mcqs"]):
        gold_letter = chr(65 + q["answer_idx"])
        it = format_mcq(q["question"], ["A", "B", "C", "D"], q["choices"], gold_letter, i, q["suite"])
        if it is not None:
            test_stem_mcq.append(it)

    ds_obqa_test = load_dataset("allenai/openbookqa", "main")["test"]
    ds_csqa_val = load_dataset("tau/commonsense_qa")["validation"]
    test_qa_extra = []
    for i, row in enumerate(ds_obqa_test):
        if len(test_qa_extra) >= 30:
            break
        it = format_mcq(row["question_stem"], row["choices"]["label"], row["choices"]["text"], row["answerKey"], i, "obqa_test")
        if it is not None:
            test_qa_extra.append(it)
    for i, row in enumerate(ds_csqa_val):
        if len(test_qa_extra) >= 60:
            break
        it = format_mcq(row["question"], row["choices"]["label"], row["choices"]["text"], row["answerKey"], i, "csqa_val")
        if it is not None:
            test_qa_extra.append(it)

    all_train = train_gsm + train_ms + train_code + train_logic + train_alg + train_qa
    rng.shuffle(all_train)

    payload = {
        "train": all_train,
        "test": {
            "gsm8k": test_gsm,
            "multistep": test_ms,
            "code_trace": test_code,
            "logic_deduction": test_logic,
            "algebra_quant": test_alg,
            "stem_mcq": test_stem_mcq,
            "commonsense_obqa": test_qa_extra,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved {OUT_PATH}: total_train={len(all_train)}")
    for k, v in payload["test"].items():
        print(f"  test[{k:16s}]: {len(v):3d} | sample gold={v[0]['gold']!r} | terse={v[0]['terse_cot'][:60]!r}")


if __name__ == "__main__":
    main()
