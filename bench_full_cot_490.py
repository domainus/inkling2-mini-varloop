"""Unhandicapped Full CoT (max_tokens=512, L=3) baseline on ALL 490 zero-overlap problems + base oQ4e NLL check."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig

from bench_neuralese_v4_oq4e import set_loop_passes_omlx
from train_neuralese_v2 import answers_match, extract_answer

MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
SUITE_PATH = Path("data/general_neuralese_suite.json")
EVAL_SUITE_PATH = Path("data/eval_suite.json")
OUT_PATH = Path("results/full_cot_490_unhandicapped.json")


async def run_all():
    suite = json.loads(SUITE_PATH.read_text())
    test_dict = suite["test"]

    cfg = SchedulerConfig(max_num_seqs=64, paged_ssd_cache_dir=None)
    eng = BatchedEngine(MODEL, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes_omlx(target, 3)
    tok = eng._tokenizer

    # 1. Measure base oQ4e L=3 NLL across wiki / math / code (exact zero-regression targets!)
    eval_suite = json.loads(EVAL_SUITE_PATH.read_text())
    dom_nll = {"wiki": 0.0, "math": 0.0, "code": 0.0}
    dom_cnt = {"wiki": 0, "math": 0, "code": 0}
    for p in eval_suite["ppl_passages"]:
        ids = tok.encode(p["text"], add_special_tokens=False)[:384]
        logits = target(mx.array([ids], dtype=mx.int32))[0, :-1, :].astype(mx.float32)
        labels = mx.array(ids[1:], dtype=mx.int32)
        dom_nll[p["domain"]] += float(mx.sum(nn.losses.cross_entropy(logits, labels)).item())
        dom_cnt[p["domain"]] += len(ids) - 1
    base_nll = {
        "overall": round(sum(dom_nll.values()) / sum(dom_cnt.values()), 4),
        "by_domain": {d: round(dom_nll[d] / dom_cnt[d], 4) for d in dom_nll},
    }
    print(f"Base oQ4e L=3 NLL: {base_nll}", flush=True)

    # 2. Measure true B=1 single-stream Full CoT latency on 35 stratified problems (5/domain)
    b1_times = {}
    b1_toks = {}
    for dname, items in test_dict.items():
        dt_sum, tk_sum = 0.0, 0
        for it in items[:5]:
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            t0 = time.perf_counter()
            o = await eng.generate(prompt, max_tokens=512, temperature=0.0)
            dt_sum += time.perf_counter() - t0
            tk_sum += o.completion_tokens
        b1_times[dname] = dt_sum / 5.0
        b1_toks[dname] = tk_sum / 5.0
        print(f"  [Full CoT B=1 sample] {dname:16s}: avg_tok={b1_toks[dname]:5.1f} | avg_ms={b1_times[dname]*1000:6.1f}ms ({b1_toks[dname]/b1_times[dname]:.1f} tok/s)", flush=True)

    # 3. Run unhandicapped Full CoT (max_tokens=512) on ALL 490 problems via BatchedEngine B=64
    res = {}
    tot_ok, tot_n, tot_tok = 0, 0, 0
    t_all0 = time.perf_counter()
    for dname, items in test_dict.items():
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            for it in items
        ]
        t0 = time.perf_counter()
        outs = await asyncio.gather(*[eng.generate(p, max_tokens=512, temperature=0.0) for p in prompts])
        dt = time.perf_counter() - t0
        ok = 0
        dtoks = 0
        for o, it in zip(outs, items):
            pred = extract_answer(o.text, it["answer_type"])
            ok += int(answers_match(pred, it["gold"], it["answer_type"]))
            dtoks += o.completion_tokens
        n = len(items)
        avg_tok = dtoks / n
        # Estimate single-stream ms using exact measured B=1 tok/s on this domain!
        b1_tps = b1_toks[dname] / max(b1_times[dname], 1e-6)
        est_b1_ms = 1000.0 * avg_tok / max(b1_tps, 1e-6)
        res[dname] = {
            "n": n,
            "correct": ok,
            "accuracy": round(ok / n, 4),
            "avg_tokens": round(avg_tok, 1),
            "batched_sec": round(dt, 2),
            "batched_prob_s": round(n / dt, 3),
            "b1_measured_tok_s": round(b1_tps, 1),
            "b1_est_avg_ms": round(est_b1_ms, 1),
            "b1_est_ok_s": round((ok / n) / (est_b1_ms / 1000.0), 3),
        }
        tot_ok += ok
        tot_n += n
        tot_tok += dtoks
        print(
            f"  [Full CoT 490] {dname:16s}: {100*ok/n:5.1f}% ({ok:3d}/{n:3d}) | "
            f"avg_tok={avg_tok:5.1f} | B1_est={est_b1_ms:6.1f}ms | batch={n/dt:.2f} prob/s",
            flush=True,
        )

    tot_batch_sec = time.perf_counter() - t_all0
    avg_b1_ms = sum(res[d]["b1_est_avg_ms"] * res[d]["n"] for d in test_dict) / tot_n
    res["_overall"] = {
        "n": tot_n,
        "correct": tot_ok,
        "accuracy": round(tot_ok / tot_n, 4),
        "macro_accuracy": round(sum(res[d]["accuracy"] for d in test_dict) / len(test_dict), 4),
        "avg_tokens": round(tot_tok / tot_n, 1),
        "b1_est_avg_ms": round(avg_b1_ms, 1),
        "b1_est_ok_s": round((tot_ok / tot_n) / (avg_b1_ms / 1000.0), 3),
        "batched_total_sec": round(tot_batch_sec, 2),
        "batched_prob_s": round(tot_n / tot_batch_sec, 3),
    }
    print(
        f"\n>>> FULL CoT 490 UNHANDICAPPED: micro={res['_overall']['accuracy']*100:.2f}% "
        f"macro={res['_overall']['macro_accuracy']*100:.2f}% | avg_tok={res['_overall']['avg_tokens']} | "
        f"B1_avg_ms={res['_overall']['b1_est_avg_ms']}ms ({res['_overall']['b1_est_ok_s']} ok/s) | "
        f"batched={res['_overall']['batched_prob_s']} prob/s",
        flush=True,
    )

    OUT_PATH.write_text(json.dumps({"base_nll_L3": base_nll, "full_cot_490": res}, indent=2))
    await eng.stop()


if __name__ == "__main__":
    asyncio.run(run_all())
