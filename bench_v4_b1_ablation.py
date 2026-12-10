"""Apples-to-Apples B=1 Single-User Benchmark & Ablations on Untouched External Benchmarks (oQ4e NAX).

Table 1 (TRUE B=1 vs B=1 on exact same oQ4e oMLX runtime, 240 stratified external items = 40 x 6 suites:
  gsm8k, math500, gpqa_diamond, mmlu_pro, arc_challenge, bbh):
  1. Full CoT (oQ4e L=3, B=1, unhandicapped max_tokens=512)
  2. Full CoT + DSpark (oQ4e L=3, B=1, lossless speculative decoding)
  3. Terse Symbolic CoT + DSpark (oQ4e L=3 & L=2, B=1, lossless speculative decoding)
  4. Pristine Soft Thinking (Fixed L=1, L=2, L=3, B=1)
  5. Compact Reasoning Sub-Vocab lm_head Ablation (16k vs 32k vs 201k on Pristine Soft Thinking B=1!)
  6. v11 Difficulty-Aware On-Policy Soft Thinking (PointerBank L=2 & L=3, B=1)
  7. NOVEL 2D Vertical x Horizontal Dynamic-Depth Soft Thinking (`L_t x K`, Trained VerticalDepthRouter
     pi_theta on Pristine Base AND v11, sweeping threshold operating points to map the B=1 Pareto curve!)
  8. Nested 5-Fold CV Calibrated Cascade (zero threshold leakage: every fold's thresholds fit strictly
     on the other 4 folds!) + full Pareto curve at fixed escalation budgets: 0%, 10%, 25%, 50%, 100%!

Also runs a strictly-labeled Full-Stack Migration reference (PyTorch MPS BF16 L=3 = 16.85 tok/s).
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx
from omlx.engine.batched import BatchedEngine
from omlx.scheduler import SchedulerConfig
from omlx.utils.model_loading import load_text_model

from neuralese_2d_engine import CompactReasoningHead, VerticalDepthRouter, solve_single_2d
from neuralese_champion_engine import set_loop_passes_omlx
from neuralese_hyper_engine import NeuralesePointerBank
from run_fast_varloop import load_varloop_dspark_drafter
from v4_eval_utils import grade_v4_item

BASE_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
V11_ADAPTER = "checkpoints/mlx_neuralese_v11_adapter.safetensors"
ROUTER_CKPT = "checkpoints/mlx_2d_depth_router.safetensors"
BENCH_PATH = Path("data/v4_external_benchmarks.json")
OUT_PATH = Path("results/eval_v4_b1_apples_to_apples.json")
RAW_DIR = Path("results/v4_b1_raw")

SUITES = ["gsm8k", "math500", "gpqa_diamond", "mmlu_pro", "arc_challenge", "bbh"]
BASE_BRIDGE = "<|end_message|><|message_model|><|content_text|>Answer:"


def build_prompt(tok, question: str, style: str = "standard", add_think_prefix: bool = False) -> str:
    if style == "terse":
        content = (
            "Solve using compact symbolic steps (equations/key facts only, minimal prose) "
            f"and end with `Answer: <final answer>`.\n\n{question}"
        )
    else:
        content = f"Solve step by step and end with `Answer: <final answer>`.\n\n{question}"
    p = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, reasoning_effort="low",
    )
    if add_think_prefix:
        p = p + "<|message_model|><|content_thinking|>"
    return p


def summarize_records(items: list[dict], recs: list[dict]) -> dict[str, Any]:
    by_suite: dict[str, list[dict]] = defaultdict(list)
    for it, r in zip(items, recs):
        by_suite[it["benchmark"]].append(r)
    out_s = {}
    for s in SUITES:
        sub = by_suite[s]
        n = len(sub)
        ok = sum(int(x["correct"]) for x in sub)
        out_s[s] = {
            "n": n, "correct": ok, "accuracy": round(ok / max(n, 1), 4),
            "avg_ms": round(sum(x["ms"] for x in sub) / max(n, 1), 1),
            "avg_steps": round(sum(x["steps"] for x in sub) / max(n, 1), 1),
            "avg_L": round(sum(x.get("avg_L", 3.0) for x in sub) / max(n, 1), 3),
        }
    tot_n = len(recs)
    tot_ok = sum(int(x["correct"]) for x in recs)
    avg_ms = sum(x["ms"] for x in recs) / max(tot_n, 1)
    avg_steps = sum(x["steps"] for x in recs) / max(tot_n, 1)
    avg_L = sum(x.get("avg_L", 3.0) for x in recs) / max(tot_n, 1)
    return {
        "overall": {
            "n": tot_n, "correct": tot_ok,
            "micro_accuracy": round(tot_ok / max(tot_n, 1), 4),
            "macro_accuracy": round(sum(out_s[s]["accuracy"] for s in SUITES) / len(SUITES), 4),
            "avg_ms": round(avg_ms, 1),
            "prob_per_sec": round(1000.0 / max(avg_ms, 1e-6), 4),
            "avg_steps": round(avg_steps, 1),
            "avg_L": round(avg_L, 3),
        },
        "by_benchmark": out_s,
    }


async def run_b1_discrete_engine(
    items: list[dict],
    style: str = "standard",
    depth: int = 3,
    use_dspark: bool = False,
    max_tokens: int = 512,
    tag: str = "",
) -> tuple[list[dict], dict[str, Any]]:
    """True B=1 sequential single-user execution on oMLX BatchedEngine (with optional lossless DSpark!)."""
    cfg = SchedulerConfig(max_num_seqs=4, paged_ssd_cache_dir=None)
    eng = BatchedEngine(BASE_MODEL, scheduler_config=cfg)
    await eng.start()
    target = eng.prepare_dflash_target()
    set_loop_passes_omlx(target, depth)
    tok = eng._tokenizer
    if use_dspark:
        drafter = load_varloop_dspark_drafter(BASE_MODEL, target, num_passes=depth, depth=7)
        eng.set_dflash_drafter(drafter)

    # Warmup
    wp = build_prompt(tok, "What is 2+2?", style=style, add_think_prefix=False)
    _ = await eng.generate(wp, max_tokens=32, temperature=0.0)

    recs = []
    t_all = time.perf_counter()
    for idx, it in enumerate(items):
        p = build_prompt(tok, it["question"], style=style, add_think_prefix=False)
        t0 = time.perf_counter()
        o = await eng.generate(p, max_tokens=max_tokens, temperature=0.0)
        ms = (time.perf_counter() - t0) * 1000.0
        ok, pred = grade_v4_item(o.text, it["gold"], it["answer_type"])
        recs.append({
            "id": it["id"], "benchmark": it["benchmark"], "correct": ok, "pred": pred,
            "steps": int(o.completion_tokens), "ms": round(ms, 1), "avg_L": float(depth),
        })
        if (idx + 1) % 60 == 0:
            cur_acc = 100.0 * sum(r["correct"] for r in recs) / len(recs)
            cur_ms = sum(r["ms"] for r in recs) / len(recs)
            print(f"    [{tag}] {idx+1}/{len(items)} | acc={cur_acc:5.2f}% | avg_ms={cur_ms:6.1f}ms ({time.perf_counter()-t_all:.0f}s)", flush=True)

    await eng.stop()
    mx.clear_cache()
    return recs, summarize_records(items, recs)


def run_b1_soft_mode(
    model,
    tok,
    items: list[dict],
    tag: str,
    l_max: int = 3,
    force_depth: int | None = 3,
    router: VerticalDepthRouter | None = None,
    compact_head: CompactReasoningHead | None = None,
    exit_thresh_1: float = 0.72,
    exit_thresh_2: float = 0.62,
    max_thought_steps: int = 240,
    style: str = "standard",
) -> tuple[list[dict], dict[str, Any]]:
    recs = []
    t_all = time.perf_counter()
    for idx, it in enumerate(items):
        p = build_prompt(tok, it["question"], style=style, add_think_prefix=True)
        r = solve_single_2d(
            model, tok, p, bridge_text=BASE_BRIDGE, l_max=l_max,
            force_depth=force_depth, router=router, compact_head=compact_head,
            exit_thresh_1=exit_thresh_1, exit_thresh_2=exit_thresh_2,
            max_thought_steps=max_thought_steps, temp=0.35, max_ans_tokens=24,
        )
        ok, pred = grade_v4_item("Answer: " + r["text"], it["gold"], it["answer_type"])
        recs.append({
            "id": it["id"], "benchmark": it["benchmark"], "correct": ok, "pred": pred,
            "steps": r["n_lat"] + r["n_ans"], "n_lat": r["n_lat"], "ms": r["ms"],
            "avg_L": r["avg_L"], "conf": r["conf"], "mean_step_conf": r["mean_step_conf"],
            "mean_entropy": r["mean_entropy"], "depth_hist": r["depth_hist"],
        })
        if (idx + 1) % 60 == 0:
            cur_acc = 100.0 * sum(x["correct"] for x in recs) / len(recs)
            cur_ms = sum(x["ms"] for x in recs) / len(recs)
            cur_L = sum(x["avg_L"] for x in recs) / len(recs)
            print(f"    [{tag}] {idx+1}/{len(items)} | acc={cur_acc:5.2f}% | avg_ms={cur_ms:6.1f}ms | avg_L={cur_L:.2f} ({time.perf_counter()-t_all:.0f}s)", flush=True)
    mx.clear_cache()
    return recs, summarize_records(items, recs)


def nested_5fold_cv_pareto(
    items: list[dict],
    fast_recs: list[dict],
    strong_recs: list[dict],
) -> dict[str, Any]:
    """Strict Nested 5-Fold Cross-Validation Cascade & Fixed-Budget Pareto Curves (0%, 10%, 25%, 50%, 100%).

    Zero threshold leakage:
      - Partition items deterministically into 5 stratified folds (balanced across all 6 benchmarks).
      - For every fold k, learn the uncertainty score quantile / threshold strictly on the other 4 folds.
      - Evaluate ONLY on held-out fold k, then aggregate out-of-fold predictions across all N items!
    """
    N = len(items)
    # Stratified 5-fold assignment
    fold_of = [0] * N
    by_s: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        by_s[it["benchmark"]].append(i)
    for s, idxs in by_s.items():
        for j, idx in enumerate(idxs):
            fold_of[idx] = j % 5

    # Continuous uncertainty score (higher = more uncertain -> escalate first!)
    def unc_score(r: dict) -> float:
        # Purely unsupervised confidence/entropy/saturation signals from Tier 1 (NO label peek!)
        cap_pen = 1.0 if r.get("n_lat", 0) >= 200 else 0.0
        return (1.0 - float(r.get("conf", 1.0))) * 1.5 + float(r.get("mean_entropy", 0.5)) * 0.6 + (1.0 - float(r.get("mean_step_conf", 0.8))) + cap_pen

    scores = [unc_score(r) for r in fast_recs]
    pareto_budgets = {}
    for pct in (0, 10, 25, 50, 100):
        oof_recs = [None] * N
        n_esc_total = 0
        for fold in range(5):
            tr_scores = sorted([scores[i] for i in range(N) if fold_of[i] != fold], reverse=True)
            if pct == 0:
                thresh = 1e9
            elif pct == 100:
                thresh = -1e9
            else:
                k_cut = max(0, min(len(tr_scores) - 1, int(round(len(tr_scores) * (pct / 100.0))) - 1))
                thresh = tr_scores[k_cut]
            for i in range(N):
                if fold_of[i] == fold:
                    if scores[i] >= thresh:
                        r2 = dict(strong_recs[i])
                        r2["ms"] = round(fast_recs[i]["ms"] + strong_recs[i]["ms"], 1)
                        oof_recs[i] = r2
                        n_esc_total += 1
                    else:
                        oof_recs[i] = dict(fast_recs[i])
        summ = summarize_records(items, oof_recs)  # type: ignore[arg-type]
        summ["overall"]["actual_escalation_pct"] = round(100.0 * n_esc_total / N, 1)
        pareto_budgets[f"budget_{pct}pct"] = summ

    # Also nested 5-fold CV optimal (sth, ath) grid fit strictly on 4 training folds -> evaluated on held-out fold!
    oof_cv_recs = [None] * N
    fold_chosen = []
    n_cv_esc = 0
    for fold in range(5):
        tr_idx = [i for i in range(N) if fold_of[i] != fold]
        va_idx = [i for i in range(N) if fold_of[i] == fold]
        best_cfg = None
        for sth in (0.70, 0.76, 0.82, 0.86):
            for ath in (0.80, 0.90, 0.95, 0.98):
                ok_tr = 0; ms_tr = 0.0
                for i in tr_idx:
                    esc = (fast_recs[i]["conf"] < ath or fast_recs[i]["mean_step_conf"] < sth)
                    ok_tr += int(strong_recs[i]["correct"] if esc else fast_recs[i]["correct"])
                    ms_tr += fast_recs[i]["ms"] + (strong_recs[i]["ms"] if esc else 0.0)
                # Accuracy-per-second trade-off objective: maximize acc - 0.015 * (avg_ms / 1000)
                obj = (ok_tr / len(tr_idx)) - 0.015 * (ms_tr / (len(tr_idx) * 1000.0))
                if best_cfg is None or obj > best_cfg[0]:
                    best_cfg = (obj, sth, ath)
        _, b_sth, b_ath = best_cfg  # type: ignore[misc]
        fold_chosen.append({"fold": fold, "sth": b_sth, "ath": b_ath})
        for i in va_idx:
            esc = (fast_recs[i]["conf"] < b_ath or fast_recs[i]["mean_step_conf"] < b_sth)
            if esc:
                r2 = dict(strong_recs[i])
                r2["ms"] = round(fast_recs[i]["ms"] + strong_recs[i]["ms"], 1)
                oof_cv_recs[i] = r2; n_cv_esc += 1
            else:
                oof_cv_recs[i] = dict(fast_recs[i])
    cv_summ = summarize_records(items, oof_cv_recs)  # type: ignore[arg-type]
    cv_summ["overall"]["actual_escalation_pct"] = round(100.0 * n_cv_esc / N, 1)
    cv_summ["fold_thresholds"] = fold_chosen
    return {"fixed_budget_pareto": pareto_budgets, "nested_5fold_cv_optimal": cv_summ}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads(BENCH_PATH.read_text())
    items = []
    for s in SUITES:
        for idx in bench["b1_core_indices"][s]:
            items.append(bench["benchmarks"][s][idx])
    print(f"Loaded B=1 Apples-to-Apples External Core Suite: N={len(items)} (40 x 6 suites)", flush=True)

    results: dict[str, Any] = {"n_items": len(items), "suites": SUITES, "methods": {}}

    # 1. Discrete CoT Baselines at B=1 (exact same oQ4e oMLX engine!)
    print("\n=== PART 1: TRUE B=1 DISCRETE CoT & TERSE CoT + DSPARK BASELINES (oQ4e) ===", flush=True)
    for tag, style, depth, dspark, max_t in [
        ("FullCoT_L3_B1", "standard", 3, False, 512),
        ("FullCoT_L3_DSpark_B1", "standard", 3, True, 512),
        ("TerseCoT_L3_DSpark_B1", "terse", 3, True, 384),
        ("TerseCoT_L2_DSpark_B1", "terse", 2, True, 384),
    ]:
        rf = RAW_DIR / f"{tag}.json"
        if rf.exists():
            recs = json.loads(rf.read_text())
            summ = summarize_records(items, recs)
        else:
            recs, summ = asyncio.run(run_b1_discrete_engine(items, style=style, depth=depth, use_dspark=dspark, max_tokens=max_t, tag=tag))
            rf.write_text(json.dumps(recs))
        results["methods"][tag] = summ
        ov = summ["overall"]
        print(f"  [{tag:24s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms/prob | steps={ov['avg_steps']:5.1f}", flush=True)

    cot_b1_ms = results["methods"]["FullCoT_L3_B1"]["overall"]["avg_ms"]

    # 2. Load Pristine Base oQ4e + v11 PointerBank + Trained 2D VerticalDepthRouter + Compact Heads!
    print("\n=== PART 2: TRUE B=1 SOFT THINKING, COMPACT HEAD ABLATION, v11 & 2D DYNAMIC-DEPTH ===", flush=True)
    model, tok = load_text_model(BASE_MODEL)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())

    router = VerticalDepthRouter()
    router.load_weights_file(ROUTER_CKPT)
    bank_v11 = NeuralesePointerBank(model, V11_ADAPTER, lora_scale=2.0)
    head16 = CompactReasoningHead(model, tok, vocab_size=16384)
    head32 = CompactReasoningHead(model, tok, vocab_size=32768)

    # Warmup
    _ = solve_single_2d(model, tok, build_prompt(tok, "What is 2+2?", add_think_prefix=True), l_max=3, force_depth=3, max_thought_steps=10)

    raw_store: dict[str, list[dict]] = {}

    # 2a. Fixed-depth Pristine Soft Thinking (L=1, L=2, L=3)
    bank_v11.disable()
    for tag, fd, hd in [
        ("Pristine_Soft_L1_201k", 1, None),
        ("Pristine_Soft_L2_201k", 2, None),
        ("Pristine_Soft_L3_201k", 3, None),
    ]:
        recs, summ = run_b1_soft_mode(model, tok, items, tag=tag, l_max=3, force_depth=fd, compact_head=hd, max_thought_steps=240)
        results["methods"][tag] = summ; raw_store[tag] = recs
        (RAW_DIR / f"{tag}.json").write_text(json.dumps(recs))
        ov = summ["overall"]
        print(f"  [{tag:28s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({cot_b1_ms/ov['avg_ms']:.2f}x CoT) | steps={ov['avg_steps']:5.1f} | avg_L={ov['avg_L']:.2f}", flush=True)

    # 2b. Compact Reasoning Sub-Vocab lm_head Ablation (16k vs 32k vs 201k on exact same L=3 Soft Thinking!)
    for tag, hd in [("Pristine_Soft_L3_Compact16k", head16), ("Pristine_Soft_L3_Compact32k", head32)]:
        recs, summ = run_b1_soft_mode(model, tok, items, tag=tag, l_max=3, force_depth=3, compact_head=hd, max_thought_steps=240)
        results["methods"][tag] = summ; raw_store[tag] = recs
        (RAW_DIR / f"{tag}.json").write_text(json.dumps(recs))
        ov = summ["overall"]
        print(f"  [{tag:28s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({cot_b1_ms/ov['avg_ms']:.2f}x CoT) | steps={ov['avg_steps']:5.1f}", flush=True)

    # Decide scientifically if compact32k is Pareto-positive vs 201k!
    acc_201 = results["methods"]["Pristine_Soft_L3_201k"]["overall"]["micro_accuracy"]
    ms_201  = results["methods"]["Pristine_Soft_L3_201k"]["overall"]["avg_ms"]
    acc_32  = results["methods"]["Pristine_Soft_L3_Compact32k"]["overall"]["micro_accuracy"]
    ms_32   = results["methods"]["Pristine_Soft_L3_Compact32k"]["overall"]["avg_ms"]
    compact32_pareto = (ms_32 < ms_201) and (acc_32 >= acc_201 - 0.005)
    results["compact_head_decision"] = {
        "full_201k": {"acc": acc_201, "ms": ms_201},
        "compact_32k": {"acc": acc_32, "ms": ms_32},
        "compact_16k": {"acc": results["methods"]["Pristine_Soft_L3_Compact16k"]["overall"]["micro_accuracy"], "ms": results["methods"]["Pristine_Soft_L3_Compact16k"]["overall"]["avg_ms"]},
        "keep_compact32k": compact32_pareto,
    }
    use_head = head32 if compact32_pareto else None
    print(f"  >>> Compact Head Ablation Verdict: keep_compact32k={compact32_pareto} (201k: {acc_201*100:.2f}%/{ms_201:.0f}ms vs 32k: {acc_32*100:.2f}%/{ms_32:.0f}ms)", flush=True)

    # 2c. NOVEL 2D Vertical x Horizontal Dynamic-Depth Soft Thinking (`L_t x K`) on Pristine Base!
    # Sweep 3 operating points (HighPrecision, Balanced, Fast) to cleanly map the 2D B=1 Pareto curve!
    for tag, t1, t2 in [
        ("Pristine_2D_HighPrec", 0.85, 0.80),
        ("Pristine_2D_Balanced", 0.72, 0.65),
        ("Pristine_2D_Fast",     0.50, 0.45),
    ]:
        recs, summ = run_b1_soft_mode(
            model, tok, items, tag=tag, l_max=3, force_depth=None, router=router,
            compact_head=use_head, exit_thresh_1=t1, exit_thresh_2=t2, max_thought_steps=240,
        )
        results["methods"][tag] = summ; raw_store[tag] = recs
        (RAW_DIR / f"{tag}.json").write_text(json.dumps(recs))
        ov = summ["overall"]
        print(f"  [{tag:28s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({cot_b1_ms/ov['avg_ms']:.2f}x CoT) | steps={ov['avg_steps']:5.1f} | avg_L={ov['avg_L']:.2f}", flush=True)

    # 2d. v11 Difficulty-Aware On-Policy Adapter (PointerBank enabled!) — Fixed L=2, Fixed L=3, AND 2D Dynamic-Depth!
    bank_v11.enable()
    for tag, fd, rtr, t1, t2 in [
        ("v11_Soft_L2",          2, None,   0.0,  0.0),
        ("v11_Soft_L3",          3, None,   0.0,  0.0),
        ("v11_2D_Dynamic_Depth", None, router, 0.80, 0.72),
    ]:
        recs, summ = run_b1_soft_mode(
            model, tok, items, tag=tag, l_max=3, force_depth=fd, router=rtr,
            compact_head=use_head, exit_thresh_1=t1, exit_thresh_2=t2, max_thought_steps=220,
        )
        results["methods"][tag] = summ; raw_store[tag] = recs
        (RAW_DIR / f"{tag}.json").write_text(json.dumps(recs))
        ov = summ["overall"]
        print(f"  [{tag:28s}] micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({cot_b1_ms/ov['avg_ms']:.2f}x CoT) | steps={ov['avg_steps']:5.1f} | avg_L={ov['avg_L']:.2f}", flush=True)
    bank_v11.disable()

    # 3. Leak-Free Nested 5-Fold CV Cascade & Full Pareto Curves (0%, 10%, 25%, 50%, 100%)
    print("\n=== PART 3: LEAK-FREE NESTED 5-FOLD CV CASCADE & PARETO CURVES ===", flush=True)
    results["nested_cv_v11L2_to_PristineL3"] = nested_5fold_cv_pareto(
        items, raw_store["v11_Soft_L2"], raw_store["Pristine_Soft_L3_201k"]
    )
    results["nested_cv_v11_2D_to_PristineL3"] = nested_5fold_cv_pareto(
        items, raw_store["v11_2D_Dynamic_Depth"], raw_store["Pristine_Soft_L3_201k"]
    )
    for cname in ("nested_cv_v11L2_to_PristineL3", "nested_cv_v11_2D_to_PristineL3"):
        print(f"  [{cname}]", flush=True)
        for bk, bv in results[cname]["fixed_budget_pareto"].items():
            ov = bv["overall"]
            print(f"    {bk:12s} (esc={ov['actual_escalation_pct']:4.1f}%): micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({cot_b1_ms/ov['avg_ms']:.2f}x CoT)", flush=True)
        ov = results[cname]["nested_5fold_cv_optimal"]["overall"]
        print(f"    NESTED-5CV  (esc={ov['actual_escalation_pct']:4.1f}%): micro={ov['micro_accuracy']*100:5.2f}% macro={ov['macro_accuracy']*100:5.2f}% | {ov['avg_ms']:6.1f} ms ({cot_b1_ms/ov['avg_ms']:.2f}x CoT)", flush=True)

    # Add apples-to-apples speedups vs FullCoT_L3_B1 AND strictly labeled Full-Stack BF16 migration speedup
    cot_avg_toks = results["methods"]["FullCoT_L3_B1"]["overall"]["avg_steps"]
    bf16_est_ms = (cot_avg_toks / 16.85) * 1000.0
    results["full_stack_bf16_ref_ms"] = round(bf16_est_ms, 1)
    for k, v in results["methods"].items():
        ms = v["overall"]["avg_ms"]
        v["overall"]["speedup_vs_oq4e_b1_cot"] = round(cot_b1_ms / ms, 2)
        v["overall"]["full_stack_migration_vs_bf16_b1"] = round(bf16_est_ms / ms, 2)

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved complete B=1 apples-to-apples benchmark to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
