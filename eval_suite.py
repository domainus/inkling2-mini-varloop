"""
Comprehensive Variable-Depth Evaluation Suite for Inkling-2-Mini.

Measures at depths L = 1..6 (plus L = 7, 8 extrapolation on PPL/hidden drift):
  1. Multi-domain held-out NLL / Perplexity (WikiText-2, GSM8K, MBPP)
  2. Exact KL(P_stock^(3) || P_model^(L)) and Top-1 agreement vs untouched stock L=3
  3. Relative hidden-state step norm ||h^(L) - h^(L-1)|| / ||h^(L)|| (period-3 vs fixed-point)
  4. 90-question STEM/CS/Physics/Logic MCQ log-likelihood accuracy (ARC-Challenge + MMLU)
  5. Optional (--with-gen): Greedy generative GSM8K exact accuracy, MBPP pass@1 unit-test execution,
     and 4-gram repetition/degeneration rate across L = 1..6.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

from varloop_model import forward_multi_depth

DATA_DIR = Path("/Users/ryan/.t3/scratch/2026-12-07-delete-all-the-unused-models-f8d3053b/data")
REF_CACHE = DATA_DIR / "eval_stock_L3_ref.pt"


def ngram_repetition_ratio(text: str, n: int = 4) -> float:
    toks = text.split()
    if len(toks) < n + 4:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


def extract_number_from_generation(text: str) -> str | None:
    # Prefer answer after </think> or <|end_message|> if present
    cleaned = text
    for marker in ("<|end_message|>", "</think>"):
        if marker in cleaned:
            parts = cleaned.split(marker)
            # Pick the last non-empty part if it has digits
            for part in reversed(parts):
                if re.search(r"\d", part):
                    cleaned = part
                    break
    # Look for #### N or boxed{N} or final number
    m = re.search(r"####\s*([-+]?[\d,\.]+)", cleaned)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    m = re.search(r"\\boxed\{([-+]?[\d,\.]+)\}", cleaned)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
    if not nums:
        return None
    return nums[-1].replace(",", "").rstrip(".")


def numbers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def extract_python_code(text: str) -> str:
    # Strip thinking block if present
    cleaned = text
    for marker in ("<|end_message|>", "</think>"):
        if marker in cleaned:
            parts = cleaned.split(marker)
            for part in reversed(parts):
                if "def " in part:
                    cleaned = part
                    break
    m = re.search(r"```(?:python)?\s*\n(.*?)```", cleaned, re.DOTALL)
    if m:
        return m.group(1).strip()
    idx = cleaned.find("def ")
    if idx != -1:
        return cleaned[idx:].strip()
    return cleaned.strip()


def run_mbpp_tests(code: str, test_imports: list[str], test_list: list[str]) -> bool:
    prog = "\n".join(test_imports) + "\n\n" + code + "\n\n" + "\n".join(test_list) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(prog)
        tpath = tf.name
    try:
        res = subprocess.run(
            [sys.executable, tpath],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(tpath)
        except OSError:
            pass


@torch.no_grad()
def evaluate_ppl_and_kl(
    model,
    tok,
    passages: list[dict],
    depths: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    save_stock_ref: bool = False,
) -> dict:
    ref_data = None
    if not save_stock_ref and REF_CACHE.exists():
        ref_data = torch.load(REF_CACHE, map_location="cpu", weights_only=True)

    stock_ref_out = {} if save_stock_ref else None

    # Accumulators
    nll_sum = {L: 0.0 for L in depths}
    tok_cnt = {L: 0 for L in depths}
    dom_nll = {d: {L: 0.0 for L in depths} for d in ("wiki", "math", "code")}
    dom_cnt = {d: {L: 0 for L in depths} for d in ("wiki", "math", "code")}
    kl_sum = {L: 0.0 for L in depths}
    top1_sum = {L: 0.0 for L in depths}
    hstep_sum = {L: 0.0 for L in depths if L > 1}
    hstep_cnt = {L: 0 for L in depths if L > 1}

    for idx, p in enumerate(passages):
        ids = tok.encode(p["text"], add_special_tokens=False)[:320]
        x = torch.tensor([ids], dtype=torch.long, device="mps")
        outs = forward_multi_depth(model, x, depths=depths, use_checkpointing=False, freeze_pre_loop=True)
        labels = x[0, 1:]  # [T-1]
        T_eff = labels.numel()

        if save_stock_ref:
            # Store top-128 probs & top-1 id of stock L=3
            ref_logits = outs[3][0][0, :-1, :].float()  # [T-1, V]
            ref_logp = F.log_softmax(ref_logits, dim=-1)
            top_logp, top_ids = torch.topk(ref_logp, k=128, dim=-1)
            top_p = top_logp.exp()
            tail_p = (1.0 - top_p.sum(dim=-1)).clamp(min=1e-7)
            stock_ref_out[p["id"]] = {
                "top_ids": top_ids.to(torch.int32).cpu(),
                "top_p": top_p.to(torch.float16).cpu(),
                "top_logp": top_logp.to(torch.float16).cpu(),
                "tail_p": tail_p.to(torch.float16).cpu(),
            }
            ref_item = stock_ref_out[p["id"]]
        else:
            ref_item = ref_data[p["id"]] if ref_data is not None else None

        prev_h = None
        for L in depths:
            logits_L, h_L = outs[L]
            shift_logits = logits_L[0, :-1, :].float()  # [T-1, V]
            ce = F.cross_entropy(shift_logits, labels, reduction="sum").item()
            nll_sum[L] += ce
            tok_cnt[L] += T_eff
            dom = p["domain"]
            dom_nll[dom][L] += ce
            dom_cnt[dom][L] += T_eff

            if ref_item is not None:
                logp_L = F.log_softmax(shift_logits, dim=-1)
                t_ids = ref_item["top_ids"].to("mps", dtype=torch.long)
                t_p = ref_item["top_p"].to("mps", dtype=torch.float32)
                t_logp = ref_item["top_logp"].to("mps", dtype=torch.float32)
                t_tail = ref_item["tail_p"].to("mps", dtype=torch.float32)

                s_logp = logp_L.gather(-1, t_ids)
                s_p_sum = s_logp.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
                s_tail_logp = torch.log((1.0 - s_p_sum).clamp(min=1e-7))
                kl_tok = (t_p * (t_logp - s_logp)).sum(dim=-1) + t_tail * (torch.log(t_tail) - s_tail_logp)
                kl_sum[L] += kl_tok.clamp(min=0.0).sum().item()

                pred_top1 = shift_logits.argmax(dim=-1)
                ref_top1 = t_ids[:, 0]
                top1_sum[L] += (pred_top1 == ref_top1).float().sum().item()

            h_cur = h_L[0].float()
            if prev_h is not None and L > 1:
                rel_step = ((h_cur - prev_h).norm(dim=-1) / h_cur.norm(dim=-1).clamp(min=1e-6)).mean().item()
                hstep_sum[L] += rel_step
                hstep_cnt[L] += 1
            prev_h = h_cur

    if save_stock_ref:
        torch.save(stock_ref_out, REF_CACHE)
        print(f"Saved stock L=3 reference distribution cache to {REF_CACHE}", flush=True)

    summary = {}
    for L in depths:
        nll = nll_sum[L] / tok_cnt[L]
        summary[str(L)] = {
            "nll": round(nll, 5),
            "ppl": round(math.exp(min(nll, 20.0)), 4),
            "kl_vs_stock_L3": round(kl_sum[L] / tok_cnt[L], 5) if (save_stock_ref or ref_data) else None,
            "top1_agree_vs_stock_L3": round(top1_sum[L] / tok_cnt[L], 4) if (save_stock_ref or ref_data) else None,
            "rel_hidden_step": round(hstep_sum[L] / hstep_cnt[L], 5) if L > 1 else None,
            "by_domain_nll": {
                d: round(dom_nll[d][L] / dom_cnt[d][L], 5) for d in ("wiki", "math", "code")
            },
        }
    return summary


@torch.no_grad()
def evaluate_mcqs(model, tok, mcqs: list[dict], depths: tuple[int, ...] = (1, 2, 3, 4, 5, 6)) -> dict:
    # Single-token A/B/C/D scoring with closed thinking block so we get clean direct-answer logits
    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    letter_ids_t = torch.tensor(letter_ids, dtype=torch.long, device="mps")

    correct = {L: 0 for L in depths}
    by_suite = {s: {L: 0 for L in depths} for s in ("arc_challenge", "mmlu_cs", "mmlu_physics", "mmlu_logic")}
    suite_tot = {s: 0 for s in ("arc_challenge", "mmlu_cs", "mmlu_physics", "mmlu_logic")}

    for q in mcqs:
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(q["choices"]))
        user_msg = (
            f"Answer the following multiple-choice question with only the letter (A, B, C, or D).\n\n"
            f"{q['question']}\n\n{opts}"
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # Close empty thinking block + prefix "Answer: " so next token is cleanly A/B/C/D
        prompt = prompt + "<|content_thinking|><|end_message|><|message_model|><|content_text|>The correct answer is "
        ids = tok.encode(prompt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device="mps")
        outs = forward_multi_depth(model, x, depths=depths, use_checkpointing=False, freeze_pre_loop=True)

        gold = q["answer_idx"]
        suite = q["suite"]
        suite_tot[suite] += 1
        for L in depths:
            last_logits = outs[L][0][0, -1, letter_ids_t]
            pred = int(last_logits.argmax().item())
            if pred == gold:
                correct[L] += 1
                by_suite[suite][L] += 1

    n = len(mcqs)
    res = {}
    for L in depths:
        res[str(L)] = {
            "accuracy": round(correct[L] / n, 4),
            "correct": correct[L],
            "total": n,
            "by_suite": {s: round(by_suite[s][L] / suite_tot[s], 4) for s in suite_tot},
        }
    return res


@torch.no_grad()
def evaluate_generative(
    model,
    tok,
    gen_gsm: list[dict],
    gen_mbpp: list[dict],
    depths: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    n_gsm: int = 10,
    n_mbpp: int = 6,
) -> dict:
    results = {}
    for L in depths:
        model.config.loop_num_passes = L
        gsm_ok = 0
        gsm_rep = []
        gsm_samples = []

        for item in gen_gsm[:n_gsm]:
            prompt = tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": f"Solve this math problem concisely and end with #### <number>.\n\n{item['question']}",
                    }
                ],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="low",
                return_dict=True,
                return_tensors="pt",
            ).to("mps")
            plen = prompt["input_ids"].shape[-1]
            out = model.generate(**prompt, max_new_tokens=224, do_sample=False, use_cache=True)
            gen_txt = tok.decode(out[0][plen:], skip_special_tokens=False)
            pred = extract_number_from_generation(gen_txt)
            ok = numbers_match(pred, item["gold"])
            gsm_ok += int(ok)
            rep = ngram_repetition_ratio(gen_txt)
            gsm_rep.append(rep)
            if len(gsm_samples) < 2:
                gsm_samples.append({
                    "id": item["id"],
                    "gold": item["gold"],
                    "pred": pred,
                    "ok": ok,
                    "rep4": round(rep, 3),
                    "snippet": gen_txt[:180],
                })

        mbpp_ok = 0
        mbpp_rep = []
        for item in gen_mbpp[:n_mbpp]:
            prompt = tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Write a concise Python function for the following task. "
                            f"Output only the Python code in a ```python block.\n\n{item['prompt']}"
                        ),
                    }
                ],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="none",
                return_dict=True,
                return_tensors="pt",
            ).to("mps")
            plen = prompt["input_ids"].shape[-1]
            out = model.generate(**prompt, max_new_tokens=224, do_sample=False, use_cache=True)
            gen_txt = tok.decode(out[0][plen:], skip_special_tokens=False)
            code = extract_python_code(gen_txt)
            passed = run_mbpp_tests(code, item["test_imports"], item["test_list"])
            mbpp_ok += int(passed)
            mbpp_rep.append(ngram_repetition_ratio(gen_txt))

        all_rep = gsm_rep + mbpp_rep
        degen_rate = sum(1 for r in all_rep if r > 0.25) / max(len(all_rep), 1)
        results[str(L)] = {
            "gsm8k_acc": round(gsm_ok / n_gsm, 4),
            "gsm8k_correct": gsm_ok,
            "gsm8k_total": n_gsm,
            "mbpp_pass1": round(mbpp_ok / n_mbpp, 4),
            "mbpp_correct": mbpp_ok,
            "mbpp_total": n_mbpp,
            "mean_rep4": round(sum(all_rep) / max(len(all_rep), 1), 4),
            "degen_rate": round(degen_rate, 4),
            "samples": gsm_samples,
        }
        print(
            f"  [GEN L={L}] GSM8K={gsm_ok}/{n_gsm} ({gsm_ok/n_gsm*100:.1f}%) | "
            f"MBPP={mbpp_ok}/{n_mbpp} ({mbpp_ok/n_mbpp*100:.1f}%) | "
            f"degen={degen_rate*100:.1f}% (rep4={sum(all_rep)/len(all_rep):.3f})",
            flush=True,
        )
    return results


def run_eval(model_path: str, out_json: str, save_stock_ref: bool = False, with_gen: bool = False):
    t0 = time.time()
    suite = json.loads((DATA_DIR / "eval_suite.json").read_text())
    tok = AutoTokenizer.from_pretrained(model_path)
    model = Inkling2LoopForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "mps"}, low_cpu_mem_usage=True
    )
    model.eval()
    print(f"Loaded {model_path} in {time.time()-t0:.1f}s", flush=True)

    print("\n--- 1. Evaluating Multi-Domain PPL & KL (L=1..8) ---", flush=True)
    ppl_res = evaluate_ppl_and_kl(model, tok, suite["ppl_passages"], depths=(1, 2, 3, 4, 5, 6, 7, 8), save_stock_ref=save_stock_ref)
    for L in ("1", "2", "3", "4", "5", "6", "7", "8"):
        r = ppl_res[L]
        print(
            f"  L={L}: NLL={r['nll']:.4f} | PPL={r['ppl']:6.2f} | "
            f"KL_vs_S3={str(r['kl_vs_stock_L3']):>7s} | Top1={str(r['top1_agree_vs_stock_L3']):>6s} | "
            f"dH={str(r['rel_hidden_step']):>7s} | dom={r['by_domain_nll']}",
            flush=True,
        )

    print("\n--- 2. Evaluating 90 STEM/CS/Physics/Logic MCQs (L=1..6) ---", flush=True)
    mcq_res = evaluate_mcqs(model, tok, suite["mcqs"], depths=(1, 2, 3, 4, 5, 6))
    for L in ("1", "2", "3", "4", "5", "6"):
        r = mcq_res[L]
        print(f"  L={L}: MCQ={r['correct']}/{r['total']} ({r['accuracy']*100:5.1f}%) | {r['by_suite']}", flush=True)

    gen_res = None
    if with_gen:
        print("\n--- 3. Evaluating Generative GSM8K & MBPP (L=1..6) ---", flush=True)
        gen_res = evaluate_generative(model, tok, suite["gen_gsm"], suite["gen_mbpp"], depths=(1, 2, 3, 4, 5, 6))

    payload = {
        "model_path": model_path,
        "elapsed_sec": round(time.time() - t0, 1),
        "ppl_and_kl": ppl_res,
        "mcq": mcq_res,
        "generative": gen_res,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full evaluation report to {out_json} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-stock-ref", action="store_true")
    ap.add_argument("--with-gen", action="store_true")
    args = ap.parse_args()
    run_eval(args.model, args.out, save_stock_ref=args.save_stock_ref, with_gen=args.with_gen)
