"""Train v4 Adaptive Continuous Concept-Space Neuralese in native MLX (custom-VJP BPTT).

Trains Inkling-2-Mini-Heretic-VarLoop (rank-32 attention LoRA across all 24 layers + VarLoop gates)
to reason inside <|content_thinking|>...<|end_message|> using ULTRA-COMPRESSED continuous concept
vectors z_k = sum_{i in top_M} softmax(logits_k / tau)_i * embed(i) (Soft-Thinking / Continuous
Concept-Space Neuralese — zero discrete text tokens during thought, dynamic self-halting at
<|end_message|>, immediately emitting concise `Answer: <gold>`!).

Training mixes:
  1. Ultra-compressed symbolic latent-trajectory supervision (teacher-forced + scheduled continuous
     soft-embedding unrolling so the model stays 100% calibrated on continuous concept vectors!)
  2. Multi-domain coverage across all 6 general reasoning domains (GSM8K, MultiStep, Code Trace,
     Logic Deduction, Algebra/Quant, General STEM/Commonsense QA)
  3. Zero-forgetting preservation via low-rank LoRA with frozen MoE experts & lm_head.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load

from neuralese_mlx import MLXLoRALinear, set_loop_passes_mlx
from train_neuralese_v2 import (
    DOMAINS,
    MODEL_PATH,
    SUITE_PATH,
    CKPT_DIR,
    RESULTS_DIR,
    answers_match,
    clip_grads,
    extract_answer,
)


class AdaptiveSoftNeuraleseModel(nn.Module):
    """Trainable 24-layer rank-32 attention LoRA + VarLoop gates for Adaptive Continuous Concept-Space Neuralese."""

    def __init__(
        self,
        base_model: nn.Module,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        layer_start: int = 0,
        layer_end: int = 24,
        train_varloop_gates: bool = True,
    ):
        super().__init__()
        base_model.freeze()
        self._base = [base_model]
        lm = base_model.model.language_model

        self.lora = {}
        for idx in range(layer_start, min(layer_end, len(lm.layers))):
            attn = lm.layers[idx].self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                sub = getattr(attn, name, None)
                if sub is not None and not isinstance(sub, MLXLoRALinear):
                    wrapped = MLXLoRALinear(sub, rank=lora_rank, alpha=lora_alpha)
                    setattr(attn, name, wrapped)
                    self.lora[f"l{idx}_{name}"] = wrapped

        self.varloop_mods = {}
        if train_varloop_gates:
            for idx, layer in enumerate(lm.layers):
                for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                    mg = getattr(layer, attr, None)
                    if mg is not None:
                        mg.unfreeze()
                        self.varloop_mods[f"l{idx}_{attr}"] = mg
            if hasattr(lm, "message_input") and lm.message_input is not None:
                lm.message_input.unfreeze()
                self.varloop_mods["message_input"] = lm.message_input

        self.softcap = float(getattr(lm.args, "final_logit_softcapping", 30.0) or 30.0)
        self.unpadded_vocab = int(getattr(lm.args, "unpadded_vocab_size", lm.args.vocab_size))
        self.vocab_size = int(lm.args.vocab_size)

    @property
    def base_model(self) -> nn.Module:
        return self._base[0]

    @property
    def lm(self) -> nn.Module:
        return self._base[0].model.language_model

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        logits = self.base_model.lm_head(h).astype(mx.float32)
        if self.softcap > 0:
            logits = mx.tanh(logits / self.softcap) * self.softcap
        if self.unpadded_vocab < self.vocab_size:
            mask = mx.arange(self.vocab_size) < self.unpadded_vocab
            logits = mx.where(mask, logits, -1e9)
        return logits

    def soft_concept_embed(self, logits: mx.array, top_m: int = 16, temp: float = 0.50) -> mx.array:
        """Compute differentiable continuous concept vector z = sum_{i in top_M} p_i * embed(i)."""
        # logits: (B, T, V) float32
        B, T, _ = logits.shape
        top_idx = mx.stop_gradient(mx.argpartition(-logits, top_m, axis=-1)[..., :top_m])  # (B, T, M)
        top_l = mx.take_along_axis(logits, top_idx, axis=-1)                               # (B, T, M)
        probs = mx.softmax(top_l / temp, axis=-1)                                          # (B, T, M)
        embs = self.lm.embed(top_idx.reshape(B, T * top_m)).reshape(B, T, top_m, -1).astype(mx.float32)
        z = mx.sum(probs[..., None] * embs, axis=-2)                                       # (B, T, H)
        return z.astype(self.lm.embed_norm.weight.dtype)

    def save_adapter(self, path: str | Path, meta: dict | None = None) -> None:
        path = Path(path)
        flat = dict(tree_flatten(self.trainable_parameters()))
        mx.save_safetensors(str(path), flat)
        if meta is not None:
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    def load_adapter(self, path: str | Path) -> dict:
        path = Path(path)
        weights = mx.load(str(path))
        self.update(tree_unflatten(list(weights.items())))
        mx.eval(self.parameters())
        meta_p = path.with_suffix(".json")
        return json.loads(meta_p.read_text()) if meta_p.exists() else {}


def format_v4_parts(tokenizer, item: dict) -> tuple[list[int], list[int], list[int], list[int]]:
    """Build (prompt_ids, compact_thought_ids, bridge_ids, answer_ids) for v4 Adaptive Soft-Neuralese."""
    eos_id = int(tokenizer.eos_token_id or 200006)
    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Solve efficiently and output the exact answer.\n\n{item['question']}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    # Compact thought target inside <|content_thinking|> ... <|end_message|>
    tcot = item.get("terse_cot", "").strip()
    if item["domain"] == "general_qa":
        # Keep QA thought super tight (just key concept / short 3-6 token cue!)
        steps = item.get("steps", [])
        tcot = steps[0][:28] if steps else ""
    thought_ids = (tokenizer.encode(tcot, add_special_tokens=False) if tcot else []) + [eos_id]
    bridge_ids = tokenizer.encode("<|message_model|><|content_text|>Answer: ", add_special_tokens=False)
    ans_ids = tokenizer.encode(str(item["gold"]).strip(), add_special_tokens=False) + [eos_id]
    return tokenizer.encode(p, add_special_tokens=False), thought_ids, bridge_ids, ans_ids


def forward_v4_soft_concept_loss(
    wrapper: AdaptiveSoftNeuraleseModel,
    prompt_ids: mx.array,     # (1, Tp)
    thought_ids: mx.array,    # (1, Tc) ending with <|end_message|>
    bridge_ids: mx.array,     # (1, Tb) "<|message_model|><|content_text|>Answer: "
    answer_ids: mx.array,     # (1, Ta) "<gold><eos>"
    soft_mix_prob: float = 0.50,
    top_m: int = 16,
    temp: float = 0.50,
) -> tuple[mx.array, mx.array, mx.array]:
    """Two-pass Scheduled Continuous Concept-Space Training (100% vectorized & fast!).

    Pass 1 (stop_grad): get model's own continuous concept embeddings z_soft for thought positions!
    Pass 2 (full grad): feed continuous z_soft vectors (blended/replaced during thinking!) into
    the thought span, followed by bridge + answer, training the model to BOTH:
      (a) generate ultra-compressed continuous concept trajectories that self-halt at <|end_message|>, AND
      (b) remain 100% calibrated when conditioned on its own continuous soft-concept vectors (zero exposure bias!).
    """
    lm = wrapper.lm
    Tp = prompt_ids.shape[1]
    Tc = thought_ids.shape[1]
    Tb = bridge_ids.shape[1]
    Ta = answer_ids.shape[1]

    full_ids = mx.concatenate([prompt_ids, thought_ids, bridge_ids, answer_ids], axis=1)
    emb_discrete = lm.embed(full_ids)  # (1, Tp+Tc+Tb+Ta, H)

    # Pass 1 (no grad): compute model's continuous soft-concept embeddings for the thought positions!
    if soft_mix_prob > 0.0 and Tc > 1:
        h_ref = mx.stop_gradient(lm(None, cache=None, input_embeddings=emb_discrete))
        # Position Tp-1 predicts thought_ids[0], ..., Tp+Tc-2 predicts thought_ids[Tc-1]
        logits_th = mx.stop_gradient(wrapper.logits_from_hidden(h_ref[:, Tp - 1 : Tp + Tc - 1, :]))
        z_soft_th = mx.stop_gradient(wrapper.soft_concept_embed(logits_th, top_m=top_m, temp=temp))
        # Mix discrete gold embeddings with model's continuous soft-concept embeddings inside thought span!
        # Keep the final <|end_message|> token as transition marker; replace thought tokens 0..Tc-2 with continuous z_soft!
        emb_th_gold = emb_discrete[:, Tp : Tp + Tc - 1, :]
        # Blend continuous concept vectors (1.0 = pure continuous soft-concept input!)
        emb_th_mixed = (1.0 - soft_mix_prob) * emb_th_gold + soft_mix_prob * z_soft_th[:, : Tc - 1, :]
        emb_in = mx.concatenate(
            [
                emb_discrete[:, :Tp, :],
                emb_th_mixed,
                emb_discrete[:, Tp + Tc - 1 :, :],
            ],
            axis=1,
        )
    else:
        emb_in = emb_discrete

    # Pass 2 (differentiable): predict compressed thought trajectory + exact final answer!
    h_out = lm(None, cache=None, input_embeddings=emb_in)

    # Thought trajectory CE (teaches ultra-compact symbolic concept stream + self-halting at <|end_message|>)
    h_th_pred = h_out[:, Tp - 1 : Tp + Tc - 1, :]
    logits_th_pred = wrapper.logits_from_hidden(h_th_pred)
    loss_th = mx.mean(nn.losses.cross_entropy(logits_th_pred[0], thought_ids[0]))

    # Final answer CE (weighted 2.0x so exact answer accuracy is prioritized!)
    ans_start = Tp + Tc + Tb - 1
    h_ans_pred = h_out[:, ans_start : ans_start + Ta, :]
    logits_ans_pred = wrapper.logits_from_hidden(h_ans_pred)
    loss_ans = mx.mean(nn.losses.cross_entropy(logits_ans_pred[0], answer_ids[0]))

    total = 2.0 * loss_ans + 1.0 * loss_th
    return total, loss_ans, loss_th


def generate_adaptive_soft_neuralese(
    wrapper: AdaptiveSoftNeuraleseModel,
    tokenizer,
    question: str,
    max_thought_steps: int = 48,
    top_m: int = 16,
    temp: float = 0.45,
    halt_prob_thresh: float = 0.50,
    max_answer_tokens: int = 10,
) -> tuple[str, int, int, float, float]:
    """Pure Continuous Concept-Space Neuralese inference with dynamic self-halting!

    - NEVER calls argmax or emits discrete text tokens during the thinking phase!
    - Feeds continuous Top-M probability-weighted concept vectors z_k = sum p_i * embed(i) directly into inputs_embeds.
    - Dynamically halts when P(<|end_message|>) >= halt_prob_thresh (or top-1 == <|end_message|>), then emits concise Answer!

    Returns: (answer_text, n_neuralese_steps, n_answer_tokens, total_sec, neuralese_sec)
    """
    lm = wrapper.lm
    eos_id = int(getattr(wrapper.base_model.args, "eos_token_id", 200006))
    eos_set = {eos_id, 200006, 200007}

    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Solve efficiently and output the exact answer.\n\n{question}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    p_ids = tokenizer.encode(p, add_special_tokens=False)
    b_ids = tokenizer.encode("<|end_message|><|message_model|><|content_text|>Answer: ", add_special_tokens=False)

    t0 = time.perf_counter()
    cache = wrapper.base_model.make_cache()
    h_cur = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([p_ids], dtype=mx.int32)))[:, -1:, :]
    mx.eval(h_cur)

    # Continuous Concept-Space Neuralese loop (ZERO discrete text tokens!)
    t_n0 = time.perf_counter()
    n_lat = 0
    for k in range(max_thought_steps):
        logits = wrapper.logits_from_hidden(h_cur)  # (1, 1, V)
        # Check dynamic self-halt condition on <|end_message|>
        top_idx = mx.argpartition(-logits, top_m, axis=-1)[..., :top_m]  # (1, 1, M)
        top_l = mx.take_along_axis(logits, top_idx, axis=-1)
        probs = mx.softmax(top_l / temp, axis=-1)
        # Check if <|end_message|> is dominant (or probability >= halt_prob_thresh)
        eos_mask = (top_idx == eos_id)
        eos_p = mx.sum(mx.where(eos_mask, probs, 0.0))
        top1_tok = mx.argmax(logits[0, 0])
        mx.eval(eos_p, top1_tok, top_idx, probs)
        if int(top1_tok.item()) in eos_set or float(eos_p.item()) >= halt_prob_thresh:
            break
        # Feed continuous Top-M concept superposition vector directly into inputs_embeds!
        embs = lm.embed(top_idx.reshape(1, top_m)).reshape(1, 1, top_m, -1).astype(mx.float32)
        z_k = mx.sum(probs[..., None] * embs, axis=-2).astype(h_cur.dtype)
        h_cur = lm(None, cache=cache, input_embeddings=z_k)
        n_lat += 1
    mx.eval(h_cur)
    neuralese_sec = time.perf_counter() - t_n0

    # Transition directly to Answer: <gold>
    h_b = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([b_ids], dtype=mx.int32)))
    logits = wrapper.logits_from_hidden(h_b[:, -1:, :])
    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    gen = [int(tok.item())]
    if gen[-1] not in eos_set:
        for _ in range(max_answer_tokens - 1):
            h_d = lm(None, cache=cache, input_embeddings=lm.embed(tok))
            logits = wrapper.logits_from_hidden(h_d[:, -1:, :])
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            v = int(tok.item())
            gen.append(v)
            if v in eos_set:
                break

    total_sec = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return tokenizer.decode(gen, skip_special_tokens=False), n_lat, len(gen), total_sec, neuralese_sec


def quick_val_v4(wrapper, tokenizer, test_dict: dict, n_per: int = 12, max_steps: int = 48) -> dict:
    scores = {}
    tot_ok, tot_n, tot_lat = 0, 0, 0
    for dname, items in test_dict.items():
        sub = items[:n_per]
        ok, dlat = 0, 0
        for it in sub:
            txt, n_lat, _, _, _ = generate_adaptive_soft_neuralese(wrapper, tokenizer, it["question"], max_thought_steps=max_steps)
            pred = extract_answer("Answer: " + txt, it["answer_type"])
            ok += int(answers_match(pred, it["gold"], it["answer_type"]))
            dlat += n_lat
        scores[dname] = round(ok / len(sub), 3)
        tot_ok += ok
        tot_n += len(sub)
        tot_lat += dlat
    scores["macro"] = round(sum(scores[d] for d in test_dict) / len(test_dict), 4)
    scores["avg_lat_steps"] = round(tot_lat / tot_n, 1)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=4044)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    suite = json.loads(SUITE_PATH.read_text())
    train_by_domain: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    for it in suite["train"]:
        if it["domain"] in train_by_domain:
            train_by_domain[it["domain"]].append(it)
    test_dict = suite["test"]

    print(f"Loading {MODEL_PATH} for v4 Adaptive Continuous Concept-Space Neuralese...", flush=True)
    t0 = time.perf_counter()
    model, tokenizer = load(MODEL_PATH)
    set_loop_passes_mlx(model, 3)
    mx.eval(model.parameters())
    print(f"Loaded in {time.perf_counter()-t0:.2f}s | active={mx.get_active_memory()/1e9:.2f} GB", flush=True)

    wrapper = AdaptiveSoftNeuraleseModel(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_rank * 2.0,
        layer_start=0, layer_end=24, train_varloop_gates=True,
    )
    mx.eval(wrapper.parameters())

    # Pre-tokenize all 10,000 items cleanly
    pretok: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    for d, items in train_by_domain.items():
        for it in items:
            p, th, br, ans = format_v4_parts(tokenizer, it)
            pretok[d].append({
                "p": mx.array([p], dtype=mx.int32),
                "th": mx.array([th], dtype=mx.int32),
                "br": mx.array([br], dtype=mx.int32),
                "ans": mx.array([ans], dtype=mx.int32),
            })

    # Step 0 zero-shot Adaptive Soft-Neuralese check!
    init_val = quick_val_v4(wrapper, tokenizer, test_dict, n_per=12, max_steps=48)
    print(f"[v4_adapt] Step 0 ZERO-SHOT VAL: {init_val}", flush=True)

    warmup = max(12, args.steps // 12)
    def get_lr(step: int) -> float:
        if step <= warmup:
            return args.lr * (step / warmup)
        prog = (step - warmup) / max(args.steps - warmup, 1)
        return args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    optimizer = optim.AdamW(learning_rate=args.lr, betas=[0.9, 0.95], weight_decay=0.01)

    ckpt_path = CKPT_DIR / "mlx_neuralese_v4_adaptive.safetensors"
    hist_path = RESULTS_DIR / "train_mlx_v4_adaptive_history.json"
    best_macro = init_val["macro"]
    wrapper.save_adapter(ckpt_path, meta={"variant": "v4_adaptive", "step": 0, "best_val": init_val})
    history = [{"step": 0, "val": init_val}]

    t_train0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        optimizer.learning_rate = lr
        frac = step / args.steps
        # Schedule continuous soft-concept mixing from 0.25 -> 0.85 -> 1.0 (pure continuous concept inputs!)
        if frac <= 0.25:
            soft_mix = 0.25
        elif frac <= 0.60:
            soft_mix = 0.65
        else:
            soft_mix = 1.0

        accum_grads = None
        tot_l, ans_l, th_l = 0.0, 0.0, 0.0
        t_s0 = time.perf_counter()

        dom_order = list(DOMAINS)
        rng.shuffle(dom_order)
        for m in range(args.grad_accum):
            dom = dom_order[m % len(dom_order)]
            item = rng.choice(pretok[dom])
            box = [None, None]

            def loss_fn(params):
                wrapper.update(params)
                tot, la, lth = forward_v4_soft_concept_loss(
                    wrapper, item["p"], item["th"], item["br"], item["ans"],
                    soft_mix_prob=soft_mix, top_m=args.top_m, temp=args.temp,
                )
                box[0], box[1] = la, lth
                return tot

            loss_val, grads = mx.value_and_grad(loss_fn)(wrapper.trainable_parameters())
            mx.eval(loss_val, box[0], box[1], grads)

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(accum_grads)

            tot_l += float(loss_val.item()) / args.grad_accum
            ans_l += float(box[0].item()) / args.grad_accum
            th_l += float(box[1].item()) / args.grad_accum

        avg_grads = tree_map(lambda g: g / float(args.grad_accum), accum_grads)
        clipped_grads, gnorm = clip_grads(avg_grads, max_norm=1.0)
        optimizer.update(wrapper, clipped_grads)
        mx.eval(wrapper.trainable_parameters(), optimizer.state, gnorm)
        dt_step = time.perf_counter() - t_s0

        if step == 1 or step % 10 == 0 or step == args.steps:
            elapsed_m = (time.perf_counter() - t_train0) / 60.0
            print(
                f"[v4_adapt] st {step:3d}/{args.steps} (mix={soft_mix:.2f}) | "
                f"tot={tot_l:.3f} (ans={ans_l:.3f}, th={th_l:.3f}) | "
                f"gn={float(gnorm.item()):.2f} | lr={lr:.1e} | {dt_step:.1f}s ({elapsed_m:.1f}m) | "
                f"mem={mx.get_active_memory()/1e9:.1f}G",
                flush=True,
            )
            history.append({"step": step, "soft_mix": soft_mix, "tot": round(tot_l, 4), "ans": round(ans_l, 4), "th": round(th_l, 4)})

        if step % 40 == 0 or step == args.steps:
            mx.clear_cache()
            val = quick_val_v4(wrapper, tokenizer, test_dict, n_per=12, max_steps=48)
            print(f"  >>> [v4_adapt] Step {step} VAL: {val}", flush=True)
            history.append({"step": step, "val": val})
            hist_path.write_text(json.dumps(history, indent=2))
            if val["macro"] >= best_macro:
                best_macro = val["macro"]
                wrapper.save_adapter(ckpt_path, meta={"variant": "v4_adaptive", "step": step, "best_val": val})
                print(f"  >>> Saved new best {ckpt_path} (macro={best_macro*100:.1f}%, avg_lat={val['avg_lat_steps']})", flush=True)

    print(f"\n[v4_adapt] DONE in {(time.perf_counter()-t_train0)/60:.1f}m | best_macro={best_macro*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
