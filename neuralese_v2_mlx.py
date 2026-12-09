"""v2/v3 General Neuralese architecture for Inkling-2-Mini-Heretic-VarLoop in native MLX.

Upgrades over v1:
  1. Full 24-layer rank-32 attention LoRA (q, k, v, o, gate) + trainable VarLoop message_gate & attn_res queries
  2. GatedRecurrentNeuraleseBridge: GRU-gated persistent continuous working-memory register c_k across K steps
  3. Dual-Channel Soft-Neuralese option (soft_vocab=True): differentiable Top-M sparse vocabulary superposition
     blended via learned context+step gate with the continuous GRU latent channel (100% continuous, zero argmax!)
  4. True CODI Self-Distillation (hidden-state SmoothL1+Cosine + answer KL from Terse-CoT Teacher)
     + 4-Stage COCONUT Progressive Step Replacement Curriculum + Intermediate-Value Probe
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from neuralese_mlx import MLXLoRALinear, MLXLatentValueProbe, set_loop_passes_mlx


class GatedRecurrentNeuraleseBridge(nn.Module):
    """GRU-gated continuous thought bridge + optional Dual-Channel Top-M Soft-Vocab Superposition."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck: int = 1536,
        max_k: int = 24,
        target_embed_rms: float = 0.96,
        soft_vocab: bool = False,
        soft_top_m: int = 32,
        init_soft_bias: float = 0.8,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_k = max_k
        self.soft_vocab = soft_vocab
        self.soft_top_m = soft_top_m

        self.h_norm_w = mx.ones((hidden_size,), dtype=mx.float32)
        self.c_norm_w = mx.ones((hidden_size,), dtype=mx.float32)

        # GRU-style gated update on [h_norm, c_norm] -> persistent working memory c_k
        b_in = 1.0 / math.sqrt(2 * hidden_size)
        self.w_upd = mx.random.uniform(-b_in, b_in, shape=(2 * hidden_size, hidden_size), dtype=mx.float32)
        self.b_upd = mx.full((hidden_size,), -1.0, dtype=mx.float32)  # bias toward preserving/gradual update
        self.w_down = mx.random.uniform(-b_in, b_in, shape=(2 * hidden_size, bottleneck), dtype=mx.float32)
        self.w_up = mx.zeros((bottleneck, hidden_size), dtype=mx.float32)

        self.out_scale = mx.array(float(target_embed_rms), dtype=mx.float32)
        self.step_emb = mx.random.normal((max_k, hidden_size), dtype=mx.float32) * (0.02 * target_embed_rms)
        self.start_emb = mx.random.normal((1, 1, hidden_size), dtype=mx.float32) * (0.02 * target_embed_rms)

        if soft_vocab:
            # Learned temperature (exp(log_temp)) and context+step mixing gate between continuous & soft-vocab
            self.log_temp = mx.array(math.log(0.75), dtype=mx.float32)
            self.w_mix = mx.zeros((hidden_size, 1), dtype=mx.float32)
            self.b_mix = mx.full((max_k,), float(init_soft_bias), dtype=mx.float32)

    def _rms_match(self, raw: mx.array) -> mx.array:
        rms = mx.sqrt(mx.mean(raw * raw, axis=-1, keepdims=True) + 1e-6)
        scale = mx.clip(mx.abs(self.out_scale), 0.05, 20.0)
        return (raw / rms) * scale

    def step(
        self,
        h_prev: mx.array,
        c_prev: mx.array | None,
        step_idx: int,
        logits_fn=None,
        embed_fn=None,
    ) -> tuple[mx.array, mx.array]:
        """Compute next continuous Neuralese input embedding z_k and updated latent register c_k."""
        dtype = h_prev.dtype
        h_f = h_prev.astype(mx.float32)
        h_n = mx.fast.rms_norm(h_f, self.h_norm_w, 1e-6)
        c_f = h_f if c_prev is None else c_prev.astype(mx.float32)
        c_n = mx.fast.rms_norm(c_f, self.c_norm_w, 1e-6)

        inp = mx.concatenate([h_n, c_n], axis=-1)  # (B, 1, 2H)
        upd = mx.sigmoid(inp @ self.w_upd + self.b_upd)
        cand = nn.silu(inp @ self.w_down) @ self.w_up
        c_new = (1.0 - upd) * c_n + upd * (h_n + cand)

        k = min(step_idx, self.max_k - 1)
        cont_raw = c_new + self.step_emb[k].reshape(1, 1, -1)
        if step_idx == 0:
            cont_raw = cont_raw + self.start_emb
        z_cont = self._rms_match(cont_raw)

        if self.soft_vocab and logits_fn is not None and embed_fn is not None:
            logits = logits_fn(h_prev)  # (B, 1, V) float32
            M = self.soft_top_m
            # Differentiable sparse Top-M superposition over the vocabulary manifold!
            top_idx = mx.stop_gradient(mx.argpartition(-logits, M, axis=-1)[..., :M])  # (B, 1, M)
            top_logits = mx.take_along_axis(logits, top_idx, axis=-1)                 # (B, 1, M)
            temp = mx.clip(mx.exp(self.log_temp), 0.15, 3.0)
            probs = mx.softmax(top_logits / temp, axis=-1)                            # (B, 1, M)
            # Embed top-M tokens -> (B, 1, M, H)
            B = top_idx.shape[0]
            top_embs = embed_fn(top_idx.reshape(B, M)).reshape(B, 1, M, -1).astype(mx.float32)
            z_soft = mx.sum(probs[..., None] * top_embs, axis=-2)                     # (B, 1, H)
            alpha = mx.sigmoid(h_n @ self.w_mix + self.b_mix[k])                      # (B, 1, 1)
            z_out = self._rms_match((1.0 - alpha) * z_cont + alpha * z_soft)
        else:
            z_out = z_cont

        return z_out.astype(dtype), c_new.astype(dtype)


class GeneralNeuraleseV2(nn.Module):
    """Full 24-layer LoRA + VarLoop gates + GatedRecurrentNeuraleseBridge (+ optional Soft-Vocab)."""

    def __init__(
        self,
        base_model: nn.Module,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        layer_start: int = 0,
        layer_end: int = 24,
        train_varloop_gates: bool = True,
        soft_vocab: bool = False,
        soft_top_m: int = 32,
        max_k: int = 24,
        bottleneck: int = 1536,
    ):
        super().__init__()
        base_model.freeze()
        self._base = [base_model]
        lm = base_model.model.language_model
        H = int(lm.args.hidden_size)

        sample_ids = mx.arange(100, 1100, dtype=mx.int32)[None, :]
        emb = lm.embed(sample_ids).astype(mx.float32)
        self.embed_rms = float(mx.mean(mx.sqrt(mx.mean(emb * emb, axis=-1))).item())

        self.lora = {}
        for idx in range(layer_start, min(layer_end, len(lm.layers))):
            attn = lm.layers[idx].self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                sub = getattr(attn, name, None)
                if sub is not None and not isinstance(sub, MLXLoRALinear):
                    wrapped = MLXLoRALinear(sub, rank=lora_rank, alpha=lora_alpha)
                    setattr(attn, name, wrapped)
                    self.lora[f"l{idx}_{name}"] = wrapped

        # Optionally unfreeze VarLoop message_gate + attn_res queries so the vertical loop co-adapts!
        self.varloop_mods = {}
        if train_varloop_gates:
            for idx, layer in enumerate(lm.layers):
                for attr in ("attn_message_gate", "mlp_message_gate"):
                    mg = getattr(layer, attr, None)
                    if mg is not None:
                        mg.unfreeze()
                        self.varloop_mods[f"l{idx}_{attr}"] = mg
            if hasattr(lm, "message_input") and lm.message_input is not None:
                lm.message_input.unfreeze()
                self.varloop_mods["message_input"] = lm.message_input

        self.bridge = GatedRecurrentNeuraleseBridge(
            H,
            bottleneck=bottleneck,
            max_k=max_k,
            target_embed_rms=self.embed_rms,
            soft_vocab=soft_vocab,
            soft_top_m=soft_top_m,
        )
        self.probe = MLXLatentValueProbe(H)
        self.soft_vocab = soft_vocab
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

    def param_counts(self) -> dict[str, int]:
        tp = self.trainable_parameters()
        n_lora = sum(v.size for _, v in tree_flatten(tp.get("lora", {})))
        n_vl = sum(v.size for _, v in tree_flatten(tp.get("varloop_mods", {})))
        n_br = sum(v.size for _, v in tree_flatten(tp.get("bridge", {})))
        n_pr = sum(v.size for _, v in tree_flatten(tp.get("probe", {})))
        return {
            "lora": int(n_lora),
            "varloop_gates": int(n_vl),
            "bridge": int(n_br),
            "probe_train_only": int(n_pr),
            "inference_trainable": int(n_lora + n_vl + n_br),
        }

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


def _smooth_l1(diff: mx.array, beta: float = 0.5) -> mx.array:
    ad = mx.abs(diff)
    return mx.mean(mx.where(ad < beta, 0.5 * ad * ad / beta, ad - 0.5 * beta))


def _cosine_loss(a: mx.array, b: mx.array) -> mx.array:
    a_n = a / (mx.sqrt(mx.sum(a * a, axis=-1, keepdims=True)) + 1e-6)
    b_n = b / (mx.sqrt(mx.sum(b * b, axis=-1, keepdims=True)) + 1e-6)
    return mx.mean(1.0 - mx.sum(a_n * b_n, axis=-1))


def _kl_div_logits(student_logits: mx.array, teacher_logits: mx.array, temp: float = 2.0) -> mx.array:
    t_probs = mx.softmax(teacher_logits / temp, axis=-1)
    t_logp = mx.log(mx.clip(t_probs, 1e-8, 1.0))
    s_logp = student_logits / temp - mx.logsumexp(student_logits / temp, axis=-1, keepdims=True)
    return mx.mean(mx.sum(t_probs * (t_logp - s_logp), axis=-1)) * (temp * temp)


def forward_codi_coconut_loss(
    wrapper: GeneralNeuraleseV2,
    prompt_ids: mx.array,            # (1, Tp) ending in <|content_thinking|>
    teacher_cot_ids: mx.array | None,# (1, Tc) full terse CoT tokens (for CODI teacher)
    stage_rem_cot_ids: mx.array | None,  # (1, Tr) remaining text CoT after K continuous steps (COCONUT stages 1..3; None in Stage 4!)
    suffix_ids: mx.array,            # (1, Ts) "<|end_message|><|message_model|><|content_text|>#### "
    answer_ids: mx.array,            # (1, Ta) "<gold><eos>"
    K: int,
    aux_pairs: list[tuple[int, int]] | None = None,
    *,
    w_teacher_cot: float = 0.15,
    w_hidden_align: float = 0.50,
    w_kl: float = 0.30,
    w_aux: float = 0.25,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Unified CODI Self-Distillation + COCONUT Progressive Replacement loss."""
    lm = wrapper.lm
    Ts = suffix_ids.shape[1]
    Ta = answer_ids.shape[1]

    # --- 1. CODI Teacher Forward (Explicit Terse CoT) ---
    h_teacher_ans = None
    logits_teacher_ans = None
    loss_teacher = mx.array(0.0, dtype=mx.float32)

    if teacher_cot_ids is not None and teacher_cot_ids.shape[1] > 0:
        t_seq = mx.concatenate([prompt_ids, teacher_cot_ids, suffix_ids, answer_ids], axis=1)
        h_t_all = lm(None, cache=None, input_embeddings=lm.embed(t_seq))
        Tp = prompt_ids.shape[1]
        Tc = teacher_cot_ids.shape[1]
        # Position of last suffix token ("#### ") predicting answer_ids[0]
        ans_start = Tp + Tc + Ts - 1
        h_teacher_ans = mx.stop_gradient(h_t_all[:, ans_start : ans_start + Ta, :].astype(mx.float32))
        logits_t_ans = wrapper.logits_from_hidden(h_t_all[:, ans_start : ans_start + Ta, :])
        logits_teacher_ans = mx.stop_gradient(logits_t_ans)
        if w_teacher_cot > 0.0:
            # Small CE on Teacher's terse CoT + answer keeps explicit reasoning sharp
            t_targets = mx.concatenate([teacher_cot_ids, suffix_ids, answer_ids], axis=1)[0]
            h_t_pred = h_t_all[:, Tp - 1 : Tp - 1 + t_targets.shape[0], :]
            loss_teacher = mx.mean(nn.losses.cross_entropy(wrapper.logits_from_hidden(h_t_pred)[0], t_targets))

    # --- 2. Student Forward (Prompt -> K Continuous Neuralese Steps -> [Optional COCONUT rem CoT] -> Suffix -> Answer) ---
    cache = wrapper.base_model.make_cache()
    h_p = lm(None, cache=cache, input_embeddings=lm.embed(prompt_ids))
    h_cur = h_p[:, -1:, :]
    c_cur = None

    latent_states: list[mx.array] = []
    if K > 0:
        for k in range(K):
            z_in, c_cur = wrapper.bridge.step(
                h_cur,
                c_cur,
                step_idx=k,
                logits_fn=wrapper.logits_from_hidden if wrapper.soft_vocab else None,
                embed_fn=lm.embed if wrapper.soft_vocab else None,
            )
            h_cur = lm(None, cache=cache, input_embeddings=z_in)
            latent_states.append(h_cur)

    # Concatenate remaining COCONUT text steps (if in Stage 1..3) + suffix + answer
    if stage_rem_cot_ids is not None and stage_rem_cot_ids.shape[1] > 0:
        Tr = stage_rem_cot_ids.shape[1]
        tail_ids = mx.concatenate([stage_rem_cot_ids, suffix_ids, answer_ids], axis=1)
        h_tail = lm(None, cache=cache, input_embeddings=lm.embed(tail_ids))
        # Predict stage_rem_cot_ids[0] from h_cur, then rest shifted!
        h_for_all = mx.concatenate([h_cur, h_tail[:, :-1, :]], axis=1)  # predicts tail_ids!
        logits_rem = wrapper.logits_from_hidden(h_for_all[:, :Tr, :])
        loss_rem_cot = mx.mean(nn.losses.cross_entropy(logits_rem[0], stage_rem_cot_ids[0]))
        h_s_ans = h_for_all[:, Tr + Ts : Tr + Ts + Ta, :]
        logits_s_ans = wrapper.logits_from_hidden(h_s_ans)
        loss_ans = mx.mean(nn.losses.cross_entropy(logits_s_ans[0], answer_ids[0])) + 0.5 * loss_rem_cot
    else:
        tail_ids = mx.concatenate([suffix_ids, answer_ids], axis=1)
        h_tail = lm(None, cache=cache, input_embeddings=lm.embed(tail_ids))
        h_s_ans = h_tail[:, Ts - 1 : Ts - 1 + Ta, :]
        logits_s_ans = wrapper.logits_from_hidden(h_s_ans)
        loss_ans = mx.mean(nn.losses.cross_entropy(logits_s_ans[0], answer_ids[0]))

    # --- 3. CODI Hidden-State + Logit Distillation (aligns Student post-Neuralese state to Teacher Explicit CoT!) ---
    loss_hid = mx.array(0.0, dtype=mx.float32)
    loss_kl = mx.array(0.0, dtype=mx.float32)
    if h_teacher_ans is not None:
        h_s_f = h_s_ans.astype(mx.float32)
        loss_hid = _smooth_l1(h_s_f - h_teacher_ans) + _cosine_loss(h_s_f, h_teacher_ans)
        loss_kl = _kl_div_logits(logits_s_ans, logits_teacher_ans, temp=2.0)

    # --- 4. Auxiliary Intermediate-State Supervision (training-only probe) ---
    loss_aux = mx.array(0.0, dtype=mx.float32)
    if K > 0 and aux_pairs and w_aux > 0.0:
        valid = [(sk, tid) for sk, tid in aux_pairs if 0 <= sk < K and tid >= 0]
        if valid:
            h_aux = mx.concatenate([latent_states[sk][0] for sk, _ in valid], axis=0)
            y_aux = mx.array([tid for _, tid in valid], dtype=mx.int32)
            loss_aux = mx.mean(nn.losses.cross_entropy(wrapper.logits_from_hidden(wrapper.probe(h_aux)), y_aux))

    total = (
        loss_ans
        + w_teacher_cot * loss_teacher
        + w_hidden_align * loss_hid
        + w_kl * loss_kl
        + w_aux * loss_aux
    )
    return total, {
        "total": total,
        "ans": loss_ans,
        "hid": loss_hid,
        "kl": loss_kl,
        "aux": loss_aux,
        "teacher": loss_teacher,
    }


def generate_neuralese_v2(
    wrapper: GeneralNeuraleseV2,
    tokenizer,
    prompt_ids: list[int],
    suffix_ids: list[int],
    K: int = 8,
    max_new_tokens: int = 12,
) -> tuple[str, int, float, float]:
    """Run v2/v3 Neuralese inference: prefill -> K continuous thoughts -> concise direct answer."""
    lm = wrapper.lm
    eos_id = int(getattr(wrapper.base_model.args, "eos_token_id", 200006))

    t0 = time.perf_counter()
    cache = wrapper.base_model.make_cache()
    h_p = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([prompt_ids], dtype=mx.int32)))
    h_cur = h_p[:, -1:, :]
    c_cur = None
    mx.eval(h_cur)

    t_n0 = time.perf_counter()
    if K > 0:
        for k in range(K):
            z_in, c_cur = wrapper.bridge.step(
                h_cur,
                c_cur,
                step_idx=k,
                logits_fn=wrapper.logits_from_hidden if wrapper.soft_vocab else None,
                embed_fn=lm.embed if wrapper.soft_vocab else None,
            )
            h_cur = lm(None, cache=cache, input_embeddings=z_in)
        mx.eval(h_cur)
    neuralese_sec = time.perf_counter() - t_n0

    h_s = lm(None, cache=cache, input_embeddings=lm.embed(mx.array([suffix_ids], dtype=mx.int32)))
    logits = wrapper.logits_from_hidden(h_s[:, -1:, :])
    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    gen = [int(tok.item())]

    if gen[-1] != eos_id:
        for _ in range(max_new_tokens - 1):
            h_d = lm(None, cache=cache, input_embeddings=lm.embed(tok))
            logits = wrapper.logits_from_hidden(h_d[:, -1:, :])
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            v = int(tok.item())
            gen.append(v)
            if v == eos_id:
                break

    total_sec = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return tokenizer.decode(gen, skip_special_tokens=False), len(gen), total_sec, neuralese_sec
