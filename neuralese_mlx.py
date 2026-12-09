"""Native MLX Neuralese (Continuous Latent Thought) module for Inkling-2-Mini-Heretic-VarLoop.

Works directly with our custom-kernel backward VJPs (depth_attention, relative_attention,
expert_routing) for fast native Apple Silicon MLX BPTT training & zero-lm_head latent inference!
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class MLXLoRALinear(nn.Module):
    """Low-rank adapter around a frozen MLX Linear or QuantizedLinear."""

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.freeze()
        # Infer in_features, out_features
        w = base.weight
        if isinstance(base, nn.QuantizedLinear):
            out_f = w.shape[0]
            in_f = (w.shape[1] * 32) // base.bits
        else:
            out_f, in_f = w.shape[0], w.shape[1]
        self.rank = rank
        self.scale = float(alpha / rank)
        bound = 1.0 / math.sqrt(in_f)
        self.lora_a = mx.random.uniform(-bound, bound, shape=(in_f, rank), dtype=mx.float32)
        self.lora_b = mx.zeros((rank, out_f), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        delta = (x.astype(mx.float32) @ self.lora_a) @ self.lora_b
        return base_out + (delta * self.scale).astype(base_out.dtype)


class MLXNeuraleseBridge(nn.Module):
    """Maps final hidden state h_t -> next continuous input embedding z_{t+1} on the embed manifold."""

    def __init__(self, hidden_size: int, bottleneck: int = 1024, max_k: int = 16, target_embed_rms: float = 1.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_k = max_k
        self.in_norm_w = mx.ones((hidden_size,), dtype=mx.float32)
        b1 = 1.0 / math.sqrt(hidden_size)
        self.w_down = mx.random.uniform(-b1, b1, shape=(hidden_size, bottleneck), dtype=mx.float32)
        self.w_up = mx.zeros((bottleneck, hidden_size), dtype=mx.float32)
        self.res_scale = mx.array(1.0, dtype=mx.float32)
        self.out_scale = mx.array(float(target_embed_rms), dtype=mx.float32)
        self.step_emb = mx.random.normal((max_k, hidden_size), dtype=mx.float32) * (0.02 * target_embed_rms)
        self.start_emb = mx.random.normal((1, 1, hidden_size), dtype=mx.float32) * (0.02 * target_embed_rms)

    def __call__(self, h_prev: mx.array, step_idx: int) -> mx.array:
        dtype = h_prev.dtype
        x = h_prev.astype(mx.float32)
        normed = mx.fast.rms_norm(x, self.in_norm_w, 1e-6)
        delta = nn.silu(normed @ self.w_down) @ self.w_up
        k = min(step_idx, self.max_k - 1)
        raw = self.res_scale * normed + delta + self.step_emb[k].reshape(1, 1, -1)
        if step_idx == 0:
            raw = raw + self.start_emb
        rms = mx.sqrt(mx.mean(raw * raw, axis=-1, keepdims=True) + 1e-6)
        scale = mx.clip(mx.abs(self.out_scale), 0.05, 20.0)
        return ((raw / rms) * scale).astype(dtype)


class MLXLatentValueProbe(nn.Module):
    """Training-only probe projecting latent thought h_k into lm_head space for intermediate-value supervision."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.norm_w = mx.ones((hidden_size,), dtype=mx.float32)
        self.proj = mx.eye(hidden_size, dtype=mx.float32)

    def __call__(self, h: mx.array) -> mx.array:
        x = mx.fast.rms_norm(h.astype(mx.float32), self.norm_w, 1e-6)
        return (x @ self.proj).astype(h.dtype)


class NeuraleseWrapper(nn.Module):
    """Top-level trainable container holding LoRA modules + NeuraleseBridge + LatentValueProbe."""

    def __init__(
        self,
        base_model: nn.Module,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        layer_start: int = 6,
        layer_end: int = 24,
        with_bridge: bool = True,
        max_k: int = 16,
        bottleneck: int = 1024,
    ):
        super().__init__()
        base_model.freeze()
        self._base = [base_model]  # keep frozen base outside trainable tree
        lm = base_model.model.language_model
        H = int(lm.args.hidden_size)

        # Measure empirical RMS norm of embed(tokens)
        sample_ids = mx.arange(100, 1100, dtype=mx.int32)[None, :]
        emb = lm.embed(sample_ids).astype(mx.float32)
        self.embed_rms = float(mx.mean(mx.sqrt(mx.mean(emb * emb, axis=-1))).item())

        self.lora = {}
        for idx in range(layer_start, min(layer_end, len(lm.layers))):
            attn = lm.layers[idx].self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sub = getattr(attn, name, None)
                if sub is not None and not isinstance(sub, MLXLoRALinear):
                    wrapped = MLXLoRALinear(sub, rank=lora_rank, alpha=lora_alpha)
                    setattr(attn, name, wrapped)
                    self.lora[f"l{idx}_{name}"] = wrapped

        self.with_bridge = with_bridge
        if with_bridge:
            self.bridge = MLXNeuraleseBridge(H, bottleneck=bottleneck, max_k=max_k, target_embed_rms=self.embed_rms)
            self.probe = MLXLatentValueProbe(H)
        else:
            self.bridge = None
            self.probe = None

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
        from mlx.utils import tree_flatten
        tp = self.trainable_parameters()
        n_lora = sum(v.size for _, v in tree_flatten(tp.get("lora", {})))
        n_bridge = sum(v.size for _, v in tree_flatten(tp.get("bridge", {})))
        n_probe = sum(v.size for _, v in tree_flatten(tp.get("probe", {})))
        return {
            "lora": int(n_lora),
            "bridge": int(n_bridge),
            "probe_train_only": int(n_probe),
            "inference_trainable": int(n_lora + n_bridge),
        }

    def save_adapter(self, path: str | Path, meta: dict | None = None) -> None:
        from mlx.utils import tree_flatten
        import json

        path = Path(path)
        flat = dict(tree_flatten(self.trainable_parameters()))
        mx.save_safetensors(str(path), flat)
        if meta is not None:
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    def load_adapter(self, path: str | Path) -> dict:
        from mlx.utils import tree_unflatten
        import json

        path = Path(path)
        weights = mx.load(str(path))
        self.update(tree_unflatten(list(weights.items())))
        mx.eval(self.parameters())
        meta_p = path.with_suffix(".json")
        return json.loads(meta_p.read_text()) if meta_p.exists() else {}


def set_loop_passes_mlx(model, L: int) -> None:
    model.model.language_model.args.loop_config["num_passes"] = int(L)
    model.args.text.loop_config["num_passes"] = int(L)


def forward_neuralese_loss_single(
    wrapper: NeuraleseWrapper,
    prompt_ids: mx.array,       # (1, Tp)
    suffix_ids: mx.array,       # (1, Ts)
    answer_ids: mx.array,       # (1, Ta)
    K: int,
    aux_pairs: list[tuple[int, int]] | None = None,
    aux_weight: float = 0.25,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute exact BPTT loss for 1 unpadded problem (zero padding artifacts on sconv!)."""
    lm = wrapper.lm
    cache = wrapper.base_model.make_cache()

    # 1. Prefill prompt + <|content_thinking|>
    emb_p = lm.embed(prompt_ids)
    h_p = lm(None, cache=cache, input_embeddings=emb_p)
    h_cur = h_p[:, -1:, :]

    # 2. K continuous Neuralese latent steps (NO lm_head, NO discretization!)
    latent_states: list[mx.array] = []
    if K > 0:
        for k in range(K):
            z_in = wrapper.bridge(h_cur, step_idx=k)
            h_cur = lm(None, cache=cache, input_embeddings=z_in)
            latent_states.append(h_cur)

    # 3. Feed suffix + answer tokens (shifted CE on answer_ids)
    tail_ids = mx.concatenate([suffix_ids, answer_ids], axis=1)
    emb_tail = lm.embed(tail_ids)
    h_tail = lm(None, cache=cache, input_embeddings=emb_tail)
    Ts = suffix_ids.shape[1]
    Ta = answer_ids.shape[1]
    h_pred = h_tail[:, Ts - 1 : Ts - 1 + Ta, :]
    logits = wrapper.logits_from_hidden(h_pred)
    loss_ans = mx.mean(nn.losses.cross_entropy(logits[0], answer_ids[0]))

    # 4. Auxiliary intermediate-state supervision (training-only)
    loss_aux = mx.array(0.0, dtype=mx.float32)
    if K > 0 and wrapper.probe is not None and aux_pairs and aux_weight > 0.0:
        valid = [(sk, tid) for sk, tid in aux_pairs if 0 <= sk < K and tid >= 0]
        if valid:
            h_aux = mx.concatenate([latent_states[sk][0] for sk, _ in valid], axis=0)  # (N_aux, H)
            y_aux = mx.array([tid for _, tid in valid], dtype=mx.int32)
            logits_aux = wrapper.logits_from_hidden(wrapper.probe(h_aux))
            loss_aux = mx.mean(nn.losses.cross_entropy(logits_aux, y_aux))

    total = loss_ans + (aux_weight * loss_aux if (K > 0 and aux_weight > 0.0) else 0.0)
    return total, loss_ans, loss_aux


def generate_neuralese_mlx(
    wrapper: NeuraleseWrapper,
    tokenizer,
    prompt_ids: list[int],
    suffix_ids: list[int],
    K: int = 8,
    max_new_tokens: int = 12,
) -> tuple[str, int, float, float]:
    """Run exact inference: prefill -> K Neuralese steps (NO lm_head!) -> concise answer decode."""
    lm = wrapper.lm
    eos_id = int(getattr(wrapper.base_model.args, "eos_token_id", 200006))

    t0 = time.perf_counter()
    cache = wrapper.base_model.make_cache()
    p_arr = mx.array([prompt_ids], dtype=mx.int32)
    h_p = lm(None, cache=cache, input_embeddings=lm.embed(p_arr))
    h_cur = h_p[:, -1:, :]
    mx.eval(h_cur)

    t_n0 = time.perf_counter()
    if K > 0:
        for k in range(K):
            z_in = wrapper.bridge(h_cur, step_idx=k)
            h_cur = lm(None, cache=cache, input_embeddings=z_in)
        mx.eval(h_cur)
    neuralese_sec = time.perf_counter() - t_n0

    s_arr = mx.array([suffix_ids], dtype=mx.int32)
    h_s = lm(None, cache=cache, input_embeddings=lm.embed(s_arr))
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
            t = int(tok.item())
            gen.append(t)
            if t == eos_id:
                break

    total_sec = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    return tokenizer.decode(gen, skip_special_tokens=False), len(gen), total_sec, neuralese_sec
