"""Neuralese (Continuous Latent Thought) wrapper for Inkling-2-Mini-Heretic-VarLoop.

Replaces explicit text chain-of-thought tokens inside <|content_thinking|>...<|end_message|>
with K continuous latent thought vectors fed back directly into inputs_embeds (bypassing
lm_head + argmax + tokenizer discretization during thinking), with full BPTT through KV cache.

Includes:
  - Rank-16 attention LoRA on layers[6:24] (all 128 MoE experts, routers, embeddings, lm_head frozen)
  - NeuraleseBridge: learned start_thought + per-step step_emb[0..max_k-1] + RMS-scale-matched
    residual SiLU ThoughtFeedbackAdapter (FP32 master weights, BF16 compute)
  - Training-only LatentValueProbe for auxiliary intermediate-state supervision (discarded at inference)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen BF16 linear layer (FP32 master A/B)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale


class NeuraleseBridge(nn.Module):
    """Maps final hidden state h_t -> next continuous input embedding z_{t+1} on the embed manifold."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck: int = 1024,
        max_k: int = 16,
        target_embed_rms: float = 1.0,
        device: str | torch.device = "mps",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_k = max_k
        self.register_buffer("target_embed_rms", torch.tensor(float(target_embed_rms), device=device, dtype=torch.float32))

        self.in_norm = nn.RMSNorm(hidden_size, eps=1e-6).to(device=device, dtype=torch.float32)
        self.w_down = nn.Linear(hidden_size, bottleneck, bias=False).to(device=device, dtype=torch.float32)
        self.w_up = nn.Linear(bottleneck, hidden_size, bias=False).to(device=device, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.w_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_up.weight)

        self.res_scale = nn.Parameter(torch.tensor(1.0, device=device, dtype=torch.float32))
        self.out_scale = nn.Parameter(torch.tensor(float(target_embed_rms), device=device, dtype=torch.float32))

        # Learned step embeddings (small zero-mean init)
        self.step_emb = nn.Parameter(torch.randn(max_k, hidden_size, device=device, dtype=torch.float32) * (0.02 * target_embed_rms))
        self.start_emb = nn.Parameter(torch.randn(1, 1, hidden_size, device=device, dtype=torch.float32) * (0.02 * target_embed_rms))

    def forward(self, h_prev: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Transform previous step's final hidden state [B, 1, H] into next continuous inputs_embeds [B, 1, H]."""
        dtype = h_prev.dtype
        x = h_prev.float()
        normed = self.in_norm(x)
        delta = self.w_up(F.silu(self.w_down(normed)))
        k = min(step_idx, self.max_k - 1)
        raw = self.res_scale * normed + delta + self.step_emb[k].view(1, 1, -1)
        if step_idx == 0:
            raw = raw + self.start_emb
        # RMS-normalize onto the exact embedding manifold scale so inputs_embeds stays well-conditioned
        rms = raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        out = (raw / rms) * self.out_scale.abs().clamp(min=0.05, max=20.0)
        return out.to(dtype)


class LatentValueProbe(nn.Module):
    """Training-only linear-residual probe mapping latent thought h_k into lm_head space for intermediate-value supervision."""

    def __init__(self, hidden_size: int, device: str | torch.device = "mps"):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6).to(device=device, dtype=torch.float32)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False).to(device=device, dtype=torch.float32)
        nn.init.eye_(self.proj.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(h.float())).to(h.dtype)


def measure_embed_rms(model) -> float:
    """Measure empirical RMS norm of real token embeddings on Inkling-2."""
    with torch.no_grad():
        sample_ids = torch.arange(100, 1100, device=next(model.parameters()).device).unsqueeze(0)
        emb = model.model.embed_tokens(sample_ids).float()
        rms = float(emb.pow(2).mean(dim=-1).sqrt().mean().item())
    return rms


def attach_neuralese_adapters(
    model,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    layer_start: int = 6,
    layer_end: int = 24,
    with_bridge: bool = True,
    max_k: int = 16,
    bottleneck: int = 1024,
) -> dict[str, Any]:
    """Freeze base model and attach attention LoRA (+ optional NeuraleseBridge & LatentValueProbe)."""
    for p in model.parameters():
        p.requires_grad_(False)

    device = next(model.parameters()).device
    H = model.config.hidden_size
    embed_rms = measure_embed_rms(model)

    lora_modules = {}
    for idx in range(layer_start, min(layer_end, len(model.model.layers))):
        attn = model.model.layers[idx].self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "wq_du", "wk_dv", "wv_dv", "wo"):
            sub = getattr(attn, name, None)
            if isinstance(sub, nn.Linear):
                wrapped = LoRALinear(sub, rank=lora_rank, alpha=lora_alpha)
                setattr(attn, name, wrapped)
                lora_modules[f"layers.{idx}.self_attn.{name}"] = wrapped

    bridge = NeuraleseBridge(H, bottleneck=bottleneck, max_k=max_k, target_embed_rms=embed_rms, device=device) if with_bridge else None
    probe = LatentValueProbe(H, device=device) if with_bridge else None

    trainable_params = []
    for m in lora_modules.values():
        trainable_params.extend([m.lora_A, m.lora_B])
    if bridge is not None:
        trainable_params.extend(list(bridge.parameters()))
    if probe is not None:
        trainable_params.extend(list(probe.parameters()))

    n_lora = sum(p.numel() for m in lora_modules.values() for p in (m.lora_A, m.lora_B))
    n_bridge = sum(p.numel() for p in bridge.parameters()) if bridge is not None else 0
    n_probe = sum(p.numel() for p in probe.parameters()) if probe is not None else 0

    return {
        "lora_modules": lora_modules,
        "bridge": bridge,
        "probe": probe,
        "trainable_params": trainable_params,
        "embed_rms": embed_rms,
        "param_counts": {
            "lora": n_lora,
            "bridge": n_bridge,
            "probe_train_only": n_probe,
            "inference_trainable": n_lora + n_bridge,
        },
    }


def save_neuralese_checkpoint(adapters: dict[str, Any], path: str, meta: dict | None = None) -> None:
    state = {
        "lora": {
            k: {"lora_A": m.lora_A.detach().cpu(), "lora_B": m.lora_B.detach().cpu(), "rank": m.rank, "scale": m.scale}
            for k, m in adapters["lora_modules"].items()
        },
        "bridge": adapters["bridge"].state_dict() if adapters["bridge"] is not None else None,
        "probe": adapters["probe"].state_dict() if adapters["probe"] is not None else None,
        "embed_rms": adapters["embed_rms"],
        "meta": meta or {},
    }
    if state["bridge"] is not None:
        state["bridge"] = {k: v.detach().cpu() for k, v in state["bridge"].items()}
    if state["probe"] is not None:
        state["probe"] = {k: v.detach().cpu() for k, v in state["probe"].items()}
    torch.save(state, path)


def load_neuralese_checkpoint(adapters: dict[str, Any], path: str) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for k, m in adapters["lora_modules"].items():
        if k in ckpt["lora"]:
            m.lora_A.data.copy_(ckpt["lora"][k]["lora_A"].to(m.lora_A.device))
            m.lora_B.data.copy_(ckpt["lora"][k]["lora_B"].to(m.lora_B.device))
    if adapters["bridge"] is not None and ckpt.get("bridge") is not None:
        adapters["bridge"].load_state_dict(ckpt["bridge"])
    if adapters["probe"] is not None and ckpt.get("probe") is not None:
        adapters["probe"].load_state_dict(ckpt["probe"])
    return ckpt.get("meta", {})


def forward_neuralese_step_batch(
    model,
    bridge: NeuraleseBridge | None,
    probe: LatentValueProbe | None,
    prompt_ids: torch.Tensor,          # [B, Tp] left-padded or unpadded B=1..N
    prompt_mask: torch.Tensor,         # [B, Tp] 1=valid, 0=pad
    suffix_ids: torch.Tensor,          # [B, Ts] e.g. "<|end_message|><|message_model|><|content_text|>#### "
    answer_ids: torch.Tensor,          # [B, Ta] "<gold><eos>" padded with -100
    K: int,
    aux_targets: list[list[tuple[int, int]]] | None = None,  # per batch item: list of (step_k, target_token_id)
    aux_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run prompt prefill -> K continuous Neuralese latent steps (BPTT) -> suffix + answer CE loss."""
    B = prompt_ids.shape[0]
    device = prompt_ids.device

    # 1. Prefill prompt + <|content_thinking|> with KV cache
    out_p = model.model(input_ids=prompt_ids, attention_mask=prompt_mask, use_cache=True)
    cache = out_p.past_key_values
    h_cur = out_p.last_hidden_state[:, -1:, :]  # [B, 1, H]
    cur_mask = prompt_mask

    # 2. Run K continuous Neuralese thought steps in hidden space (NO lm_head, NO discretization!)
    latent_states: list[torch.Tensor] = []
    if K > 0:
        assert bridge is not None
        ones = torch.ones((B, 1), device=device, dtype=prompt_mask.dtype)
        for k in range(K):
            z_in = bridge(h_cur, step_idx=k)  # [B, 1, H]
            cur_mask = torch.cat([cur_mask, ones], dim=1)
            out_k = model.model(inputs_embeds=z_in, attention_mask=cur_mask, cache=cache, use_cache=True)
            cache = out_k.past_key_values
            h_cur = out_k.last_hidden_state  # [B, 1, H]
            latent_states.append(h_cur)

    # 3. Feed suffix + answer tokens (shifted CE only on answer tokens!)
    ans_in = answer_ids.clamp(min=0)
    tail_ids = torch.cat([suffix_ids, ans_in], dim=1)  # [B, Ts + Ta]
    tail_mask = torch.cat([cur_mask, torch.ones_like(tail_ids)], dim=1)
    out_tail = model.model(input_ids=tail_ids, attention_mask=tail_mask, cache=cache, use_cache=False)

    # Predict answer_ids[t] from position (Ts - 1 + t) in out_tail.last_hidden_state
    Ts = suffix_ids.shape[1]
    Ta = answer_ids.shape[1]
    h_pred = out_tail.last_hidden_state[:, Ts - 1 : Ts - 1 + Ta, :]  # [B, Ta, H]
    logits = model.logit_softcap(model.lm_head(h_pred).float())
    loss_ans = F.cross_entropy(logits.reshape(-1, logits.size(-1)), answer_ids.reshape(-1), ignore_index=-100)

    # 4. Optional training-only auxiliary intermediate-state supervision on latent_states
    loss_aux = torch.tensor(0.0, device=device, dtype=torch.float32)
    n_aux = 0
    if K > 0 and probe is not None and aux_targets and aux_weight > 0.0:
        aux_h_list = []
        aux_y_list = []
        for b_idx, pairs in enumerate(aux_targets):
            for step_k, tok_id in pairs:
                if 0 <= step_k < K and tok_id >= 0:
                    aux_h_list.append(latent_states[step_k][b_idx : b_idx + 1, 0, :])
                    aux_y_list.append(tok_id)
        if aux_h_list:
            h_aux = torch.cat(aux_h_list, dim=0)  # [N_aux, H]
            y_aux = torch.tensor(aux_y_list, device=device, dtype=torch.long)
            logits_aux = model.logit_softcap(model.lm_head(probe(h_aux)).float())
            loss_aux = F.cross_entropy(logits_aux, y_aux)
            n_aux = len(aux_y_list)

    total_loss = loss_ans + (aux_weight * loss_aux if n_aux > 0 else 0.0)
    return total_loss, {
        "loss_total": float(total_loss.detach().item()),
        "loss_ans": float(loss_ans.detach().item()),
        "loss_aux": float(loss_aux.detach().item()) if n_aux > 0 else 0.0,
    }


@torch.no_grad()
def generate_neuralese(
    model,
    bridge: NeuraleseBridge | None,
    tokenizer,
    prompt_ids: list[int],
    suffix_ids: list[int],
    K: int = 8,
    max_new_tokens: int = 16,
) -> tuple[str, int, float, float]:
    """Run exact inference: prefill -> K continuous Neuralese steps (NO lm_head!) -> decode concise answer.

    Returns: (decoded_answer_text, n_generated_tokens, total_sec, neuralese_sec)
    """
    import time

    device = next(model.parameters()).device
    eos_id = int(getattr(model.config, "eos_token_id", 200006))
    t0 = time.perf_counter()

    p_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    out_p = model.model(input_ids=p_t, use_cache=True)
    cache = out_p.past_key_values
    h_cur = out_p.last_hidden_state[:, -1:, :]

    t_n0 = time.perf_counter()
    if K > 0:
        assert bridge is not None
        for k in range(K):
            z_in = bridge(h_cur, step_idx=k)
            out_k = model.model(inputs_embeds=z_in, cache=cache, use_cache=True)
            cache = out_k.past_key_values
            h_cur = out_k.last_hidden_state
    torch.mps.synchronize()
    neuralese_sec = time.perf_counter() - t_n0

    # Feed transition suffix ("<|end_message|><|message_model|><|content_text|>#### ")
    s_t = torch.tensor([suffix_ids], device=device, dtype=torch.long)
    out_s = model.model(input_ids=s_t, cache=cache, use_cache=True)
    cache = out_s.past_key_values
    logits = model.logit_softcap(model.lm_head(out_s.last_hidden_state[:, -1:, :]).float())
    tok = logits.argmax(dim=-1)  # [1, 1]
    gen = [int(tok.item())]

    if gen[-1] != eos_id:
        for _ in range(max_new_tokens - 1):
            out_d = model.model(input_ids=tok, cache=cache, use_cache=True)
            cache = out_d.past_key_values
            logits = model.logit_softcap(model.lm_head(out_d.last_hidden_state[:, -1:, :]).float())
            tok = logits.argmax(dim=-1)
            t = int(tok.item())
            gen.append(t)
            if t == eos_id:
                break

    torch.mps.synchronize()
    total_sec = time.perf_counter() - t0
    return tokenizer.decode(gen, skip_special_tokens=False), len(gen), total_sec, neuralese_sec
