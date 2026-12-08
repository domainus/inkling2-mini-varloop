"""
Zero-degradation Variable-Depth Loop Extrapolation utilities for Inkling-2-Mini.

Design principles:
1. 100% stock `transformers` checkpoint compatibility: every modified weight
   merges back into standard BF16/F32 tensors with identical keys/shapes.
2. Surgical trainability (~0.135% of 26B params):
   - Frozen: all 128 MoE experts, routers, embeddings, lm_head, pre-loop layers 0..5,
     vision tower, and DSpark MTP head.
   - Trainable:
     a) Recurrent loop controllers (layers 6..17 {q,k,v,mlp}_message_gate) &
        cross-pass message query (message_input.query): 28.42M params
     b) Loop & post-loop AttnRes queries (layers 6..23 attention_input/mlp_input
        + final_input): 0.10M params
     c) Zero-initialized LoRA (r=16) on layers 6..23 attention linear projections
        (q_proj.linear, k_proj.linear, v_proj.linear, o_proj.gate_proj, o_proj.linear): 6.56M params
3. Shared-loop multi-depth forward pass: computes all passes 1..max_L in ONE loop
   traversal, then branches post-loop layers 18..23 for each requested depth L.
   Mathematically identical to calling `model(loop_num_passes=L)` separately.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.inkling2.modeling_inkling2 import get_relative_distance


LORA_TARGET_PATHS = (
    "self_attn.q_proj.linear",
    "self_attn.k_proj.linear",
    "self_attn.v_proj.linear",
    "self_attn.o_proj.gate_proj",
    "self_attn.o_proj.linear",
)


class LoRALinear(nn.Module):
    """Drop-in zero-initialized LoRA wrapper around an existing frozen nn.Linear."""

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        device = base_linear.weight.device

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # Keep LoRA weights in FP32 for clean, drift-free AdamW updates on MPS
        self.lora_A = nn.Parameter(torch.empty((r, in_features), dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Cast input to FP32 for LoRA delta, then back to base output dtype
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        new_w = (self.base.weight.float() + delta_w).to(self.base.weight.dtype)
        self.base.weight.copy_(new_w)
        return self.base


def _get_parent_and_attr(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject_varloop_lora(
    model: nn.Module,
    layer_start: int = 6,
    layer_end: int = 24,
    r: int = 16,
    alpha: float = 16.0,
) -> list[str]:
    """Wrap attention projections in layers[layer_start:layer_end] with LoRALinear."""
    injected = []
    for layer_idx in range(layer_start, layer_end):
        layer = model.model.layers[layer_idx]
        for rel_path in LORA_TARGET_PATHS:
            parent, attr = _get_parent_and_attr(layer, rel_path)
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                continue
            assert isinstance(mod, nn.Linear), f"Expected nn.Linear at layer {layer_idx}.{rel_path}, got {type(mod)}"
            setattr(parent, attr, LoRALinear(mod, r=r, alpha=alpha))
            injected.append(f"model.layers.{layer_idx}.{rel_path}")
    return injected


def merge_varloop_lora(model: nn.Module, layer_start: int = 6, layer_end: int = 24) -> int:
    """Fold all LoRALinear deltas back into standard nn.Linear modules in-place."""
    merged = 0
    for layer_idx in range(layer_start, layer_end):
        layer = model.model.layers[layer_idx]
        for rel_path in LORA_TARGET_PATHS:
            parent, attr = _get_parent_and_attr(layer, rel_path)
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merged_linear())
                merged += 1
    return merged


class FP32MasterLinear(nn.Module):
    """Stores an FP32 master weight for precision AdamW updates while executing BF16 forward identically to stock."""

    def __init__(self, base_linear: nn.Linear):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.weight = nn.Parameter(base_linear.weight.detach().float().clone())
        self.bias = (
            nn.Parameter(base_linear.bias.detach().float().clone())
            if base_linear.bias is not None
            else None
        )
        self.forward_dtype = base_linear.weight.dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(self.forward_dtype)
        b = self.bias.to(self.forward_dtype) if self.bias is not None else None
        return F.linear(x.to(self.forward_dtype), w, b)

    @torch.no_grad()
    def to_plain_linear(self) -> nn.Linear:
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.forward_dtype,
        )
        lin.weight.copy_(self.weight.to(self.forward_dtype))
        if self.bias is not None:
            lin.bias.copy_(self.bias.to(self.forward_dtype))
        return lin


def configure_varloop_training(
    model: nn.Module,
    lora_rank: int = 16,
    lora_alpha: float = 16.0,
    lr_ctrl: float = 1.5e-4,
    lr_attn_res: float = 3.0e-4,
    lr_lora: float = 1.5e-4,
) -> tuple[list[dict], dict[str, torch.Tensor], dict[str, int]]:
    """
    Freeze backbone/experts, inject zero-init LoRA on layers 6..23 attention,
    wrap BF16 message_gate.down_proj with FP32MasterLinear for exact BF16 forward + FP32 updates,
    unfreeze loop controllers + AttnRes queries, and return:
      - optimizer param groups
      - snapshot of initial controller/AttnRes weights for soft L2 anchoring
      - summary param counts
    """
    for p in model.parameters():
        p.requires_grad_(False)

    inject_varloop_lora(model, layer_start=6, layer_end=24, r=lora_rank, alpha=lora_alpha)

    # Wrap BF16 message_gate.down_proj with FP32MasterLinear (exact BF16 forward, FP32 AdamW)
    for layer_idx in range(6, 18):
        layer = model.model.layers[layer_idx]
        for gate_name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            gate = getattr(layer, gate_name)
            if not isinstance(gate.down_proj, FP32MasterLinear):
                gate.down_proj = FP32MasterLinear(gate.down_proj)

    ctrl_params: list[torch.nn.Parameter] = []
    attn_res_params: list[torch.nn.Parameter] = []
    lora_params: list[torch.nn.Parameter] = []
    anchor_init: dict[str, torch.Tensor] = {}

    for name, p in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            p.requires_grad_(True)
            lora_params.append(p)
        elif "message_gate" in name or "message_input" in name:
            p.requires_grad_(True)
            ctrl_params.append(p)
            anchor_init[name] = p.detach().float().clone()
        elif any(k in name for k in ("attention_input.query", "mlp_input.query", "final_input.query")):
            if "final_input" in name or any(f"layers.{i}." in name for i in range(6, 24)):
                p.requires_grad_(True)
                attn_res_params.append(p)
                anchor_init[name] = p.detach().float().clone()

    param_groups = [
        {"params": ctrl_params, "lr": lr_ctrl, "weight_decay": 0.0, "name": "controllers"},
        {"params": attn_res_params, "lr": lr_attn_res, "weight_decay": 0.0, "name": "attn_res"},
        {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01, "name": "attn_lora"},
    ]
    counts = {
        "controllers": sum(p.numel() for p in ctrl_params),
        "attn_res": sum(p.numel() for p in attn_res_params),
        "attn_lora": sum(p.numel() for p in lora_params),
        "total_trainable": sum(p.numel() for p in ctrl_params + attn_res_params + lora_params),
    }
    return param_groups, anchor_init, counts


def restore_controller_dtypes_for_export(model: nn.Module) -> None:
    """Convert FP32MasterLinear wrappers back to standard BF16 nn.Linear before saving."""
    for layer_idx in range(6, 18):
        layer = model.model.layers[layer_idx]
        for gate_name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            gate = getattr(layer, gate_name)
            if isinstance(gate.down_proj, FP32MasterLinear):
                gate.down_proj = gate.down_proj.to_plain_linear()


def compute_anchor_loss(model: nn.Module, anchor_init: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean squared deviation of controller & AttnRes params from their untouched stock values."""
    total = None
    count = 0
    for name, p in model.named_parameters():
        if name in anchor_init:
            diff = p.float() - anchor_init[name]
            term = (diff * diff).sum()
            total = term if total is None else (total + term)
            count += p.numel()
    return total / max(count, 1)


def _run_layer_ckpt(layer, *args, use_ckpt: bool, **kwargs):
    if use_ckpt:
        def fn(h, b, m):
            if m is None:
                return layer(h, b, **kwargs)
            return layer(h, b, m, **kwargs)
        return checkpoint(fn, *args, use_reentrant=False)
    h, b, m = args
    if m is None:
        return layer(h, b, **kwargs)
    return layer(h, b, m, **kwargs)


def forward_multi_depth(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    depths: Iterable[int] = (1, 2, 3, 4, 5, 6),
    use_checkpointing: bool = True,
    freeze_pre_loop: bool = True,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """
    Shared-loop exact multi-depth forward pass.
    Runs pre-loop layers 0..5 once, then runs passes 1..max(depths) through layers 6..17,
    and branches post-loop layers 18..23 + lm_head for every depth L in `depths`.

    Returns:
        dict[L] -> (logits_L [B, T, V_unpadded], final_hidden_L [B, T, H])
    """
    depths = tuple(sorted(set(depths)))
    max_L = max(depths)
    text_model = model.model
    config = text_model.config
    loop_start = config.loop_layer_index_start
    loop_end = config.loop_layer_index_end

    # Build masks & position_ids identically to Inkling2LoopTextModel.forward
    ctx_pre = torch.no_grad() if freeze_pre_loop else torch.enable_grad()
    with ctx_pre:
        inputs_embeds = text_model.embed_tokens(input_ids)
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        mask_kwargs = {
            "config": config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
        }

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        for decoder_layer in text_model.layers[:loop_start]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=None,
                position_ids=position_ids,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

    if freeze_pre_loop:
        pre_loop_hidden = hidden_states.detach()
        pre_loop_block = block_states.detach()
    else:
        pre_loop_hidden = hidden_states
        pre_loop_block = block_states

    num_pre_loop_blocks = pre_loop_block.shape[-2]
    states_by_depth: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    # Pass 1 (loop_idx = 0, no messages)
    hidden_states = pre_loop_hidden
    block_states = pre_loop_block
    for decoder_layer in text_model.layers[loop_start:loop_end]:
        new_hidden_states = _run_layer_ckpt(
            decoder_layer,
            hidden_states,
            block_states,
            None,
            use_ckpt=use_checkpointing,
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=None,
            position_ids=position_ids,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_hidden_states

    if 1 in depths:
        states_by_depth[1] = (hidden_states, block_states)

    # Passes 2..max_L (loop_idx = 1..max_L-1)
    for loop_idx in range(1, max_L):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states = pre_loop_hidden
        block_states = pre_loop_block

        for loop_layer_idx, decoder_layer in enumerate(text_model.layers[loop_start:loop_end]):
            messages = text_model.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            new_hidden_states = _run_layer_ckpt(
                decoder_layer,
                hidden_states,
                block_states,
                messages,
                use_ckpt=use_checkpointing,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=None,
                position_ids=position_ids,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        pass_num = loop_idx + 1
        if pass_num in depths:
            states_by_depth[pass_num] = (hidden_states, block_states)

    # Post-loop layers 18..23 + final_input + norm + lm_head per requested depth
    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for L in depths:
        h, b = states_by_depth[L]
        for decoder_layer in text_model.layers[loop_end:]:
            new_h = _run_layer_ckpt(
                decoder_layer,
                h,
                b,
                None,
                use_ckpt=use_checkpointing,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=None,
                position_ids=position_ids,
            )
            if decoder_layer.is_block_boundary:
                b = torch.cat([b, h.unsqueeze(-2)], dim=-2)
            h = new_h

        h_final = text_model.final_input(b, h)[0]
        h_final = text_model.norm(h_final).to(inputs_embeds.dtype)
        logits = model.logit_softcap(model.lm_head(h_final).float())
        outputs[L] = (logits, h_final)

    return outputs
