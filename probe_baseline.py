import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import math
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Inkling2LoopForCausalLM

MODEL_PATH = "/Users/ryan/Models/Inkling-2-Mini-Heretic-BF16"

t0 = time.time()
print("Loading tokenizer...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading Inkling2LoopForCausalLM onto MPS...", flush=True)
model = Inkling2LoopForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.bfloat16,
    device_map={"": "mps"},
    low_cpu_mem_usage=True,
)
model.eval()
print(f"Loaded in {time.time() - t0:.1f}s | MPS allocated: {torch.mps.current_allocated_memory() / 1e9:.2f} GB", flush=True)

# Print exact trainable-candidate parameter names & counts
loop_params = []
for n, p in model.named_parameters():
    if any(k in n for k in ["message_gate", "message_input", "attention_input", "mlp_input", "final_input"]):
        loop_params.append((n, p.numel(), str(p.dtype), tuple(p.shape)))
print(f"\nLoop / AttnRes controller params: {len(loop_params)} tensors, {sum(x[1] for x in loop_params)/1e6:.2f}M params")
for n, cnt, dt, sh in loop_params[:15]:
    print(f"  {n:65s} {dt:14s} {sh}")
if len(loop_params) > 15:
    print(f"  ... ({len(loop_params)-15} more)")

# Diagnostic prompts
eval_texts = [
    "The derivative of f(x) = x^3 * sin(x) with respect to x is f'(x) = 3x^2 * sin(x) + x^3 * cos(x). Let's verify this using the product rule step by step.",
    "In computer architecture, a branch predictor is a digital circuit that tries to guess which way a branch will go before this is known definitively. The purpose of the branch predictor is to improve the flow in the instruction pipeline.",
    "Solve for x: 3(2x - 5) + 4 = 2(x + 7) - 1. Expanding both sides gives 6x - 15 + 4 = 2x + 14 - 1, so 6x - 11 = 2x + 13, therefore 4x = 24, and x = 6.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n",
]

# Run L=1..6 NLL + KL vs L=3
print("\n=== Sweeping loop_num_passes L = 1..6 (NLL, PPL, KL vs L=3, latency) ===", flush=True)
batch = tok(eval_texts, return_tensors="pt", padding=True).to("mps")
input_ids = batch["input_ids"]
attn_mask = batch["attention_mask"]

logits_by_L = {}
with torch.no_grad():
    for L in [3, 1, 2, 4, 5, 6]:
        model.config.loop_num_passes = L
        torch.mps.synchronize()
        ts = time.time()
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        torch.mps.synchronize()
        dt = time.time() - ts
        logits = out.logits.float()  # [B, T, V]
        logits_by_L[L] = logits.cpu()

        # Shift for next-token CE
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:].clone()
        shift_mask = attn_mask[:, 1:].bool()
        shift_labels[~shift_mask] = -100
        nll = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1)).item()
        ppl = math.exp(min(nll, 20.0))

        # KL(P_3 || P_L) on valid tokens
        ref_logp = F.log_softmax(logits_by_L[3][:, :-1, :], dim=-1)
        cur_logp = F.log_softmax(logits_by_L[L][:, :-1, :], dim=-1)
        kl = (ref_logp.exp() * (ref_logp - cur_logp)).sum(dim=-1)[shift_mask.cpu()].mean().item()
        top1_agree = (logits_by_L[3][:, :-1, :].argmax(-1) == logits_by_L[L][:, :-1, :].argmax(-1))[shift_mask.cpu()].float().mean().item()

        print(f"  L={L}: NLL={nll:.4f} | PPL={ppl:7.2f} | KL(P3||PL)={kl:.4f} | Top1Agree={top1_agree*100:5.1f}% | fwd={dt:.2f}s", flush=True)

# Quick greedy generation test at L=1,2,3,4,5,6
print("\n=== Greedy Generation Check (L=1..6) ===", flush=True)
messages = [{"role": "user", "content": "What is 17 * 23? Answer briefly with the final number."}]
prompt_inputs = tok.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to("mps")
plen = prompt_inputs["input_ids"].shape[-1]

for L in [1, 2, 3, 4, 5, 6]:
    model.config.loop_num_passes = L
    with torch.no_grad():
        gen = model.generate(**prompt_inputs, max_new_tokens=96, do_sample=False)
    ans = tok.decode(gen[0][plen:], skip_special_tokens=False).replace("\n", "\\n")
    print(f"  L={L}: {ans[:220]}", flush=True)

# Quick backward-pass memory & speed benchmark (only message gates + message_input trainable)
print("\n=== Backward Pass Benchmark (L=6, seq_len=256, gradient checkpointing) ===", flush=True)
for p in model.parameters():
    p.requires_grad_(False)
trainable_cnt = 0
for n, p in model.named_parameters():
    if any(k in n for k in ["message_gate", "message_input"]):
        p.requires_grad_(True)
        trainable_cnt += p.numel()
print(f"Trainable params for benchmark: {trainable_cnt/1e6:.2f}M", flush=True)

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
model.config.loop_num_passes = 6
dummy = torch.randint(10, 5000, (1, 256), device="mps")
torch.mps.synchronize()
ts = time.time()
out = model(input_ids=dummy, labels=dummy, use_cache=False)
loss = out.loss
loss.backward()
torch.mps.synchronize()
print(f"L=6 seq=256 fwd+bwd: {time.time()-ts:.2f}s | loss={loss.item():.4f} | MPS alloc={torch.mps.current_allocated_memory()/1e9:.2f} GB", flush=True)
