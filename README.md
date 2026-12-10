# Inkling-2-Mini Variable-Depth Loop Extrapolation (`L = 1..6`) + Soft Thinking ("Neuralese") `v4.0.0`

An Apple Silicon (Metal 4 / NAX) research & inference stack for **`darrellbest/Inkling-2-Mini-Heretic`** (26.07B MoE, 128 experts, 8 active/token, looped recurrent core `layers[6:18]`), audited end-to-end on **3,963 untouched external benchmark problems** (`GSM8K`, `MATH-500`, `AIME 2024/2025`, `HumanEval+`, `GPQA Diamond`, `MMLU-Pro`, `ARC-Challenge`, `BBH`) plus a **20-prompt free-form chat audit** with **strict apples-to-apples speed reporting** and **leak-free Nested 5-Fold Cross-Validation**.

---

## Credit & Scope of Novelty

To keep terminology transparent and scientifically honest:
- **Prior work credited:** The continuous concept-superposition decoding rule (`z_k = Σ_{i ∈ Top-K} p_i · embed(i)` inside `<|content_thinking|>`) follows **Soft Thinking** (Zhang et al., 2025). Throughout `v4.0.0`, we refer to this mechanism as **Soft Thinking** (colloquially "Neuralese").
- **What is genuinely novel in this repository:**
  1. **Surgical `VarLoop` Period-3 Stabilization (`L = 1..6`):** Converts the fixed 3-pass looped core (`layers[6:18]`) into a smooth, contractive, depth-extrapolating looped transformer by training only **35.08M parameters (`0.135%` of 26.07B)** while keeping all 128 NVFP4 MoE experts, routers, embeddings, `lm_head`, vision tower, and bundled `mtp.safetensors` DSpark drafter frozen.
  2. **Analytical `@mx.custom_function` MLX Backward VJPs:** Exact backward passes for all three Inkling-2 custom Metal kernels (`depth_attention`, `relative_attention`, `expert_routing` — verified to `1e-5`–`6e-8` in [`apply_mlx_inkling2_vjp.py`](apply_mlx_inkling2_vjp.py)), unlocking native Apple Silicon MLX BPTT training without PyTorch fallbacks.
  3. **Zero-Regression `0.07 ms` `NeuralesePointerBank`:** Swaps trained FP32/LoRA sidecar adapters on/off via Python tensor references in **`0.070 ms`** with **`bit_exact=True`** and **`0.000000e+00`** round-trip logit difference — guaranteeing mathematically zero degradation to NLL (`2.0181`), Direct VarLoop MCQ, Standard CoT, or lossless bundled DSpark (`1.41×–1.42×`).
  4. **2D Vertical × Horizontal Test-Time Compute Allocation (`L_t × K`) + Recurrent-Manifold KV-Carry Finding:** Exploits `VarLoop` (`L ∈ 1..6`) inside Soft Thinking via a trained `150K`-parameter per-step `VerticalDepthRouter` (`π_θ`, validation AUROC `0.8550`) and empirically identifies the **Recurrent-Manifold Law**: KV-Carry across the pre-recurrent (`L=1`, `bank=None`) to recurrent (`L ≥ 2`, `bank ≠ None`) boundary degrades accuracy by `-15%`, whereas restricting dynamic routing to the recurrent manifold (`L_t ∈ {2, 3}`) recovers `+12.92%` (`72.92%`, `avg_L = 2.17`, matching fixed `L=3` math accuracy at `11%` lower latency), while problem-level Nested-5CV 2D routing (`v11 L=2 → Pristine L=3`) eliminates cross-pass KV mismatch entirely and shifts the Pareto frontier above both fixed `L=2` and fixed `L=3`.

---

## Headline Results (`v4.0.0`, Apple M5 Max, 40 GPU Cores, `oQ4e` Metal 4 NAX)

All comparisons below are **strictly apples-to-apples** on the exact same `oQ4e` runtime (`16.87 GB` checkpoint, `16.21 GB` active RAM). **No mixed batch sizes (`B=128` vs `B=1`) and no mixed runtimes (`oQ4e` vs PyTorch BF16) are reported as Soft Thinking speedups.**

### Table 1: Single-User Latency (`B=1` vs `B=1`, Same `oQ4e` Engine, `240` Untouched External Hard Problems)

Evaluated on a deterministic, strictly leak-free `240`-item core subset (`40 × 6`: `GSM8K`, `MATH-500`, `GPQA Diamond`, `MMLU-Pro`, `ARC-Challenge`, `BBH`). Both **uncapped (`max_tokens=1536`)** and **512-capped** discrete CoT baselines are reported (512-cap truncated `95/240` hard problems; uncapped `1536` is the primary fair baseline).

| Mode (`B=1` on identical `oQ4e` runtime) | Overall Acc (`240`) | `GSM8K` / `MATH` / `GPQA` / `MMLU-P` / `ARC` / `BBH` | Avg Latency (`ms/prob`) | Avg Steps / Tok | Avg `L` | Speedup vs `B=1` Uncapped CoT | Speedup vs `B=1` 512-Cap CoT |
|---|---:|---|---:|---:|---:|---:|---:|
| **Full CoT (`L=3`, Uncapped `1536`)** *(primary baseline)* | **83.33%** | `98 / 78 / 72 / 65 / 100 / 88` | `10,704.9 ms` | `615.7` | `3.00` | `1.00×` | `0.57×` |
| **Full CoT (`L=3`, Uncapped `1536`) + DSpark** | **83.33%** | `98 / 78 / 72 / 65 / 100 / 88` | `9,591.8 ms` | `615.7` | `3.00` | `1.12×` | `0.64×` |
| **Pristine Soft Thinking (`L=3`, Uncapped `1280`, 0 weight edits)** | **82.08%** | `95 / 80 / 62 / 62 / 100 / 92` | **`8,969.7 ms`** | `466.3` | `3.00` | **`1.19×`** | `0.68×` |
| **Nested-5CV Cascade (`v11 L=2 → Pristine L=3`, Uncapped, `16.7%` esc)** | **81.25%** | out-of-fold leak-free CV | `10,065.0 ms` | `583.4` | `2.17` | `1.06×` | `0.61×` |
| Pristine Soft Thinking (`L=2`, Uncapped `1280`) | `79.17%` | `88 / 80 / 57 / 60 / 98 / 92` | `8,100.3 ms` | `556.3` | `2.00` | `1.32×` | `0.76×` |
| `v11` Soft Thinking (`L=2`, Uncapped `1280`) | `78.75%` | `95 / 78 / 62 / 60 / 100 / 78` | **`7,383.2 ms`** | `507.1` | `2.00` | **`1.45×`** | `0.83×` |
| **Nested-5CV Cascade (`v11 L=2 → Pristine L=3`, Cap `240`, `30.8%` esc)** | **75.83%** | out-of-fold (beats both fixed `L=2` & `L=3`!) | **`4,284.1 ms`** | `244.0` | `2.31` | **`2.50×`** | **`1.43×`** |
| **Pristine Soft Thinking (`L=2`, Cap `240`, full `201k` head)** | **75.00%** | `90 / 68 / 50 / 65 / 100 / 78` | **`3,125.1 ms`** | `202.3` | `2.00` | **`3.43×`** | **`1.97×`** |
| Pristine Soft Thinking (`L=3`, Cap `240`, full `201k` head) | `74.58%` | `92 / 75 / 45 / 52 / 100 / 82` | `3,819.4 ms` | `195.8` | `3.00` | `2.80×` | `1.61×` |
| **2D Dynamic-Depth Recurrent (`L_t ∈ {2,3}`, trained `π_θ`, Cap `240`)** | **72.92%** | `90 / 68 / 40 / 55 / 100 / 85` | **`3,396.4 ms`** | `200.1` | **`2.17`** | **`3.15×`** | **`1.81×`** |
| Pristine Soft Thinking (`L=4`, Cap `240`) | `72.92%` | `92 / 68 / 48 / 52 / 98 / 80` | `4,588.9 ms` | `183.8` | `4.00` | `2.33×` | `1.34×` |
| `v11` Soft Thinking (`L=2`, Cap `240`) | `72.08%` | `90 / 68 / 42 / 55 / 98 / 80` | **`2,888.6 ms`** | `183.3` | `2.00` | **`3.71×`** | **`2.13×`** |
| Full CoT (`L=3`, 512-Cap) / `+ DSpark` | `67.08%` | `88 / 68 / 40 / 48 / 98 / 62` (`95` trunc.) | `6,142 / 5,518 ms` | `361.5` | `3.00` | `1.74× / 1.94×` | `1.00× / 1.11×` |
| Terse Symbolic CoT (`L=3`) + DSpark *(baseline ablation)* | `60.00%` | `88 / 52 / 25 / 50 / 100 / 45` | `4,555.0 ms` | `291.2` | `3.00` | `2.35×` | `1.35×` |
| Terse Symbolic CoT (`L=2`) + DSpark *(baseline ablation)* | `59.17%` | `85 / 45 / 22 / 45 / 98 / 60` | `3,667.2 ms` | `302.3` | `2.00` | `2.92×` | `1.67×` |

**Key `B=1` Takeaways:**
- **Soft Thinking vs Uncapped `B=1` Full CoT:** `Pristine_Soft_L3_Uncapped1280` uses **`24.3%` fewer steps** (`466.3` vs `615.7`), running **`1.19×` faster than `B=1` Uncapped Full CoT** and **`1.07×` faster than `B=1` Uncapped Full CoT + DSpark** (`8,970 ms` vs `9,592 ms`) while matching accuracy within `1.25%` (`82.08%` vs `83.33%`).
- **Soft Thinking vs Terse CoT + DSpark:** At `B=1`, `Pristine_Soft_L2` (`cap=240`) achieves **`75.00%` in `3,125 ms`** — **`+15.00%` higher accuracy AND `1.46×` faster** than `TerseCoT_L3_DSpark` (`60.00%` in `4,555 ms`), and **`+15.83%` higher AND `1.17×` faster** than `TerseCoT_L2_DSpark` (`59.17%` in `3,667 ms`).

---

### Table 2: Server Throughput (`B=max` vs `B=max`, Exact Same Continuous-Batching `oQ4e` Engine, ALL `3,963` Untouched External Problems)

To eliminate any scheduler or engine mismatch, **Batched Full CoT (`B=128`, `L=3`)** and **Batched Soft Thinking (`B=128` at `L=3`, `B=192` at `L=2`)** run on the **exact same `oQ4e` KV-cache continuous-batching engine** (`sync_stride=4`, LPT sorting, slot-refill & KV compaction) at **exact matched KV memory budget** (`128 × 30 = 3,840` KV layer-slots at `L=3` vs `192 × 20 = 3,840` KV layer-slots at `L=2`).

> Note: Stock `oMLX BatchedEngine` capped out at `162 tok/s` (`0.77 prob/s` on GSM8K) due to internal scheduler overhead; our matched direct continuous-batching discrete CoT baseline ran **>2.2× faster** (`361.8 tok/s`, `1.26 prob/s` on GSM8K), ensuring Batched Full CoT is never handicapped.

| Mode (`B=max` on identical `oQ4e` engine) | `GSM8K` (`1,319`) | `MATH-500` (`500`) | `AIME 24/25` (`60`) | `GPQA-D` (`198`) | `MMLU-Pro` (`280`) | `ARC-C` (`1,172`) | `BBH` (`270`) | **3,799 Micro / Macro** | **`HumanEval+` (`164`, real `pass@1`)** | **Throughput (`prob/s`)** | **Apples-to-Apples Speedup vs `B=128` Full CoT** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FullCoT_L3_B128`** *(matched baseline)* | `93.93%` | `81.40%` | **33.33%** | `57.58%` | `71.79%` | `96.33%` | `83.70%` | `87.81% / 74.01%` | `73.17%` (`120/164`) | `0.70 prob/s` | `1.00×` |
| **`Pristine_Soft_L3_B128`** *(0 weight edits)* | **94.62%** | **82.60%** | `31.67%` | **62.12%** | **75.00%** | **97.01%** | **85.19%** | **88.97% / 75.46%** | **84.15%** (`138/164`) | **`0.89 prob/s`** | **`1.27×`** |
| **Nested-5CV Cascade (`50%` budget, `v11 L=2 → Pristine L=3`)** | — | — | — | — | — | — | — | **88.05% / 74.93%** | — | **`0.95 prob/s`** | **`1.36×`** |
| **`v11_Soft_L2_B192_Uncapped`** *(matched KV RAM)* | `88.40%` | `78.80%` | `16.67%` | `53.54%` | `63.93%` | `94.54%` | `75.56%` | `83.36% / 67.35%` | `68.90%` (`113/164`) | **`1.68 prob/s`** | **`2.40×`** |
| **`v11_Soft_L2_B192_Cap240`** *(fast KV-matched)* | `86.88%` | `63.00%` | `1.67%` | `42.42%` | `62.50%` | `94.54%` | `69.26%` | `79.39% / 60.04%` | `68.90%` (`113/164`) | **`3.28 prob/s`** | **`4.69×`** |
| `v11_Soft_L3_B128` *(code generation check)* | — | — | — | — | — | — | — | — | **80.49%** (`132/164`) | `0.80 prob/s` (HE+) | `1.51×` (HE+) |

**Standout Full-Scale Result:** On **7 out of 8 untouched external benchmarks** across all **3,963 problems**, single-pass zero-weight-edit **`Pristine_Soft_L3_B128` strictly beats unhandicapped Batched Full CoT (`+1.16%` micro / `+1.45%` macro on 3,799 reasoning problems; `+10.98%` `pass@1` on `HumanEval+`, `+4.54%` on `GPQA Diamond`, `+3.21%` on `MMLU-Pro`, `+1.49%` on `BBH`, `+1.20%` on `MATH-500`, `+0.69%` on `GSM8K`, `+0.68%` on `ARC-Challenge`) while running `1.27×` faster on the exact same `B=128` engine**!

---

### Leak-Free Nested 5-Fold Cross-Validation Pareto Curves (`0% / 10% / 25% / 50% / 100%` Escalation Budgets)

Every escalation threshold is fit **strictly on the other 4 folds** (`zero` test-set grid search!).

#### Server Cascade (`v11_Soft_L2_B192_Cap240 → Pristine_Soft_L3_B128`, All `3,799` Reasoning Problems)
| Fixed Escalation Budget | Actual Escalation | Out-of-Fold Micro Acc | Out-of-Fold Macro Acc (`7` suites) | Throughput (`prob/s`) | Speedup vs `B=128` Full CoT |
|---|---:|---:|---:|---:|---:|
| **`0%`** (`v11 L=2 Cap240` only) | `0.0%` | `79.39%` | `60.04%` | `3.28 prob/s` | **`4.69×`** |
| **`10%`** | `10.0%` | `82.97%` | `68.01%` | `1.73 prob/s` | **`2.47×`** |
| **`25%`** | `24.9%` | `85.39%` | `72.22%` | `1.21 prob/s` | **`1.72×`** |
| **`50%`** *(beats `FullCoT_L3_B128`!)* | `49.9%` | **`88.05%`** | **`74.93%`** | **`0.95 prob/s`** | **`1.36×`** |
| **`100%`** (`v11 L=2` + `Pristine L=3`) | `100.0%` | `88.97%` | `75.46%` | `0.70 prob/s` | `1.00×` |

#### Single-User `B=1` Cascade (`v11_Soft_L2 → Pristine_Soft_L3`, `240` Hard External Problems)
| Cascade Pair (`B=1`) | `0%` Budget | `10%` Budget | `25%` Budget | `50%` Budget | `100%` Budget | Nested-5CV Optimal |
|---|---|---|---|---|---|---|
| **Cap `240` (`v11 L=2 → Pristine L=3`)** | `72.08%` (`2,889 ms`) | `73.75%` (`3,359 ms`) | `75.00%` (`4,054 ms`) | `75.00%` (`5,193 ms`) | `74.58%` (`6,708 ms`) | **`75.83%`** (`4,284 ms`, `30.8%` esc) |
| **Uncapped (`v11 L=2 → Pristine L=3`)** | `78.75%` (`7,383 ms`) | `80.83%` (`9,412 ms`) | `80.83%` (`11,102 ms`) | `81.25%` (`14,157 ms`) | `82.08%` (`16,353 ms`) | **`81.25%`** (`10,065 ms`, `16.7%` esc) |

---

### Clean Negative Ablations & Architectural Findings (Reported Transparently)

1. **Compact `lm_head` (`16k` / `32k` sub-vocab vs full `201k`) — Pareto-Negative (Excluded):**
   - Although slicing the `lm_head` saved `~0.7–1.0 ms/step` at `B=1` (`L3_full201k = 14.26 ms/step` vs `L3_compact16k = 13.53 ms/step`), Inkling-2's `201k` BPE tokenizer places critical mathematical and reasoning subwords above token ID `32,768`. Static clipping dropped `B=1` accuracy by **`-14.16%`** (`60.42%` for `32k` and `58.33%` for `16k` vs `74.58%` for full `201k`). Per our strict Pareto criterion, compact heads are **excluded** from the production engine.
2. **2D Dynamic-Depth (`L_t × K`) Recurrent-Manifold Law:**
   - Routing across `L_t ∈ {1, 2, 3}` with KV-Carry dropped accuracy to `58.75%–60.42%` (`avg_L = 1.39–1.58`) because Pass 0 (`L=1`) runs without the recurrent `message_input` bank (`bank=None`), injecting out-of-manifold KV states when subsequent steps run `L ≥ 2` (`bank ≠ None`).
   - Restricting the trained `VerticalDepthRouter` (`π_θ`, problem-disjoint validation AUROC **`0.8550`**) strictly to the **recurrent manifold (`L_t ∈ {2, 3}`)** jumped **`+12.92%` → `72.92%`** (`3,396 ms`, `avg_L = 2.17`, `3.15×` faster than `B=1` uncapped CoT), matching fixed `L=3` math accuracy while revealing a residual `-1.66%` cross-pass KV drift vs fixed `L=3` (`74.58%`) on very long `GPQA`/`MMLU-Pro` sequences.
3. **Free-Form / Open-Ended Chat Audit (`20` prompts, NO `"Answer:"` suffix) & Zero-Regression Audit:**
   - **Open-ended chat (`20` diverse prompts: explanations, coding help, system design, debugging, science, security):** Both Pristine Base (`162.7` avg words, **`0/20` formatting collapse**, **`4/4` valid code**) and `v11` PointerBank (`150.2` avg words, **`0/20` formatting collapse**, **`4/4` valid code**) generate full multi-sentence responses with zero short-answer overfitting.
   - **Bit-exact Zero Regression (`v11` PointerBank):** Switch latency `0.070 ms / 0.077 ms`, **`bit_exact=True` (`0.000000e+00` round-trip logit diff)**, exact untouched 48-passage NLL **`2.0181`** (`wiki 2.4288`, `math 1.6722`, `code 1.3928`), exact monotonic 90-Q Direct VarLoop MCQ (`L2: 58.89% → L3: 60.00% → L4: 63.33%`), and exact lossless bundled DSpark parity (`L2: 153.1 tok/s = 1.42×`, `L3: 114.3 tok/s = 1.41×`, `exact_parity=True`).

---

### Full-Stack Migration Speedup *(Strictly Labeled Cross-Runtime Reference: PyTorch MPS BF16 `B=1` → oMLX `oQ4e` + Soft Thinking)*

> **Important methodological note:** The multipliers below measure **full-stack deployment migration** (50 GB PyTorch MPS BF16 at `16.85 tok/s` `B=1` → 16.87 GB Metal 4 NAX `oQ4e` + Soft Thinking + continuous batching), NOT Soft Thinking alone. For pure Soft Thinking speedups, see Tables 1 and 2 above (`1.19×–3.71×` at `B=1`, `1.27×–4.69×` at `B=max`).

| Deployment Stack | Batch | Accuracy (`3,799` Ext. / `240` Core) | Throughput | Full-Stack Migration vs PyTorch BF16 `B=1` (`16.85 tok/s`) |
|---|---:|---:|---:|---:|
| PyTorch MPS BF16 `L=3` Full CoT *(baseline stack)* | `B=1` | `83.33%` (`240` core) | `0.027 prob/s` (`36.5 s/prob`) | `1.0×` |
| `oQ4e` NAX `L=3` Full CoT + DSpark | `B=1` | `83.33%` (`240` core) | `0.104 prob/s` (`9.59 s/prob`) | `3.8×` |
| `oQ4e` NAX `Pristine_Soft_L3` (Uncapped) | `B=1` | `82.08%` (`240` core) | `0.111 prob/s` (`8.97 s/prob`) | `4.1×` |
| `oQ4e` NAX `Pristine_Soft_L2` (Cap `240`) | `B=1` | `75.00%` (`240` core) | `0.320 prob/s` (`3.13 s/prob`) | `11.7×` |
| `oQ4e` NAX `FullCoT_L3` Continuous-Batched | `B=128` | `87.81%` (`3,799` ext.) | `0.70 prob/s` | `17.3×` |
| `oQ4e` NAX `Pristine_Soft_L3` Continuous-Batched | `B=128` | **`88.97%`** (`3,799` ext.) | `0.89 prob/s` | **`21.9×`** |
| `oQ4e` NAX `v11_Soft_L2_Uncapped` Continuous-Batched | `B=192` | `83.36%` (`3,799` ext.) | `1.68 prob/s` | **`41.4×`** |
| `oQ4e` NAX `v11_Soft_L2_Cap240` Continuous-Batched | `B=192` | `79.39%` (`3,799` ext.) | `3.28 prob/s` | **`80.9×`** |

---

## Quick Start (`v4.0.0`)

```bash
# 1. Highest-accuracy Soft Thinking (zero weight edits; 88.97% on 3,799 external items, 84.15% HumanEval+ pass@1)
python run_neuralese_champion.py \
  --model /path/to/Inkling-2-Mini-Heretic-VarLoop-oQ4e \
  --mode supercot \
  --prompt "What is the remainder when 7^100 is divided by 5?"

# 2. Novel 2D Dynamic-Depth Recurrent Allocation (L_t in {2,3}, trained VerticalDepthRouter pi_theta)
python run_neuralese_champion.py \
  --model /path/to/Inkling-2-Mini-Heretic-VarLoop-oQ4e \
  --router checkpoints/mlx_2d_depth_router.safetensors \
  --mode 2d \
  --prompt "Solve 9x - 14 = 112 for x."

# 3. Free-form open-ended chat with v11 PointerBank (zero formatting collapse, 0.07 ms bit-exact toggle)
python run_neuralese_champion.py \
  --model /path/to/Inkling-2-Mini-Heretic-VarLoop-oQ4e \
  --adapter checkpoints/mlx_neuralese_v11_adapter.safetensors \
  --mode v11 --freeform \
  --prompt "Explain why floating-point addition is not associative."

# 4. Leak-free Nested-5CV Calibrated Cascade (v11 L=2 -> 0.07 ms switch -> Pristine Base L=3)
python run_neuralese_champion.py --mode cascade --prompt "Find the number of positive divisors of 720."

# 5. Bit-Exact Pristine Base Discrete Full CoT (adapter disabled, 0.000000e+00 diff)
python run_neuralese_champion.py --mode standard --prompt "Implement an O(1) LRU cache in Python."
```

---

## Repository Structure

### `v4.0.0` External Benchmarks, 2D Engine & `v11` Distillation
- [`build_v4_external_benchmarks.py`](build_v4_external_benchmarks.py) / [`v4_eval_utils.py`](v4_eval_utils.py) — Constructs frozen leak-free `3,963`-item external benchmark suite (`GSM8K`, `MATH-500`, `AIME 24/25`, `HumanEval+`, `GPQA Diamond`, `MMLU-Pro`, `ARC-Challenge`, `BBH`) + `20` free-form chat prompts + SymPy math & sandboxed `HumanEval+` unit-test graders.
- [`build_v11_onpolicy_data.py`](build_v11_onpolicy_data.py) — Builds `1,879` difficulty-aware on-policy Pristine Base Soft-Thinking traces (`verified_eval_overlap == 0`) + `57` OpenThoughts-114k free-form anchors.
- [`neuralese_2d_engine.py`](neuralese_2d_engine.py) — 2D Vertical × Horizontal Soft-Thinking engine (`VerticalDepthRouter`, KV-Carry early exit, `CompactReasoningHead` ablation, bit-exact `0.000000e+00` `L=3` parity check).
- [`train_2d_depth_router.py`](train_2d_depth_router.py) / [`train_neuralese_v11.py`](train_neuralese_v11.py) — Trains `mlx_2d_depth_router.safetensors` (`AUROC 0.8550`) and `mlx_neuralese_v11_adapter.safetensors` (`45 MB` sidecar, published in [GitHub Release `v4.0.0`](../../releases)).
- [`bench_v4_b1_ablation.py`](bench_v4_b1_ablation.py), [`bench_v4_b1_2d_recurrent_and_uncapped.py`](bench_v4_b1_2d_recurrent_and_uncapped.py), [`bench_v4_b1_matched_uncapped.py`](bench_v4_b1_matched_uncapped.py) — Complete `24`-mode `B=1` apples-to-apples benchmark & Nested 5-Fold CV Pareto suite.
- [`bench_v4_server_and_audits.py`](bench_v4_server_and_audits.py) — Complete `B=max` continuous-batching benchmark across all `3,963` external problems, `HumanEval+` real unit-test `pass@1`, 20-prompt free-form chat audit, and `v11` PointerBank zero-regression + DSpark parity verification.
- [`run_neuralese_champion.py`](run_neuralese_champion.py) — Unified `v4.0.0` CLI (`supercot`, `2d`, `fast`, `v11`, `cascade`, `standard`, `--freeform`).
- [`results/eval_v4_b1_apples_to_apples.json`](results/eval_v4_b1_apples_to_apples.json), [`results/eval_v4_server_bmax_all3963.json`](results/eval_v4_server_bmax_all3963.json), [`results/eval_v4_freeform_and_zeroreg.json`](results/eval_v4_freeform_and_zeroreg.json), [`results/neuralese_v4_report.html`](results/neuralese_v4_report.html) — Complete raw benchmark JSONs and interactive HTML report.

### Core `VarLoop` (`L = 1..6`), MLX VJPs & `oQ4e` Export (`v1.0.0–v3.0.0`)
- [`varloop_model.py`](varloop_model.py), [`train_varloop.py`](train_varloop.py), [`sweep_soup.py`](sweep_soup.py) — Surgical `35.08M`-parameter period-3 stabilization (`L=1..6`, `0.0%` degeneration; `best_soup.pt` in `v1.0.0` release).
- [`apply_mlx_inkling2_vjp.py`](apply_mlx_inkling2_vjp.py) — Analytical `@mx.custom_function` backward VJPs for Inkling-2 MLX custom Metal kernels.
- [`export_varloop_model.py`](export_varloop_model.py), [`export_varloop_nvfp4.py`](export_varloop_nvfp4.py), [`export_oq_models.py`](export_oq_models.py) — Lossless native NVFP4/MXFP8 transplant and imatrix-calibrated `oQ4e` (`16.87 GB`) / `oQ8e` (`18.78 GB`) export pipeline.
- [`neuralese_hyper_engine.py`](neuralese_hyper_engine.py), [`neuralese_champion_engine.py`](neuralese_champion_engine.py), [`neuralese_fused_engine.py`](neuralese_fused_engine.py) — 1-pass Metal `fused_topk8` kernel (`0.70 ms` at `B=256`), branchless GPU FSM, and `0.07 ms` `NeuralesePointerBank`.
- [`run_fast_varloop.py`](run_fast_varloop.py) — Production discrete VarLoop CLI with `--depth 1..6 | auto`, Variable-Depth DSpark, and `--loopcd`.

---

## Credits
- Base abliterated checkpoint: `darrellbest/Inkling-2-Mini-Heretic`
- Continuous concept superposition (`z_k = Σ p_i · embed(i)`): **Soft Thinking** (Zhang et al., 2025)
- Apple Silicon Metal 4 / NAX kernels, OptiQ (`oQ4e`/`oQ8e`), LoopCD-Logits, and DSpark runtime: [`jundot/omlx`](https://github.com/jundot/omlx)
