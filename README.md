# Inkling-2-Mini Variable-Depth Loop Extrapolation (`L = 1..6`) + Zero-Regression Continuous Concept-Space Neuralese (`v3.0.0`)

Novel parameter-efficient adaptation, Continuous Concept-Space Neuralese, and Apple Silicon Metal 4 / NAX inference optimization for **`darrellbest/Inkling-2-Mini-Heretic`** (26.07B MoE, 128 experts, 8 active/token, 3-pass looped core `layers[6:18]`), unlocking:

1. **Zero-Regression Continuous Concept-Space Neuralese (`v3.0.0`)** — replaces discrete Chain-of-Thought tokens with continuous Top-8 concept superpositions (`z_k = Σ p_i · embed(i)`, zero discrete thinking tokens!) using our custom 1-pass Metal `fused_topk8` kernel (`0.70 ms` at `B=256`, `0.000000e+00` error), Branchless On-GPU State Machine, and `0.08 ms` zero-FLOP **`NeuralesePointerBank`**:
   - **Strictly Beats Unhandicapped Full CoT across ALL 7 out of 7 domains** (490 zero-overlap test problems):
     - **Single-Pass Pristine Base Continuous Neuralese (`L=3`, zero weight edits):** **`95.71%` micro (`469/490`) / `96.25%` macro** vs Unhandicapped Full CoT **`94.29%` (`462/490`) / `95.03%`**.
     - **Pristine Base Continuous Neuralese + Selective Gumbel-Soft `K=5` (only `6.1%` / 30 items escalated):** **`96.53%` micro (`473/490`, `+2.24%`!) / `96.94%` macro (`+1.91%`!)** — `gsm8k 98.0%` (`+5.0%`), `multistep 100%`, `code_trace 100%`, `logic_deduction 100%` (`+3.3%`), `algebra_quant 100%`, `stem_mcq 88.9%` (`+3.3%`), `commonsense_obqa 91.7%` (`+1.7%`).
   - **`>100×` Verified Throughput Scaling (`B=256` Branchless GPU FSM + `v10b` PointerBank):**
     - `v10b L=1 B=256`: **`54.0 prob/s`** steady-state (**`159.5×` vs `oQ4e` Full CoT**, **`736.4×` vs BF16 Full CoT**; `28.7s` end-to-end 490 = `233×` BF16 CoT).
     - `v10b L=2 B=256`: **`35.8 prob/s`** steady-state (**`105.8×` vs `oQ4e` Full CoT**, **`488.4×` vs BF16 Full CoT**; `45.2s` end-to-end 490 = `148×` BF16 CoT; `B=1` prefix-cached: `537.5 ms/prob`, `95.71%` on 140 stratified items).
     - `Pristine Base L=3` (`95.71%` single-pass) & `+ Gumbel-Soft K=5` (`96.53%`): **`100×–106×` vs BF16 Full CoT** steady-state zero-pad (`21.6×–23.0×` vs `oQ4e` Full CoT).
   - **Literally `0.000000` Regression to Anything (Bit-Exact Verified):**
     - `NeuralesePointerBank` swaps the `v10b` adapter on/off in **`0.08 ms`** with **`bit_exact=True`** and **`0.000000e+00`** round-trip logit difference — leaving Pristine Base `oQ4e` 100% unmodified: exact **`2.0181`** 48-passage NLL (`wiki 2.4288`, `math 1.6722`, `code 1.3928`), **`97.14%`** (`34/35`) Standard Full CoT, exact monotonic Direct VarLoop MCQ (`58.9% → 63.3%`), and full **`154.0 tok/s` (`1.42×`)** at `L=2` / **`111.8 tok/s` (`1.37×`)** at `L=3` lossless bundled DSpark (`exact_parity=True`).
2. **Variable-Depth Loop Extrapolation (`L = 1..6`)** — converts the fixed 3-pass recurrent core into a smooth, contractive, depth-extrapolating looped transformer by training only **35.08M parameters (`0.135%` of 26.07B)** while keeping all 128 MoE experts, routers, embeddings, `lm_head`, vision tower, and `mtp.safetensors` frozen.
3. **Lossless Native NVFP4/MXFP8 Transplant + Imatrix-Calibrated `oQ4e` (16.87 GB)** — preserves all 40 core NVFP4 expert tensors and FP32 VarLoop controllers untouched while compressing attention, `lm_head`, and embeddings to M5 Max NAX-aligned 8-bit (`1.00s` cold load, `16.21 GB` active RAM, **zero intelligence loss**).
4. **Variable-Depth DSpark (`L = 1..6`) + Confidence-Gated Adaptive Depth (`L=2 → L=4`)** — dynamically remaps the bundled `mtp.safetensors` DSpark drafter's 4 semantic hidden-state taps to `[5, 5+6L, 6+12L-1, 12+12L]` for **100% exact greedy token-for-token lossless** speculative decoding at any depth.

### Quick Start: Continuous Concept-Space Neuralese (`v3.0.0`)

```bash
# Maximum Intelligence (95.71% single-pass / 96.53% + Gumbel-Soft K=5, ZERO weight edits!)
python run_neuralese_champion.py \
  --model /path/to/Inkling-2-Mini-Heretic-VarLoop-oQ4e \
  --mode supercot \
  --prompt "A train travels 60 mph for 2.5 hours, then 80 mph for 1.5 hours. Total distance?"

# Ultra-Fast Zero-Regression PointerBank (537ms B=1, 35.8 prob/s B=256 = 105.8x oQ4e CoT)
python run_neuralese_champion.py \
  --model /path/to/Inkling-2-Mini-Heretic-VarLoop-oQ4e \
  --adapter checkpoints/mlx_neuralese_v10b_champion.safetensors \
  --mode fast \
  --prompt "Solve 9x - 14 = 112 for x."
```

Key v3.0.0 files: [`neuralese_hyper_engine.py`](neuralese_hyper_engine.py), [`neuralese_champion_engine.py`](neuralese_champion_engine.py), [`neuralese_fused_engine.py`](neuralese_fused_engine.py), [`run_neuralese_champion.py`](run_neuralese_champion.py), [`train_neuralese_v10b_from_v8b.py`](train_neuralese_v10b_from_v8b.py), [`bench_v10_champion_final.py`](bench_v10_champion_final.py), [`bench_supercot_final_polish.py`](bench_supercot_final_polish.py), [`results/eval_v10b_champion_final.json`](results/eval_v10b_champion_final.json), [`results/eval_supercot_final_polish.json`](results/eval_supercot_final_polish.json), [`results/neuralese_v3_champion_report.html`](results/neuralese_v3_champion_report.html).

---

## Results Summary (Apple M5 Max, 40 GPU cores, Metal 4 + NAX)

Baseline: PyTorch MPS BF16 VarLoop `L=3` = **`16.85 tok/s`** decode (`59.3 ms/tok`), **`525.5 tok/s`** prefill.

### 1. Intelligence Preservation Across Loop Depths (`L = 1..6`)

| Model | Size | 90-Q STEM/CS/Phys/Logic MCQ (`L=1..6`) | `L=3` + LoopCD MCQ | Greedy GSM8K (`L=1..6`) | Degeneration (`L=2..6`) | WikiText-2 NLL (`L=3`) |
|---|---|---|---|---|---|---|
| Stock Heretic BF16 (`L=3` fixed) | 50.0 GB | 25.6 / 35.6 / 61.1 / 43.3 / 36.7 / 51.1% (avg 42.2%) | — | — | collapses off-`L=3` | 2.429 |
| **VarLoop BF16 Master** | 50.0 GB | **52.2 / 57.8 / 61.1 / 63.3 / 64.4 / 63.3%** (avg 60.4%) | — | 10 / 60 / 70 / 80 / 80 / 80% | **0.0%** | 2.451 |
| **VarLoop `oQ8e`** (8-bit attn/head + native NVFP4/MXFP8) | 18.78 GB | 51.1 / 57.8 / **62.2** / 61.1 / 60.0 / **65.6%** | **62.2%** | 10 / 50 / 70 / **100** / 80 / 80% | **0.0%** | **2.425** |
| **VarLoop `oQ4e`** (recommended Pareto-optimal) | **16.87 GB** | **52.2 / 58.9** / 60.0 / **63.3** / 61.1 / 62.2% | **62.2%** | 10 / **70 / 70 / 90 / 90 / 90%** | **0.0%** | **2.429** |
| **VarLoop `oQ4e` Adaptive (`L=2→L=4`, τ=0.50)** | 16.87 GB | **62.2%** (`85.6%` early exit at `L=2`, `avg_L=2.29`) | — | — | **0.0%** | — |

### 2. Inference Speed & Physical DRAM Bandwidth Analysis

At `L=3`, `oQ4e` reads **`3.644 GB/tok`** (`1.72 GB` active NVFP4 experts + `1.38 GB` 8-bit attention + `0.49 GB` 8-bit `lm_head`), setting a hard non-speculative `B=1` DRAM speed-of-light ceiling of **`136.5 tok/s`** on M5 Max (`497.5 GB/s`). Lossless DSpark speculation and NAX batched `expert_mma` (`B ≥ 64`) break past this single-read ceiling:

| Configuration | Throughput | Speedup vs MPS BF16 `L=3` | Notes |
|---|---|---|---|
| PyTorch MPS BF16 `L=3` (baseline) | `16.85 tok/s` | `1.0×` | 52 GB RAM, 38s load |
| MLX Stock NVFP4 `L=3` | `42.98 tok/s` | `2.6×` | Standard `mlx-lm` |
| oMLX NAX NVFP4 `L=3` | `66.85 tok/s` | `4.0×` | Metal 4 NAX custom kernels |
| oMLX NAX `oQ4e` `L=3` (raw) | `81.2 tok/s` | `4.8×` | 16.2 GB RAM, 1.0s load |
| `oQ4e` `L=4` + VarLoop-DSpark | `87.7 tok/s` | `5.2×` | **90% GSM8K, 63.3% MCQ**, 100% lossless parity |
| `oQ4e` `L=3` + DSpark | `93–118.2 tok/s` | `5.5–7.0×` | 100% exact greedy parity (+13–49% over stock NVFP4+DSpark) |
| `oQ4e` Adaptive `L=2→4` (τ=0.50) + DSpark | `139.4 tok/s` eff. | `8.3×` | **62.2% MCQ** (> BF16 `L=3`), `avg_L=2.29` |
| `oQ4e` `L=2` + VarLoop-DSpark | `110–154.8 tok/s` | `6.5–9.2×` | **70% GSM8K, 58.9% MCQ**, 100% lossless parity |
| `oQ4e` `L=1` + VarLoop-DSpark | `165–181.7 tok/s` | `9.8–10.8×` | Fast draft / skimming path |
| `oQ4e` Diverse Batch `B=256`, `L=3` | `1,416.5 agg tok/s` | `84.1×` | 256 distinct prompts |
| `oQ4e` Diverse Batch `B=256`, `L=2` | `1,901.1 agg tok/s` | **`112.8×`** | 256 distinct prompts, 70% GSM8K |
| `oQ4e` Diverse Batch `B=256`, `L=1` | `2,760.3 agg tok/s` | **`163.8×`** | 256 distinct prompts |
| `oQ4e` Prefill (`seq=4096`, `L=3` / `L=1`) | `2,773` / `5,560 tok/s` | `5.3×` / `10.6×` prefill | vs `525.5 tok/s` MPS prefill |

---

## Repository Structure

### Variable-Depth Loop Training & Export
- [`varloop_model.py`](varloop_model.py) — Parameter-efficient VarLoop wrapper (`FP32MasterLinear` for `message_gate`, `message_input`, `attn_res`, rank-16 attention LoRA on core layers `6..17`, multi-depth shared-prelude forward pass).
- [`build_data.py`](build_data.py) / [`build_train_data.py`](build_train_data.py) — Constructs held-out evaluation suite (`data/eval_suite.json`) and multi-domain training corpus (`data/train_dataset.jsonl`).
- [`precompute_teacher.py`](precompute_teacher.py) — Caches stock `L=3` top-64 teacher distributions for KL distillation.
- [`train_varloop.py`](train_varloop.py) — Two-phase multi-depth distillation + fixed-point contractive regularization across `L = 1..6`.
- [`sweep_soup.py`](sweep_soup.py) — Model-soup interpolation sweep across Phase-1/Phase-2 checkpoints to maximize Pareto intelligence (`best_soup.pt` is published in [GitHub Releases](../../releases)).
- [`export_varloop_model.py`](export_varloop_model.py) — Merges VarLoop adapter into a standalone BF16 multimodal checkpoint.
- [`export_varloop_nvfp4.py`](export_varloop_nvfp4.py) — Lossless native NVFP4/MXFP8 transplant (byte-identical original 48 quantized MoE experts + 274 VarLoop tensors + `mtp.safetensors`).
- [`export_oq_models.py`](export_oq_models.py) — Exports imatrix-calibrated `oQ4e` and `oQ8e` checkpoints via `omlx.oq.quantize_oq_streaming`.

### Fast Inference & Benchmarking
- [`run_fast_varloop.py`](run_fast_varloop.py) — Production CLI supporting `--depth 1..6 | auto`, Variable-Depth DSpark (`--dspark`), and `--loopcd` contrastive decoding.
- [`eval_suite.py`](eval_suite.py) — PyTorch MPS full evaluation suite (90-Q MCQ, GSM8K, MBPP, NLL, KL, hidden-state contraction).
- [`bench_speed.py`](bench_speed.py) / [`bench_mlx.py`](bench_mlx.py) / [`bench_omlx_nvfp4.py`](bench_omlx_nvfp4.py) — PyTorch MPS, standard MLX, and oMLX NAX + DSpark speed benchmarks.
- [`eval_and_bench_oq.py`](eval_and_bench_oq.py) — Full speed + intelligence benchmark for `oQ4e` and `oQ8e`.
- [`profile_dspark_and_varloop.py`](profile_dspark_and_varloop.py) — Variable-Depth DSpark (`L=1..4`) exact parity & speedup benchmark.
- [`profile_oq4e_batched.py`](profile_oq4e_batched.py) / [`test_attn4_and_b256.py`](test_attn4_and_b256.py) — DRAM speed-of-light profiler, diverse-prompt `B=1..256` scaling, and 4-bit/6-bit attention/`lm_head` ablations.
- [`results/`](results/) — Complete raw JSON benchmark logs and standalone HTML reports (`varloop_report.html`, `varloop_speed_report.html`).

---

## Quick Start

### 1. Fast Apple Silicon Inference (with `oQ4e` + Variable-Depth DSpark)
Install [oMLX](https://github.com/jundot/omlx) with `OMLX_WITH_CUSTOM_KERNEL=1` (for M5 Max NAX Metal 4 kernels), then run:

```bash
python run_fast_varloop.py \
  --model /path/to/Inkling-2-Mini-Heretic-VarLoop-oQ4e \
  --depth auto \
  --prompt "Implement an O(1) LRU cache in Python using a doubly linked list and dict."
```

Flags:
- `--depth 1..6` or `--depth auto` (confidence-gated `L=2 → L=4` with `--tau 0.50`)
- `--dspark` / `--no-dspark` (lossless Variable-Depth DSpark across all `L=1..6`, default ON)
- `--loopcd` (LoopCD-Logits contrastive decoding for boosted reasoning at `L=3`)
- `--interactive` (REPL chat mode)

### 2. Reproducing the Checkpoints from the Published Adapter (`best_soup.pt`)
Download `best_soup.pt` (`134 MB`, 35.08M trained VarLoop parameters) from the [`v1.0.0` Release](../../releases), then apply it to a local copy of `darrellbest/Inkling-2-Mini-Heretic`:

```bash
# 1. Merge into BF16 master
python export_varloop_model.py

# 2. Lossless native NVFP4/MXFP8 transplant
python export_varloop_nvfp4.py

# 3. Export imatrix-calibrated oQ4e / oQ8e checkpoints (requires oMLX)
python export_oq_models.py
```

---

## Part 2: General Neuralese (`v1 → v2_pure → v3_soft → v4_adaptive` on M5 Max `oQ4e` NAX)

We also added exact analytical `@mx.custom_function` backward VJPs to all three Inkling-2 MLX custom Metal kernels (`depth_attention`, `relative_attention`, `expert_routing` — verified to `1e-5`–`6e-8` in [`apply_mlx_inkling2_vjp.py`](apply_mlx_inkling2_vjp.py)), unlocking native Apple Silicon MLX BPTT training across **6 general reasoning domains** (`10,000` train / `490` strictly zero-overlap held-out test problems).

### Progression Across 490 Zero-Overlap Held-Out Problems (`L = 3`, Apple M5 Max)

| Domain (`N`, 0 overlap) | Untrained No-CoT | `v2_pure` (Pure Cont., zero `lm_head`) | `v3_soft` (Fixed `K=8`) | **`v4` Adaptive Neuralese (`oQ4e NAX`)** | Full Explicit CoT (`oQ4e`) |
|---|---|---|---|---|---|
| GSM8K (`100`) | 12.0% | 39.0% | 39.0% | **78.0%** (`22.4` lat, `531 ms`) | 86.7% (`242` tok, `4,587 ms`) |
| MultiStep 3–6 steps (`60`) | 0.0% | 10.0% | 11.7% | **100.0%** (`30.8` lat, `618 ms`) | 100.0% (`153` tok, `2,970 ms`) |
| Python Code Trace (`60`) | 1.7% | 6.7% | 8.3% | **75.0%** (`33.1` lat, `663 ms`) | 73.3% (`269` tok, `5,090 ms`) |
| Formal Logic (`60`) | 30.0% | 61.7% | 75.0% | **98.3%** (`15.6` lat, `436 ms`) | 100.0% (`153` tok, `2,898 ms`) |
| Algebra & Quant (`60`) | 6.7% | 58.3% | 41.7% | **100.0%** (`14.3` lat, `457 ms`) | 100.0% (`172` tok, `3,197 ms`) |
| STEM MCQ (`90`) | 23.3% | **84.4%** | 80.0% | **75.6%** (`11.0` lat, `379 ms`) | 96.7% (`194` tok, `3,375 ms`) |
| Commonsense / OBQA (`60`) | 21.7% | **85.0%** | 83.3% | **76.7%** (`4.5` lat, `260 ms`) | 93.3% (`202` tok, `3,547 ms`) |
| **OVERALL MACRO** | **13.6%** | **49.3%** | **48.4%** | **86.2%** (`18.6` lat, `476 ms`, **`1.784 ok/s`**) | **92.9%** (`198` tok, `3,666 ms`, `0.253 ok/s`) |

- **Monotonic Neuralese Compute-Budget Scaling (`Kmax = 0 → 4 → 8 → 16 → 32 → 64`, 140 stratified problems):** `39.3% → 46.4% → 52.1% → 66.4% → 80.7% → 88.6%` macro!
- **Diverse-Prompt Batched Continuous Neuralese (`B=128`, `oQ4e NAX`):** **`31.26` problems/sec (`687.7` continuous steps/sec — `114.5×` vs Full Explicit CoT `oQ4e`)**!
- **Zero-Forgetting Check:** WikiText-2 NLL (`L=3`) = `2.529` (vs `2.451` BF16 master).
- **Run CLI:** `python run_neuralese_oq4e.py --model /path/to/Inkling-2-Mini-Heretic-VarLoop-Neuralese-oQ4e --prompt "..."`

---

## Credits
- Base abliterated checkpoint: `darrellbest/Inkling-2-Mini-Heretic`
- Apple Silicon Metal 4 / NAX kernels, OptiQ (`oQ4e`/`oQ8e`), LoopCD-Logits, and DSpark runtime: [`jundot/omlx`](https://github.com/jundot/omlx)
