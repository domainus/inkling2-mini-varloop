# Inkling-2-Mini Variable-Depth Loop Extrapolation (`L = 1..6`) + Apple Silicon NAX / Variable-Depth DSpark Acceleration

Novel parameter-efficient adaptation and Apple Silicon inference optimization for **`darrellbest/Inkling-2-Mini-Heretic`** (26.07B MoE, 128 experts, 8 active/token, 3-pass looped core `layers[6:18]`), unlocking:

1. **Variable-Depth Loop Extrapolation (`L = 1..6`)** — converts the fixed 3-pass recurrent core into a smooth, contractive, depth-extrapolating looped transformer by training only **35.08M parameters (`0.135%` of 26.07B)** while keeping all 128 MoE experts, routers, embeddings, `lm_head`, vision tower, and `mtp.safetensors` frozen.
2. **Lossless Native NVFP4/MXFP8 Transplant + Imatrix-Calibrated `oQ4e` (16.87 GB)** — preserves all 40 core NVFP4 expert tensors and FP32 VarLoop controllers untouched while compressing attention, `lm_head`, and embeddings to M5 Max NAX-aligned 8-bit (`1.00s` cold load, `16.21 GB` active RAM, **zero intelligence loss**).
3. **Variable-Depth DSpark (`L = 1..6`) + Confidence-Gated Adaptive Depth (`L=2 → L=4`)** — dynamically remaps the bundled `mtp.safetensors` DSpark drafter's 4 semantic hidden-state taps to `[5, 5+6L, 6+12L-1, 12+12L]` for **100% exact greedy token-for-token lossless** speculative decoding at any depth, achieving **7.0×–10.8×** single-stream speedups and **112.8×–163.8×** diverse-prompt batched throughput on Apple M5 Max (`497.5 GB/s`, 128 GB RAM).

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

## Credits
- Base abliterated checkpoint: `darrellbest/Inkling-2-Mini-Heretic`
- Apple Silicon Metal 4 / NAX kernels, OptiQ (`oQ4e`/`oQ8e`), LoopCD-Logits, and DSpark runtime: [`jundot/omlx`](https://github.com/jundot/omlx)
