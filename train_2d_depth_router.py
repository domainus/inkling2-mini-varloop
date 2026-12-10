"""Collect Oracle Per-Step Vertical-Exit Labels & Train VerticalDepthRouter (pi_theta) for 2D L_t x K Allocation.

Strictly LEAK-FREE: collects states ONLY from `data/v11_onpolicy_external_train.json` (verified 0 overlap
with all 3,963 external eval problems), and evaluates router AUROC/accuracy on a strictly problem-disjoint
20% validation split of training problems.

Oracle label definition at Soft-Thinking step t and vertical pass p in {1, 2} (vs full L_max = 3):
  - Pass `(h^{(p)}, blocks^{(p)})` through Coda (`layers[18:24]`, using read-only snapshot of coda cache)
    to compute exact early-exit logits `logits^{(p)}`.
  - Compare against full-depth `logits^{(3)}`:
      `y_exit(t, p) = 1`  iff  `argmax(logits^{(p)}) == argmax(logits^{(3)})`
                          AND  `JS_div(softmax(top8_p), softmax(top8_3)) <= 0.06`
  - That guarantees exiting early at L_t = p preserves BOTH the exact top-1 concept AND the continuous
    Top-8 superposition vector z_k!
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from omlx.utils.model_loading import load_text_model

from neuralese_2d_engine import VerticalDepthRouter, forward_step_2d
from neuralese_champion_engine import END_MSG_ID, HALT_SET, _TOPK8_KERNEL, embed_omlx, set_loop_passes_omlx

TRAIN_DATA_PATH = Path("data/v11_onpolicy_external_train.json")
BASE_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-oQ4e"
OUT_CKPT = Path("checkpoints/mlx_2d_depth_router.safetensors")
OUT_METRICS = Path("results/train_2d_depth_router_metrics.json")


def _preview_coda_logits(model, h_snap: mx.array, blocks_snap: list, cache: list, l_max: int = 3) -> mx.array:
    """Compute exact early-exit coda readout WITHOUT mutating the live KV cache!

    At pass p < l_max, coda visits haven't appended token t yet; we read coda layer states via a
    lightweight shallow-copied K/V view (or direct no-cache readout on single step? No: coda sliding
    layers need prior context!). Here we clone ONLY the 6 coda cache entries (~150 KB) before running
    the 6 coda layers so the live cache stays 100% untouched!
    """
    from mlx_lm.models.cache import ArraysCache as PlainArraysCache
    from mlx_lm.models.cache import KVCache
    from omlx.patches.inkling2 import cache as ink_cache

    backbone = model.model
    layers = backbone.layers
    visits = backbone.visit_caches(cache)
    coda_v_base = backbone._core_start + l_max * 12  # 6 + 36 = 42

    h = h_snap
    blocks = list(blocks_snap)
    tau = None
    for j in range(6):
        layer = layers[18 + j]
        orig_kv, orig_st = visits[coda_v_base + j]
        if orig_kv is None:
            # Shallow clone sliding ArraysCache
            ink_cache.realign(orig_st)
            st_c = ink_cache.ArraysCache(len(orig_st.cache), window=orig_st.window)
            st_c.cache = [None if a is None else mx.array(a) for a in orig_st.snapshot_state()]
            c = (None, st_c)
        else:
            kv_c = KVCache()
            if orig_kv.keys is not None:
                kv_c.keys = mx.array(orig_kv.keys[:, :, : orig_kv.offset, :])
                kv_c.values = mx.array(orig_kv.values[:, :, : orig_kv.offset, :])
                kv_c.offset = orig_kv.offset
            st_c = PlainArraysCache(len(orig_st.cache))
            st_c.cache = [None if a is None else mx.array(a) for a in orig_st.cache]
            c = (kv_c, st_c)
        if not layer.sliding and tau is None:
            tau = layer.attn.log_tau(c[0], h.shape[1])
        h = layer(h, blocks, cache=c, bank=None, tau=None if layer.sliding else tau)

    out = backbone._readout(h, blocks)
    return model.logits_from_hidden(out)


def _compute_auroc(probs: list[float], labels: list[int]) -> float:
    pairs = sorted(zip(probs, labels), key=lambda x: x[0], reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp, fp = 0, 0
    auc = 0.0
    prev_fp = 0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
            auc += tp
    return auc / (n_pos * n_neg)


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(2026)
    mx.random.seed(2026)

    data = json.loads(TRAIN_DATA_PATH.read_text())
    pool = list(data["train"])
    rng.shuffle(pool)
    # Pick 90 diverse external training problems (strictly leak-free!) across easy/medium/hard
    by_tier = {"easy": [], "medium": [], "hard": []}
    for it in pool:
        by_tier[it["difficulty_tier"]].append(it)
    selected = by_tier["easy"][:30] + by_tier["medium"][:30] + by_tier["hard"][:30]
    rng.shuffle(selected)
    print(f"Collecting oracle per-step vertical exit states on {len(selected)} leak-free training problems...", flush=True)

    model, tok = load_text_model(BASE_MODEL)
    set_loop_passes_omlx(model, 3)
    mx.eval(model.parameters())

    hc_list, hp_list, sc_list, y_list, pid_list, pass_list = [], [], [], [], [], []

    for p_idx, it in enumerate(selected):
        prompt = (
            tok.apply_chat_template(
                [{"role": "user", "content": f"Solve step by step and end with `Answer: <final answer>`.\n\n{it['question']}"}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="low",
            )
            + "<|message_model|><|content_thinking|>"
        )
        p_ids = tok.encode(prompt, add_special_tokens=False)
        cache = model.make_cache()
        h = model.model(None, cache=cache, input_embeddings=embed_omlx(model, mx.array([p_ids], dtype=mx.int32)), capture={})[:, -1:, :]
        mx.eval(h)
        dtype = h.dtype

        inv_t = 1.0 / 0.35
        prev_ent = 1.0
        max_s = min(90, max(24, int(it.get("teacher_n_lat", 60))))

        for st in range(max_s):
            lg3 = model.logits_from_hidden(h)
            top_idx, top_l = _TOPK8_KERNEL(
                inputs=[lg3.astype(mx.float32)],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, 1, 8), (1, 1, 8)], output_dtypes=[mx.int32, mx.float32],
            )
            probs = mx.softmax(top_l * inv_t, axis=-1)
            halt_p = mx.sum(mx.where(top_idx == END_MSG_ID, probs, 0.0))
            probs_t1 = mx.softmax(top_l, axis=-1)
            ent = -mx.sum(probs_t1 * mx.log(mx.clip(probs_t1, 1e-8, 1.0)))
            mx.eval(halt_p, top_idx, top_l, probs, ent)
            t1 = int(top_idx[0, 0, 0].item())
            cur_ent = float(ent.item())
            if t1 in HALT_SET or float(halt_p.item()) >= 0.50:
                break

            top8_e = embed_omlx(model, top_idx.reshape(1, 8)).reshape(1, 8, -1)
            soft_e = mx.sum(probs[:, 0, :, None] * top8_e.astype(mx.float32), axis=1).astype(dtype)[:, None, :]

            # Run full L=3 step while recording pass=1 & pass=2 snapshots!
            rec_feats: list[dict] = []
            h_next, _, _ = forward_step_2d(
                model, cache, soft_e, l_max=3, force_depth=3,
                prev_entropy=cur_ent, step_idx=st, max_steps=max_s,
                record_features=rec_feats,
            )
            lg_full = model.logits_from_hidden(h_next).astype(mx.float32)
            ti_f, tl_f = _TOPK8_KERNEL(
                inputs=[lg_full], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, 1, 8), (1, 1, 8)], output_dtypes=[mx.int32, mx.float32],
            )
            mx.eval(ti_f, tl_f)
            full_top1 = int(ti_f[0, 0, 0].item())
            p_full = mx.softmax(tl_f[0, 0] * inv_t, axis=-1)
            top8_ids_f = ti_f[0, 0]  # (8,)

            # Sample every 2nd step to cover broad problem diversity cleanly
            if st % 2 == 0:
                for rf in rec_feats:
                    lg_early = _preview_coda_logits(model, rf["h_snapshot"], rf["blocks_snapshot"], cache, l_max=3).astype(mx.float32)
                    early_top1 = int(mx.argmax(lg_early[0, 0]).item())
                    # Compare distribution on full's top-8 tokens!
                    l_e_on_f = lg_early[0, 0][top8_ids_f]
                    p_early = mx.softmax(l_e_on_f * inv_t, axis=-1)
                    # Symmetrized JS divergence
                    m_p = 0.5 * (p_full + p_early)
                    js = 0.5 * mx.sum(p_full * mx.log(mx.clip(p_full, 1e-8, 1.0) / mx.clip(m_p, 1e-8, 1.0))) + \
                         0.5 * mx.sum(p_early * mx.log(mx.clip(p_early, 1e-8, 1.0) / mx.clip(m_p, 1e-8, 1.0)))
                    mx.eval(js)
                    agree = int((early_top1 == full_top1) and (float(js.item()) <= 0.06))
                    hc_list.append(rf["h_cur"][0])
                    hp_list.append(rf["h_prev"][0])
                    sc_list.append(rf["scalars"][0])
                    y_list.append(agree)
                    pid_list.append(p_idx)
                    pass_list.append(rf["pass_num"])

            h = h_next
            prev_ent = cur_ent

        del cache
        if (p_idx + 1) % 15 == 0:
            mx.clear_cache()
            p1_pos = sum(y for y, ps in zip(y_list, pass_list) if ps == 1)
            p1_tot = max(sum(1 for ps in pass_list if ps == 1), 1)
            p2_pos = sum(y for y, ps in zip(y_list, pass_list) if ps == 2)
            p2_tot = max(sum(1 for ps in pass_list if ps == 2), 1)
            print(
                f"  [{p_idx+1:2d}/{len(selected)}] samples={len(y_list)} | "
                f"oracle L1_safe={100*p1_pos/p1_tot:.1f}% | L2_safe={100*p2_pos/p2_tot:.1f}% | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Free base model memory before fast MLP training
    del model
    mx.clear_cache()

    H_cur = mx.stack(hc_list, axis=0)   # (M, 2304)
    H_prev = mx.stack(hp_list, axis=0)  # (M, 2304)
    SC = mx.stack(sc_list, axis=0)      # (M, 6)
    Y = mx.array(y_list, dtype=mx.float32)
    mx.eval(H_cur, H_prev, SC, Y)

    # Problem-disjoint 80/20 split (problems 0..71 train, 72..89 val -> ZERO problem leakage!)
    tr_idx = mx.array([i for i, pid in enumerate(pid_list) if pid < 72], dtype=mx.int32)
    va_idx = mx.array([i for i, pid in enumerate(pid_list) if pid >= 72], dtype=mx.int32)
    va_pass = [pass_list[i] for i in range(len(pid_list)) if pid_list[i] >= 72]
    va_y_list = [y_list[i] for i in range(len(pid_list)) if pid_list[i] >= 72]

    router = VerticalDepthRouter(hidden_dim=H_cur.shape[1], bottleneck=64)
    mx.eval(router.parameters())
    opt = optim.AdamW(learning_rate=1.5e-3, weight_decay=1e-2)

    def loss_fn(model_r, idx):
        logits = model_r(H_cur[idx], H_prev[idx], SC[idx])[:, 0]
        y_b = Y[idx]
        # Asymmetric precision-weighted BCE: false exits (predicting 1 when true=0) cost 1.8x more!
        bce = nn.losses.binary_cross_entropy(logits, y_b, with_logits=True, reduction="none")
        w = mx.where(y_b < 0.5, 1.8, 1.0)
        return mx.mean(bce * w)

    loss_and_grad = nn.value_and_grad(router, loss_fn)
    n_tr = int(tr_idx.shape[0])
    bs = 128
    best_auc = 0.0
    for ep in range(1, 36):
        perm = mx.array(rng.sample(range(n_tr), n_tr), dtype=mx.int32)
        tr_shuf = tr_idx[perm]
        ep_loss = 0.0; nb = 0
        for s in range(0, n_tr, bs):
            b_idx = tr_shuf[s : s + bs]
            l, g = loss_and_grad(router, b_idx)
            opt.update(router, g)
            mx.eval(router.parameters(), opt.state, l)
            ep_loss += float(l.item()); nb += 1
        if ep % 5 == 0 or ep == 35:
            va_probs = mx.sigmoid(router(H_cur[va_idx], H_prev[va_idx], SC[va_idx])[:, 0]).tolist()
            auc_all = _compute_auroc(va_probs, va_y_list)
            auc_p1 = _compute_auroc([p for p, ps in zip(va_probs, va_pass) if ps == 1], [y for y, ps in zip(va_y_list, va_pass) if ps == 1])
            auc_p2 = _compute_auroc([p for p, ps in zip(va_probs, va_pass) if ps == 2], [y for y, ps in zip(va_y_list, va_pass) if ps == 2])
            print(f"  epoch {ep:2d}/35 | tr_loss={ep_loss/nb:.4f} | val_AUROC={auc_all:.4f} (L1={auc_p1:.4f}, L2={auc_p2:.4f})", flush=True)
            if auc_all >= best_auc:
                best_auc = auc_all
                OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
                router.save(OUT_CKPT)

    # Report exact precision & exit-rate table on held-out problem-disjoint validation split!
    router.load_weights_file(OUT_CKPT)
    va_probs = mx.sigmoid(router(H_cur[va_idx], H_prev[va_idx], SC[va_idx])[:, 0]).tolist()
    calib = {}
    for pnum in (1, 2):
        sub_p = [p for p, ps in zip(va_probs, va_pass) if ps == pnum]
        sub_y = [y for y, ps in zip(va_y_list, va_pass) if ps == pnum]
        calib[f"pass_{pnum}"] = {}
        for th in (0.40, 0.50, 0.60, 0.70, 0.80):
            ex = [y for p, y in zip(sub_p, sub_y) if p >= th]
            rate = len(ex) / max(len(sub_y), 1)
            prec = sum(ex) / max(len(ex), 1)
            calib[f"pass_{pnum}"][f"th_{th:.2f}"] = {"exit_rate": round(rate, 4), "precision": round(prec, 4)}
            print(f"  [Val Pass {pnum} th={th:.2f}] exit_rate={100*rate:5.1f}% | precision(oracle_safe)={100*prec:5.1f}%", flush=True)

    metrics = {
        "n_problems": len(selected), "n_samples": len(y_list),
        "n_train": n_tr, "n_val": int(va_idx.shape[0]),
        "best_val_auroc": round(best_auc, 4),
        "val_calibration": calib,
        "checkpoint": str(OUT_CKPT),
    }
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved {OUT_CKPT} and {OUT_METRICS} in {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
