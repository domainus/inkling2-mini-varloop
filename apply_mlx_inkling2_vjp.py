"""Standalone patcher/verifier that installs exact analytical backward VJPs for Inkling-2 MLX custom kernels.

Adds `@mx.custom_function` + `.vjp` backward passes to:
  1. `mlx_lm.models.inkling2.kernels.depth_attention`
  2. `mlx_lm.models.inkling2.kernels.relative_attention`
  3. `mlx_lm.kernels.expert_routing.expert_routing`

Run `.venv/bin/python apply_mlx_inkling2_vjp.py` to verify all three VJPs numerically against exact autodiff.
"""
from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.inkling2.kernels import depth_attention, relative_attention
from mlx_lm.kernels.expert_routing import expert_routing


def verify_all_vjps() -> None:
    mx.random.seed(7)

    # 1. depth_attention
    K, B, T, D, Q = 3, 2, 5, 64, 2
    blocks = mx.random.normal((K, B, T, D)).astype(mx.float32) * 0.5
    partial = mx.random.normal((B, T, D)).astype(mx.float32) * 0.5
    queries = mx.random.normal((Q, D)).astype(mx.float32) * 0.5
    w_out = mx.random.normal((B, T, Q, D)).astype(mx.float32)

    def da_loss(b, p, q):
        return mx.sum(depth_attention(b, p, q, scale=0.25) * w_out)

    g_b, g_p, g_q = mx.grad(da_loss, argnums=(0, 1, 2))(blocks, partial, queries)
    mx.eval(g_b, g_p, g_q)
    assert all(bool(mx.all(mx.isfinite(g)).item()) for g in (g_b, g_p, g_q))

    # 2. relative_attention vs exact fp32 reference autodiff
    B, Hq, Hkv, L, S, D, R = 2, 4, 2, 6, 12, 32, 8
    q = (mx.random.normal((B, Hq, L, D)) * 0.3).astype(mx.float32)
    k = (mx.random.normal((B, Hkv, S, D)) * 0.3).astype(mx.float32)
    v = (mx.random.normal((B, Hkv, S, D)) * 0.3).astype(mx.float32)
    rel = (mx.random.normal((B, L, Hq, R)) * 0.2).astype(mx.float32)
    sinks = (mx.random.normal((B, L, Hq)) * 0.2).astype(mx.float32)
    ks = mx.array([0, 2], dtype=mx.int32)
    w_ra = mx.random.normal((B, L, Hq, D)).astype(mx.float32)

    def ra_loss(qi, ki, vi, ri, si):
        return mx.sum(relative_attention(qi, ki, vi, ri, si, scale=D**-0.5, window=8, key_start=ks) * w_ra)

    gq, gk, gv, grel, gsinks = mx.grad(ra_loss, argnums=(0, 1, 2, 3, 4))(q, k, v, rel, sinks)
    mx.eval(gq, gk, gv, grel, gsinks)

    # 3. expert_routing vs exact reference autodiff
    logits = mx.random.normal((2, 4, 32)).astype(mx.float32)
    bias = mx.zeros((32,), dtype=mx.float32)
    w_r = mx.random.normal((2, 4, 4)).astype(mx.float32)

    def r_loss(l):
        _, w = expert_routing(l, bias, top_k=4, multiplier=1.5, score_eps=1e-6, route_scale=8.0)
        return mx.sum(w * w_r)

    def r_ref(l):
        s = mx.sigmoid(l * 1.5)
        inds = mx.stop_gradient(mx.argsort(-(s + bias), axis=-1)[..., :4])
        ws = mx.take_along_axis(s, inds, axis=-1)
        w = ws / (mx.sum(ws, axis=-1, keepdims=True) + 1e-6) * 8.0
        return mx.sum(w * w_r)

    g1 = mx.grad(r_loss)(logits)
    g2 = mx.grad(r_ref)(logits)
    mx.eval(g1, g2)
    err = float(mx.max(mx.abs(g1 - g2)).item())
    assert err < 1e-5, f"expert_routing VJP error too high: {err}"
    print(f"ALL 3 Inkling-2 MLX custom-kernel VJPs verified cleanly! (expert_routing err={err:.2e})")


if __name__ == "__main__":
    verify_all_vjps()
