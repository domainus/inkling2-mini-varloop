#!/usr/bin/env python3
"""Fast Apple Silicon CLI for Inkling-2-Mini-Heretic-VarLoop-Neuralese-oQ4e (M5 Max NAX).

Runs v4 Adaptive Continuous Concept-Space Neuralese:
  - Thinks silently in continuous Top-M concept superposition vectors z_k = sum p_i * embed(i)
    (zero discrete text CoT tokens emitted during thinking!)
  - Dynamically self-halts when P(<|end_message|>) >= threshold (2-6 steps on QA, 12-40 on hard math/code)
  - Supports variable loop depth L = 1..6 and configurable continuous thought budget (--max-thought-steps)

Example:
  .venv-omlx/bin/python run_neuralese_oq4e.py --prompt "If 7x + 9 = 58, what is 4x + 3?"
  .venv-omlx/bin/python run_neuralese_oq4e.py --interactive --depth 3 --max-thought-steps 48
"""
from __future__ import annotations

import argparse
import sys
import time

import mlx.core as mx
from omlx.utils.model_loading import load_text_model

DEFAULT_MODEL = "/Users/ryan/Models/Inkling-2-Mini-Heretic-VarLoop-Neuralese-oQ4e"


def set_loop_passes(model, L: int) -> None:
    model.args.text.loop_config["num_passes"] = int(L)
    model.model.args.loop_config["num_passes"] = int(L)
    model.model._schedule = tuple(model.model.args.layer_schedule())


def embed_omlx(model, ids: mx.array) -> mx.array:
    return model.model.embed_norm(model.model.embed(ids))


def solve_neuralese(
    model,
    tokenizer,
    question: str,
    *,
    max_thought_steps: int = 64,
    top_m: int = 16,
    temp: float = 0.45,
    halt_prob_thresh: float = 0.50,
    max_answer_tokens: int = 64,
) -> tuple[str, int, int, float, float]:
    eos_id = int(getattr(model.args, "eos_token_id", 200006))
    eos_set = {eos_id, 200006, 200007}

    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Solve efficiently and output the exact answer.\n\n{question}"}],
        tokenize=False,
        add_generation_prompt=True,
    ) + "<|content_thinking|>"
    p_ids = tokenizer.encode(p, add_special_tokens=False)
    b_ids = tokenizer.encode("<|end_message|><|message_model|><|content_text|>Answer: ", add_special_tokens=False)

    t0 = time.perf_counter()
    cache = model.make_cache()
    h_cur = model.model(None, cache=cache, input_embeddings=embed_omlx(model, mx.array([p_ids], dtype=mx.int32)), capture={})[:, -1:, :]
    mx.eval(h_cur)

    t_n0 = time.perf_counter()
    n_lat = 0
    for _ in range(max_thought_steps):
        logits = model.logits_from_hidden(h_cur).astype(mx.float32)
        top_idx = mx.argpartition(-logits, top_m, axis=-1)[..., :top_m]
        top_l = mx.take_along_axis(logits, top_idx, axis=-1)
        probs = mx.softmax(top_l / temp, axis=-1)
        eos_p = mx.sum(mx.where(top_idx == eos_id, probs, 0.0))
        top1_tok = mx.argmax(logits[0, 0])
        mx.eval(eos_p, top1_tok, top_idx, probs)
        if int(top1_tok.item()) in eos_set or float(eos_p.item()) >= halt_prob_thresh:
            break
        embs = embed_omlx(model, top_idx.reshape(1, top_m)).reshape(1, 1, top_m, -1).astype(mx.float32)
        z_k = mx.sum(probs[..., None] * embs, axis=-2).astype(h_cur.dtype)
        h_cur = model.model(None, cache=cache, input_embeddings=z_k, capture={})
        n_lat += 1
    mx.eval(h_cur)
    neuralese_sec = time.perf_counter() - t_n0

    h_b = model.model(None, cache=cache, input_embeddings=embed_omlx(model, mx.array([b_ids], dtype=mx.int32)), capture={})
    logits = model.logits_from_hidden(h_b[:, -1:, :])
    tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(tok)
    gen = [int(tok.item())]
    if gen[-1] not in eos_set:
        for _ in range(max_answer_tokens - 1):
            h_d = model.model(None, cache=cache, input_embeddings=embed_omlx(model, tok), capture={})
            logits = model.logits_from_hidden(h_d[:, -1:, :])
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            mx.eval(tok)
            v = int(tok.item())
            gen.append(v)
            if v in eos_set:
                break

    total_sec = time.perf_counter() - t0
    del cache
    mx.clear_cache()
    ans = tokenizer.decode(gen, skip_special_tokens=True).strip()
    return ans, n_lat, len(gen), total_sec, neuralese_sec


def main() -> None:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini VarLoop-Neuralese-oQ4e CLI")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="A warehouse starts with 38 boxes. Step 1: multiplied by 2. Step 2: 28 more arrive. Step 3: 5 crates of 7 each are added. How many boxes at the end?")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--depth", type=int, default=3, choices=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--max-thought-steps", type=int, default=64)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.45)
    ap.add_argument("--max-answer-tokens", type=int, default=64)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, tok = load_text_model(args.model)
    set_loop_passes(model, args.depth)
    mx.eval(model.parameters())
    print(f"[Neuralese-oQ4e] Loaded in {time.perf_counter()-t0:.2f}s | L={args.depth} | top_m={args.top_m} | temp={args.temp}", file=sys.stderr)

    def run_one(q: str) -> None:
        ans, n_lat, n_ans, dt, ndt = solve_neuralese(
            model, tok, q,
            max_thought_steps=args.max_thought_steps,
            top_m=args.top_m,
            temp=args.temp,
            max_answer_tokens=args.max_answer_tokens,
        )
        print(f"Answer: {ans}")
        print(
            f"--- [neuralese={n_lat} continuous steps ({ndt*1000:.0f}ms) + {n_ans} answer tok | total={dt*1000:.0f}ms] ---",
            file=sys.stderr,
        )

    if args.interactive:
        print("Interactive Neuralese-oQ4e REPL (Ctrl-D or 'exit' to quit):", file=sys.stderr)
        while True:
            try:
                q = input("\n> ").strip()
            except EOFError:
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            run_one(q)
    else:
        run_one(args.prompt)


if __name__ == "__main__":
    main()
