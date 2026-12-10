"""Strict, Leak-Free Grading & Sandboxed Unit-Test Execution Utilities for v4.0.0 External Benchmarks.

Supports:
  - GSM8K / AIME numeric extraction & exact matching
  - MATH-500 symbolic/LaTeX equivalence (boxed + Answer: + SymPy normalization)
  - 4-way & 10-way MCQ (ARC-Challenge, GPQA Diamond, MMLU-Pro A..J)
  - BBH exact target matching (Yes/No, True/False, valid/invalid, (A)-(F), integer)
  - HumanEval+ real sandboxed Python subprocess unit-test execution (`pass@1`)
  - Canonical normalization & n-gram deduplication fingerprints for strict 0-overlap verification
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from typing import Any


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase alphanumeric fingerprint for strict zero-overlap verification."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def char_ngrams(text: str, n: int = 32) -> set[str]:
    norm = normalize_for_dedup(text)
    if len(norm) < n:
        return {norm} if norm else set()
    # Strided 32-char shingles for fast near-duplicate detection
    return {norm[i : i + n] for i in range(0, len(norm) - n + 1, 8)}


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
        if idx < 0:
            return None
        start = idx + 6
    else:
        start = idx + 7
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def _clean_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
    # Unwrap outer $...$ or \(...\)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = s.rstrip(".").strip()
    return s


def _latex_to_sympy_expr(s: str):
    """Best-effort converter from common MATH-500 LaTeX expressions to SymPy."""
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None

    expr = _clean_math_str(s)
    if not expr or len(expr) > 120:
        return None
    # Reject multi-sentence text
    if len(expr.split()) > 8:
        return None
    # Convert \frac{a}{b} (iteratively for nested fractions)
    for _ in range(4):
        new_expr = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", expr)
        # Also handle \frac12 shorthand
        new_expr = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"((\1)/(\2))", new_expr)
        if new_expr == expr:
            break
        expr = new_expr
    # Convert \sqrt{a} -> sqrt(a), \sqrt[n]{a} -> (a)**(1/(n))
    for _ in range(4):
        new_expr = re.sub(r"\\sqrt\[([^{}]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", expr)
        new_expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", new_expr)
        new_expr = re.sub(r"\\sqrt\s*([0-9])", r"sqrt(\1)", new_expr)
        if new_expr == expr:
            break
        expr = new_expr
    expr = expr.replace("\\pi", "pi").replace("\\infty", "oo").replace("\\cdot", "*").replace("\\times", "*")
    expr = expr.replace("\\div", "/").replace("{", "(").replace("}", ")")
    expr = re.sub(r"(\d),(\d{3})", r"\1\2", expr)
    expr = expr.replace("°", "").replace("^\\circ", "").replace("\\circ", "")
    # Remove trailing units like "inches", "degrees"
    expr = re.sub(r"\s+[a-zA-Z]{3,}$", "", expr).strip()
    if "\\" in expr:
        return None
    try:
        trans = standard_transformations + (implicit_multiplication_application, convert_xor)
        return parse_expr(expr, transformations=trans, local_dict={"pi": sp.pi, "e": sp.E, "i": sp.I, "oo": sp.oo, "sqrt": sp.sqrt})
    except Exception:
        return None


def math_answers_equal(pred_raw: str | None, gold_raw: str) -> bool:
    if pred_raw is None:
        return False
    p = _clean_math_str(pred_raw)
    g = _clean_math_str(gold_raw)
    if not p or not g:
        return False
    # Exact string match ignoring whitespace
    if re.sub(r"\s+", "", p).lower() == re.sub(r"\s+", "", g).lower():
        return True
    # Try numeric float/fraction match
    p_num = re.sub(r",", "", p)
    g_num = re.sub(r",", "", g)
    try:
        fp = float(Fraction(p_num)) if "/" in p_num else float(p_num)
        fg = float(Fraction(g_num)) if "/" in g_num else float(g_num)
        if math.isfinite(fp) and math.isfinite(fg) and abs(fp - fg) <= 1e-4 * max(1.0, abs(fg)):
            return True
    except Exception:
        pass
    # Try SymPy symbolic equivalence
    try:
        import sympy as sp
        ep = _latex_to_sympy_expr(p)
        eg = _latex_to_sympy_expr(g)
        if ep is not None and eg is not None:
            diff = sp.simplify(ep - eg)
            if diff == 0:
                return True
            try:
                if abs(complex(ep.evalf()) - complex(eg.evalf())) < 1e-5:
                    return True
            except Exception:
                pass
    except Exception:
        pass
    return False


def extract_v4_answer(text: str, answer_type: str) -> str | None:
    """Clean answer extraction for gsm8k/aime, math500, mcq4, mcq10, and bbh."""
    clean = text.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "").strip()
    if not clean:
        return None

    # Strip thinking preamble if full model trace was passed
    if "<|content_text|>" in clean:
        clean = clean.split("<|content_text|>")[-1].strip()

    if answer_type == "math":
        boxed = _extract_last_boxed(clean)
        if boxed:
            return boxed
        m = list(re.finditer(r"(?:Final\s+)?Answer\s*[:=]\s*([^\n]+)", clean, flags=re.IGNORECASE))
        if m:
            cand = m[-1].group(1).strip().strip("`*")
            # Remove trailing explanation after period if clearly prose
            if ". " in cand and not re.search(r"\d\.\d", cand):
                cand = cand.split(". ")[0].strip()
            return cand
        # Fallback: last non-empty line
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        return lines[-1] if lines else None

    if answer_type in ("number", "aime"):
        boxed = _extract_last_boxed(clean)
        if boxed:
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed)
            if nums:
                return nums[-1].replace(",", "")
        m = list(re.finditer(r"(?:Final\s+)?Answer\s*[:=]\s*([^\n]+)", clean, flags=re.IGNORECASE))
        if m:
            seg = m[-1].group(1)
            nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", seg)
            if nums:
                return nums[-1].replace(",", "")
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", clean)
        return nums[-1].replace(",", "") if nums else None

    if answer_type in ("mcq4", "mcq10"):
        letters = "ABCDEFGHIJ" if answer_type == "mcq10" else "ABCD"
        pat_cls = f"[{letters}]"
        boxed = _extract_last_boxed(clean)
        if boxed:
            m = re.search(rf"\b({pat_cls})\b", boxed.upper())
            if m:
                return m.group(1)
        m = list(re.finditer(rf"(?:Final\s+)?Answer\s*[:=]\s*[\(\*\`\[\s]*({pat_cls})\b", clean, flags=re.IGNORECASE))
        if m:
            return m[-1].group(1).upper()
        # Direct short output like "B" or "(C)"
        m = re.match(rf"^[\(\*\`\[\s]*({pat_cls})\b", clean, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m = list(re.finditer(rf"\b({pat_cls})\b", clean))
        return m[-1].group(1).upper() if m else None

    if answer_type == "bbh":
        boxed = _extract_last_boxed(clean)
        if boxed:
            return boxed.strip()
        m = list(re.finditer(r"(?:Final\s+)?Answer\s*[:=]\s*([^\n]+)", clean, flags=re.IGNORECASE))
        if m:
            return m[-1].group(1).strip().strip("`*. ")
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        return lines[-1].strip("`*. ") if lines else None

    return clean


def grade_v4_item(pred_text: str, gold: str, answer_type: str) -> tuple[bool, str | None]:
    pred = extract_v4_answer(pred_text, answer_type)
    if pred is None:
        return False, None
    if answer_type == "math":
        return math_answers_equal(pred, gold), pred
    if answer_type == "aime":
        try:
            return int(float(pred)) == int(float(gold)), pred
        except Exception:
            return False, pred
    if answer_type == "number":
        try:
            return abs(float(pred) - float(gold.replace(",", ""))) <= 1e-4, pred
        except Exception:
            return False, pred
    if answer_type in ("mcq4", "mcq10"):
        return pred.upper().strip() == gold.upper().strip(), pred
    if answer_type == "bbh":
        p = pred.strip().lower().strip("() .")
        g = gold.strip().lower().strip("() .")
        if p == g:
            return True, pred
        # Handle "(A)" vs "A" or "Yes." vs "Yes"
        if len(g) == 1 and re.match(rf"^{re.escape(g)}\b", p):
            return True, pred
        if g in ("yes", "no", "true", "false", "valid", "invalid"):
            tok0 = re.split(r"[\s.,;:]+", p)[0]
            return tok0 == g, pred
        # Numeric BBH (object_counting)
        try:
            return abs(float(p) - float(g)) < 1e-4, pred
        except Exception:
            return False, pred
    return pred.strip().lower() == gold.strip().lower(), pred


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    """Extract executable Python solution for HumanEval+ / MBPP+ from model output."""
    clean = text.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
    if "<|content_text|>" in clean:
        clean = clean.split("<|content_text|>")[-1]
    # Prefer fenced ```python ... ``` or ``` ... ``` block
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick block containing def entry_point if present, else longest/last
        for b in blocks:
            if f"def {entry_point}" in b:
                return b
        code = blocks[-1]
    else:
        code = clean

    # If the completion already defines `def entry_point`, return it standalone (with imports from prompt!)
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        # Prepend import lines from prompt just in case model omitted `from typing import ...`
        imp_lines = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))]
        return "\n".join(imp_lines) + "\n\n" + code
    # Otherwise treat as function body completion appended to prompt
    lines = code.splitlines()
    # Ensure indentation if first non-empty line isn't indented
    first_ne = next((ln for ln in lines if ln.strip()), "")
    if first_ne and not first_ne.startswith((" ", "\t")):
        code = "\n".join(("    " + ln if ln.strip() else ln) for ln in lines)
    return prompt + "\n" + code


def eval_humaneval_plus_item(
    model_output: str,
    prompt: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 5.0,
) -> tuple[bool, str]:
    """Execute real HumanEval+ unit tests in an isolated subprocess (pass@1)."""
    solution = extract_python_code(model_output, prompt, entry_point)
    script = f"{solution}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
        )
        if proc.returncode == 0:
            return True, "pass"
        err = proc.stderr.decode("utf-8", errors="ignore").strip().splitlines()
        return False, (err[-1][:140] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exec_error:{type(e).__name__}"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
