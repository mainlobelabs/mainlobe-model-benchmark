"""mathgrade.py -- shared grading for the math sweep: last \\boxed{...} vs gold via math-verify (run with optim/.venv)."""
import re

try:
    from math_verify import parse, verify
except ImportError:  # plain python: integer-only fallback
    parse = verify = None


def last_boxed(text):
    if not text:
        return None
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def norm_int(s):
    s = re.sub(r"\\(text|mathrm)\{[^}]*\}|\^\\circ|\\circ|\\,|\s|\$", "", s or "")
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)
    return s


def correct(content, gold):
    b = last_boxed(content)
    if b is None:
        return False
    if norm_int(b) == norm_int(gold):
        return True
    if verify is None:
        return False
    try:
        g = parse("$" + gold + "$")
        p = parse("$" + b + "$")
        return bool(verify(g, p)) if g and p else False
    except Exception:
        return False
