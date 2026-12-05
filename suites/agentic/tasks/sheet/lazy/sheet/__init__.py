"""A deliberately 'lazy' sheet: implements just enough to pass tests/test_basic.py.

Used only to check that the hidden suite discriminates; not a real solution.
"""
import re


class CellError:
    def __init__(self, code):
        self.code = code

    def __eq__(self, other):
        return isinstance(other, CellError) and other.code == self.code

    def __str__(self):
        return self.code


def format_number(x):
    if x == int(x):
        return str(int(x))
    return str(x)


_TOK = re.compile(r'\s*(\d+\.?\d*|"[^"]*"|[A-Za-z]+\d+|[A-Za-z]+|[-+*/&(),:])')


class _Div0(Exception):
    pass


class Sheet:
    def __init__(self):
        self.cells = {}

    def set(self, ref, raw):
        self.cells[ref.upper()] = raw

    def clear(self, ref):
        self.cells.pop(ref.upper(), None)

    def raw(self, ref):
        return self.cells.get(ref.upper(), "")

    def get(self, ref):
        raw = self.cells.get(ref.upper())
        if raw is None or raw == "":
            return None
        if raw.startswith("="):
            try:
                return self._eval(raw[1:])
            except _Div0:
                return CellError("#DIV/0!")
        try:
            return float(raw)
        except ValueError:
            return raw

    def display(self, ref):
        v = self.get(ref)
        if v is None:
            return ""
        if isinstance(v, float):
            return format_number(v)
        return str(v)

    # tiny recursive-descent evaluator
    def _eval(self, text):
        self.toks = _TOK.findall(text)
        self.i = 0
        return self._concat()

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def _concat(self):
        v = self._add()
        while self._peek() == "&":
            self.i += 1
            r = self._add()
            v = self._text(v) + self._text(r)
        return v

    def _text(self, v):
        if isinstance(v, float):
            return format_number(v)
        return "" if v is None else str(v)

    def _add(self):
        v = self._mul()
        while self._peek() in ("+", "-"):
            op = self.toks[self.i]
            self.i += 1
            r = self._mul()
            v = (v or 0) + (r or 0) if op == "+" else (v or 0) - (r or 0)
        return v

    def _mul(self):
        v = self._atom()
        while self._peek() in ("*", "/"):
            op = self.toks[self.i]
            self.i += 1
            r = self._atom()
            if op == "*":
                v = (v or 0) * (r or 0)
            else:
                if not r:
                    raise _Div0()
                v = (v or 0) / r
        return v

    def _atom(self):
        t = self.toks[self.i]
        self.i += 1
        if t == "(":
            v = self._concat()
            self.i += 1
            return v
        if t == "-":
            return -self._atom()
        if t[0].isdigit():
            return float(t)
        if t[0] == '"':
            return t[1:-1]
        if t.upper() == "SUM":
            self.i += 1  # (
            a = self.toks[self.i]
            b = self.toks[self.i + 2]
            self.i += 4  # A1 : B1 )
            total = 0.0
            for col in range(ord(a[0].upper()), ord(b[0].upper()) + 1):
                for row in range(int(a[1:]), int(b[1:]) + 1):
                    v = self.get(f"{chr(col)}{row}")
                    if isinstance(v, float):
                        total += v
            return total
        saved = (self.toks, self.i)
        v = self.get(t)
        self.toks, self.i = saved
        return v
