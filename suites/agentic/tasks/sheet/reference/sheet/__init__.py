"""Mini spreadsheet engine (reference implementation)."""
from __future__ import annotations

import re

__all__ = ["Sheet", "CellError", "format_number"]

COLS = 26
ROWS = 99
AGGREGATES = ("SUM", "MIN", "MAX", "AVERAGE")


class CellError:
    __slots__ = ("code",)

    def __init__(self, code: str):
        self.code = code

    def __eq__(self, other):
        if isinstance(other, CellError):
            return self.code == other.code
        return NotImplemented

    def __hash__(self):
        return hash(self.code)

    def __repr__(self):
        return f"CellError({self.code!r})"

    def __str__(self):
        return self.code


CYCLE = CellError("#CYCLE!")
DIV0 = CellError("#DIV/0!")
REF = CellError("#REF!")
NAME = CellError("#NAME?")
VALUE = CellError("#VALUE!")
SYNTAX = CellError("#ERROR!")

_REF_RE = re.compile(r"^([A-Za-z])([1-9][0-9]?)$")
_REFLIKE_RE = re.compile(r"^[A-Za-z]+[0-9]+$")
_NUMBER_INPUT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<num>\d+(?:\.\d*)?|\.\d+)
      | (?P<str>"(?:[^"]|"")*")
      | (?P<ident>[A-Za-z]+[0-9]*)
      | (?P<op><=|>=|<>|[-+*/&=<>(),:])
    )""",
    re.X,
)


def _key(ref: str) -> tuple[int, int]:
    if not isinstance(ref, str):
        raise ValueError(f"invalid cell reference: {ref!r}")
    m = _REF_RE.match(ref.strip())
    if not m:
        raise ValueError(f"invalid cell reference: {ref!r}")
    return ord(m.group(1).upper()) - 65, int(m.group(2))


def _name(key: tuple[int, int]) -> str:
    return f"{chr(65 + key[0])}{key[1]}"


def _order(key):
    return (key[1], key[0])


def format_number(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


# ----------------------------------------------------------------------------- parsing

class _SyntaxError(Exception):
    pass


def _tokenize(text: str) -> list[tuple[str, str]]:
    toks = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise _SyntaxError(text[pos:])
        kind = m.lastgroup
        toks.append((kind, m.group(kind)))
        pos = m.end()
    return toks


def _ref_node(ident: str):
    m = _REF_RE.match(ident)
    if m:
        return ("ref", (ord(m.group(1).upper()) - 65, int(m.group(2))))
    return ("badref",)


class _Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, value):
        kind, v = self.take()
        if kind != "op" or v != value:
            raise _SyntaxError(f"expected {value}")

    def is_op(self, *values, k=0):
        kind, v = self.peek(k)
        return kind == "op" and v in values

    def parse(self):
        node = self.comparison()
        if self.i != len(self.toks):
            raise _SyntaxError("unexpected token")
        return node

    def comparison(self):
        node = self.concat()
        while self.is_op("=", "<>", "<", "<=", ">", ">="):
            op = self.take()[1]
            node = ("cmp", op, node, self.concat())
        return node

    def concat(self):
        node = self.additive()
        while self.is_op("&"):
            self.take()
            node = ("cat", node, self.additive())
        return node

    def additive(self):
        node = self.term()
        while self.is_op("+", "-"):
            op = self.take()[1]
            node = ("arith", op, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while self.is_op("*", "/"):
            op = self.take()[1]
            node = ("arith", op, node, self.unary())
        return node

    def unary(self):
        if self.is_op("-"):
            self.take()
            return ("neg", self.unary())
        if self.is_op("+"):
            self.take()
            return ("pos", self.unary())
        return self.primary()

    def primary(self):
        kind, v = self.take()
        if kind == "num":
            return ("num", float(v))
        if kind == "str":
            return ("str", v[1:-1].replace('""', '"'))
        if kind == "ident":
            if self.is_op("("):
                return self.call(v.upper())
            if _REFLIKE_RE.match(v):
                return _ref_node(v)
            return ("name",)
        if kind == "op" and v == "(":
            node = self.comparison()
            self.expect(")")
            return node
        raise _SyntaxError("unexpected token")

    def arg(self):
        k0, v0 = self.peek()
        k2, v2 = self.peek(2)
        if (k0 == "ident" and _REFLIKE_RE.match(v0) and self.is_op(":", k=1)
                and k2 == "ident" and _REFLIKE_RE.match(v2)):
            self.i += 3
            a, b = _ref_node(v0), _ref_node(v2)
            if a[0] == "badref" or b[0] == "badref":
                return ("range", None, None)
            return ("range", a[1], b[1])
        return self.comparison()

    def call(self, name):
        self.expect("(")
        args = []
        if self.is_op(")"):
            self.take()
        else:
            while True:
                args.append(self.arg())
                if self.is_op(","):
                    self.take()
                    continue
                self.expect(")")
                break
        if name in AGGREGATES:
            if not args:
                raise _SyntaxError("no arguments")
            return ("agg", name, args)
        if name == "IF":
            if len(args) not in (2, 3) or any(a[0] == "range" for a in args):
                raise _SyntaxError("bad IF")
            return ("if", args)
        return ("unknown", args)


def _parse_formula(text: str):
    try:
        return _Parser(_tokenize(text)).parse()
    except _SyntaxError:
        return None


def _range_keys(a, b):
    c1, c2 = sorted((a[0], b[0]))
    r1, r2 = sorted((a[1], b[1]))
    return [(c, r) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)]


def _refs(node, out: set):
    kind = node[0]
    if kind == "ref":
        out.add(node[1])
    elif kind == "range":
        if node[1] is not None:
            out.update(_range_keys(node[1], node[2]))
    elif kind in ("cmp", "arith"):
        _refs(node[2], out)
        _refs(node[3], out)
    elif kind == "cat":
        _refs(node[1], out)
        _refs(node[2], out)
    elif kind in ("neg", "pos"):
        _refs(node[1], out)
    elif kind == "agg":
        for a in node[2]:
            _refs(a, out)
    elif kind in ("if", "unknown"):
        for a in node[1]:
            _refs(a, out)
    return out


# ----------------------------------------------------------------------------- evaluation

def _to_number(v):
    if isinstance(v, CellError):
        return v
    if v is None:
        return 0.0
    if isinstance(v, float):
        return v
    return VALUE


def _to_text(v):
    if isinstance(v, CellError):
        return v
    if v is None:
        return ""
    if isinstance(v, float):
        return format_number(v)
    return v


def _compare(op, a, b):
    if isinstance(a, CellError):
        return a
    if isinstance(b, CellError):
        return b
    if a is None and b is None:
        a = b = 0.0
    elif a is None:
        a = 0.0 if isinstance(b, float) else ""
    elif b is None:
        b = 0.0 if isinstance(a, float) else ""
    if isinstance(a, str) and isinstance(b, str):
        a, b = a.lower(), b.lower()
    elif isinstance(a, str) or isinstance(b, str):
        # numbers sort before strings
        a, b = (0 if isinstance(a, float) else 1), (0 if isinstance(b, float) else 1)
    result = {
        "=": a == b, "<>": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b,
    }[op]
    return 1.0 if result else 0.0


class _Evaluator:
    def __init__(self, lookup):
        self.lookup = lookup

    def eval(self, node):
        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "str":
            return node[1]
        if kind == "ref":
            return self.lookup(node[1])
        if kind == "badref":
            return REF
        if kind in ("name", "unknown"):
            return NAME
        if kind == "neg" or kind == "pos":
            x = _to_number(self.eval(node[1]))
            if isinstance(x, CellError):
                return x
            return -x if kind == "neg" else x
        if kind == "arith":
            a = self.eval(node[2])
            b = self.eval(node[3])
            x = _to_number(a)
            if isinstance(x, CellError):
                return x
            y = _to_number(b)
            if isinstance(y, CellError):
                return y
            op = node[1]
            if op == "+":
                return x + y
            if op == "-":
                return x - y
            if op == "*":
                return x * y
            if y == 0:
                return DIV0
            return x / y
        if kind == "cat":
            a = _to_text(self.eval(node[1]))
            if isinstance(a, CellError):
                return a
            b = _to_text(self.eval(node[2]))
            if isinstance(b, CellError):
                return b
            return a + b
        if kind == "cmp":
            return _compare(node[1], self.eval(node[2]), self.eval(node[3]))
        if kind == "if":
            args = node[1]
            cond = _to_number(self.eval(args[0]))
            if isinstance(cond, CellError):
                return cond
            if cond != 0:
                return self.eval(args[1])
            return self.eval(args[2]) if len(args) == 3 else 0.0
        if kind == "agg":
            return self.aggregate(node[1], node[2])
        raise AssertionError(kind)

    def aggregate(self, name, args):
        nums = []
        for a in args:
            if a[0] == "range" or a[0] == "ref":
                if a[0] == "range" and a[1] is None:
                    return REF
                keys = [a[1]] if a[0] == "ref" else _range_keys(a[1], a[2])
                for k in keys:
                    v = self.lookup(k)
                    if isinstance(v, CellError):
                        return v
                    if isinstance(v, float):
                        nums.append(v)
            else:
                x = _to_number(self.eval(a))
                if isinstance(x, CellError):
                    return x
                nums.append(x)
        if name == "SUM":
            return float(sum(nums))
        if name == "MIN":
            return min(nums) if nums else 0.0
        if name == "MAX":
            return max(nums) if nums else 0.0
        if not nums:
            return DIV0
        return sum(nums) / len(nums)


# ----------------------------------------------------------------------------- the sheet

def _cycle_nodes(graph: dict) -> set:
    """Nodes lying on a cycle (iterative Tarjan SCC)."""
    index = {}
    low = {}
    on_stack = set()
    stack = []
    result = set()
    counter = 0
    for root in graph:
        if root in index:
            continue
        work = [(root, iter(graph.get(root, ())))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in graph:
                    continue
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(graph.get(nxt, ()))))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                if len(comp) > 1 or node in graph.get(node, ()):
                    result.update(comp)
    return result


class Sheet:
    def __init__(self):
        self._raw: dict[tuple, str] = {}
        self._literal: dict[tuple, object] = {}
        self._formula: dict[tuple, object] = {}  # AST, or None for a syntax error
        self._deps: dict[tuple, set] = {}
        self._values: dict[tuple, object] = {}

    # -- editing
    def set(self, ref: str, raw: str) -> None:
        self._assign(_key(ref), raw)
        self._recalc()

    def _assign(self, key, raw: str) -> None:
        if not isinstance(raw, str):
            raise TypeError("cell contents must be a string")
        if "\n" in raw or "\r" in raw:
            raise ValueError("cell contents must not contain line breaks")
        self._raw.pop(key, None)
        self._literal.pop(key, None)
        self._formula.pop(key, None)
        self._deps.pop(key, None)
        if raw != "":
            self._raw[key] = raw
            if raw.startswith("="):
                ast = _parse_formula(raw[1:])
                self._formula[key] = ast
                self._deps[key] = _refs(ast, set()) if ast is not None else set()
            elif _NUMBER_INPUT_RE.match(raw.strip()):
                self._literal[key] = float(raw.strip())
            elif raw.startswith("'"):
                self._literal[key] = raw[1:]
            else:
                self._literal[key] = raw

    def clear(self, ref: str) -> None:
        self.set(ref, "")

    # -- reading
    def raw(self, ref: str) -> str:
        return self._raw.get(_key(ref), "")

    def get(self, ref: str):
        key = _key(ref)
        if key in self._formula:
            return self._values[key]
        return self._literal.get(key)

    def display(self, ref: str) -> str:
        return _display(self.get(ref))

    def dependents(self, ref: str) -> list[str]:
        key = _key(ref)
        reverse: dict[tuple, set] = {}
        for k, deps in self._deps.items():
            for d in deps:
                reverse.setdefault(d, set()).add(k)
        seen = set()
        todo = [key]
        while todo:
            k = todo.pop()
            for d in reverse.get(k, ()):
                if d not in seen:
                    seen.add(d)
                    todo.append(d)
        return [_name(k) for k in sorted(seen, key=_order)]

    # -- recalculation
    def _lookup(self, key):
        if key in self._formula:
            return self._values[key]
        return self._literal.get(key)

    def _recalc(self) -> None:
        graph = {k: {d for d in deps if d in self._formula} for k, deps in self._deps.items()}
        cyc = _cycle_nodes(graph)
        self._values = {k: CYCLE for k in cyc}
        pending = {k: {d for d in graph[k] if d not in cyc} for k in graph if k not in cyc}
        reverse: dict[tuple, list] = {}
        for k, deps in pending.items():
            for d in deps:
                reverse.setdefault(d, []).append(k)
        ready = [k for k, deps in pending.items() if not deps]
        ev = _Evaluator(self._lookup)
        while ready:
            k = ready.pop()
            ast = self._formula[k]
            if ast is None:
                v = SYNTAX
            else:
                v = ev.eval(ast)
                if v is None:
                    v = 0.0
            self._values[k] = v
            for m in reverse.get(k, ()):
                pending[m].discard(k)
                if not pending[m]:
                    ready.append(m)

    # -- persistence
    def dumps(self) -> str:
        lines = ["# sheet v1"]
        for key in sorted(self._raw, key=_order):
            lines.append(f"{_name(key)},{_quote(self._raw[key])}")
        return "\n".join(lines) + "\n"

    @classmethod
    def loads(cls, text: str) -> "Sheet":
        sheet = cls()
        entries = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            ref, sep, rest = line.partition(",")
            if not sep:
                raise ValueError(f"line {lineno}: missing comma")
            try:
                key = _key(ref.strip())
            except ValueError:
                raise ValueError(f"line {lineno}: invalid cell reference {ref!r}") from None
            if rest.startswith('"'):
                out = []
                i = 1
                while True:
                    if i >= len(rest):
                        raise ValueError(f"line {lineno}: unterminated quoted field")
                    ch = rest[i]
                    if ch == '"':
                        if rest[i + 1:i + 2] == '"':
                            out.append('"')
                            i += 2
                            continue
                        if i + 1 != len(rest):
                            raise ValueError(f"line {lineno}: text after closing quote")
                        break
                    out.append(ch)
                    i += 1
                raw = "".join(out)
            else:
                raw = rest
            entries.append((key, raw))
        for key, raw in entries:
            sheet._assign(key, raw)
        sheet._recalc()
        return sheet

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(self.dumps())

    @classmethod
    def load(cls, path) -> "Sheet":
        with open(path, encoding="utf-8") as f:
            return cls.loads(f.read())

    # -- rendering
    def render(self) -> str:
        keys = list(self._raw)
        if not keys:
            return ""
        max_col = max(k[0] for k in keys)
        max_row = max(k[1] for k in keys)
        label_w = len(str(max_row))
        widths = []
        for c in range(max_col + 1):
            w = 1
            for r in range(1, max_row + 1):
                w = max(w, len(_display(self._lookup((c, r)))))
            widths.append(w)
        lines = [" " * label_w + "".join(f" | {chr(65 + c):<{widths[c]}}" for c in range(max_col + 1))]
        for r in range(1, max_row + 1):
            parts = [str(r).rjust(label_w)]
            for c in range(max_col + 1):
                v = self._lookup((c, r))
                text = _display(v)
                parts.append(text.rjust(widths[c]) if isinstance(v, float) else text.ljust(widths[c]))
            lines.append(" | ".join(parts))
        return "".join(line.rstrip() + "\n" for line in lines)


def _display(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return format_number(v)
    if isinstance(v, CellError):
        return v.code
    return v


def _quote(raw: str) -> str:
    if "," in raw or '"' in raw or raw != raw.strip(" \t"):
        return '"' + raw.replace('"', '""') + '"'
    return raw
