"""Plain-text double-entry accounting journal (reference implementation)."""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

__all__ = [
    "LedgerError", "ParseError", "UnbalancedTransactionError",
    "Posting", "Transaction", "Price", "Journal",
    "parse", "load", "account_balances", "format_amount",
    "balance_report", "register_report",
]


class LedgerError(Exception):
    def __init__(self, message: str, line: int):
        super().__init__(message, line)
        self.message = message
        self.line = line

    def __str__(self) -> str:
        return f"line {self.line}: {self.message}"


class ParseError(LedgerError):
    pass


class UnbalancedTransactionError(LedgerError):
    pass


@dataclass
class Posting:
    account: str
    amount: Decimal | None
    commodity: str | None
    weight: tuple | None = None
    inferred: bool = False
    line: int = 0


@dataclass
class Transaction:
    date: _dt.date
    status: str
    payee: str
    postings: list = field(default_factory=list)
    line: int = 0


@dataclass
class Price:
    date: _dt.date
    commodity: str
    amount: Decimal
    target: str
    line: int = 0


class Journal:
    def __init__(self):
        self.transactions: list[Transaction] = []
        self.prices: list[Price] = []
        self._precision: dict[str, int] = {}

    def _note(self, commodity: str, places: int) -> None:
        if places > self._precision.get(commodity, -1):
            self._precision[commodity] = places

    def precision(self, commodity: str) -> int:
        return self._precision.get(commodity, 2)

    def price(self, commodity: str, target: str) -> Decimal | None:
        best = None
        for p in self.prices:
            if p.commodity == commodity and p.target == target:
                if best is None or p.date >= best.date:
                    best = p
        return None if best is None else best.amount


_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_DOLLAR_RE = re.compile(rf"^(-)?\$(-)?({_NUM})$")
_CODE_RE = re.compile(rf"^(-)?({_NUM})[ \t]+([A-Z]{{1,10}})$")
_DATE_RE = re.compile(r"^(\d{4})([-/])(\d{2})\2(\d{2})$")
_PRICE_RE = re.compile(r"^P\s+(\S+)\s+([A-Z]{1,10})\s+(.+)$")


def _parse_date(text: str, lineno: int) -> _dt.date:
    m = _DATE_RE.match(text)
    if not m:
        raise ParseError(f"invalid date: {text!r}", lineno)
    try:
        return _dt.date(int(m.group(1)), int(m.group(3)), int(m.group(4)))
    except ValueError:
        raise ParseError(f"invalid date: {text!r}", lineno) from None


def _parse_amount(text: str, lineno: int, journal: Journal) -> tuple[Decimal, str]:
    text = text.strip()
    m = _DOLLAR_RE.match(text)
    if m:
        if m.group(1) and m.group(2):
            raise ParseError(f"invalid amount: {text!r}", lineno)
        neg = bool(m.group(1) or m.group(2))
        num, code = m.group(3), "USD"
    else:
        m = _CODE_RE.match(text)
        if not m:
            raise ParseError(f"invalid amount: {text!r}", lineno)
        neg = bool(m.group(1))
        num, code = m.group(2), m.group(3)
    value = Decimal(num.replace(",", ""))
    if neg:
        value = -value
    exp = value.as_tuple().exponent
    journal._note(code, -exp if exp < 0 else 0)
    return value, code


def _validate_account(name: str, lineno: int) -> None:
    for seg in name.split(":"):
        if not seg or seg != seg.strip():
            raise ParseError(f"invalid account name: {name!r}", lineno)


def _parse_posting(content: str, lineno: int, journal: Journal) -> Posting:
    parts = re.split(r"\t|  ", content, maxsplit=1)
    account = parts[0].strip()
    rest = parts[1].strip() if len(parts) > 1 else ""
    _validate_account(account, lineno)
    if not rest:
        return Posting(account, None, None, None, False, lineno)
    kind = None
    if "@@" in rest:
        amt_text, cost_text = rest.split("@@", 1)
        kind = "total"
    elif "@" in rest:
        amt_text, cost_text = rest.split("@", 1)
        kind = "unit"
    else:
        amt_text, cost_text = rest, ""
    value, code = _parse_amount(amt_text, lineno, journal)
    weight = (value, code)
    if kind is not None:
        cval, ccode = _parse_amount(cost_text, lineno, journal)
        if cval < 0:
            raise ParseError("cost must not be negative", lineno)
        if kind == "unit":
            weight = (value * cval, ccode)
        else:
            weight = (cval if value >= 0 else -cval, ccode)
    return Posting(account, value, code, weight, False, lineno)


def _finish(txn: Transaction, journal: Journal) -> None:
    if len(txn.postings) < 2:
        raise ParseError("transaction must have at least two postings", txn.line)
    elided = [p for p in txn.postings if p.amount is None]
    if len(elided) > 1:
        raise ParseError("only one posting may omit its amount", txn.line)
    sums: dict[str, Decimal] = {}
    for p in txn.postings:
        if p.weight is not None:
            v, c = p.weight
            sums[c] = sums.get(c, Decimal(0)) + v
    nonzero = {c: v for c, v in sums.items() if v != 0}
    if elided:
        if len(nonzero) != 1:
            raise UnbalancedTransactionError("cannot infer the elided amount", txn.line)
        ((c, v),) = nonzero.items()
        p = elided[0]
        p.amount, p.commodity, p.weight, p.inferred = -v, c, (-v, c), True
    elif nonzero:
        detail = ", ".join(f"{v} {c}" for c, v in sorted(nonzero.items()))
        raise UnbalancedTransactionError(f"transaction does not balance (off by {detail})", txn.line)
    journal.transactions.append(txn)


def parse(text: str) -> Journal:
    journal = Journal()
    cur: Transaction | None = None
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            if cur is not None:
                _finish(cur, journal)
                cur = None
            continue
        if stripped[0] in ";#":
            continue
        content = raw.split(";", 1)[0].rstrip()
        if raw[0] in " \t":
            if cur is None:
                raise ParseError("posting outside of a transaction", lineno)
            cur.postings.append(_parse_posting(content.strip(), lineno, journal))
            continue
        if cur is not None:
            _finish(cur, journal)
            cur = None
        if content[0].isdigit():
            pieces = content.split(None, 1)
            date = _parse_date(pieces[0], lineno)
            rest = pieces[1].strip() if len(pieces) > 1 else ""
            status = ""
            if rest[:1] in ("*", "!") and (len(rest) == 1 or rest[1] in " \t"):
                status, rest = rest[0], rest[1:].strip()
            cur = Transaction(date, status, rest, [], lineno)
        elif content[0] == "P" and (len(content) == 1 or content[1] in " \t"):
            m = _PRICE_RE.match(content)
            if not m:
                raise ParseError("invalid price directive", lineno)
            date = _parse_date(m.group(1), lineno)
            value, target = _parse_amount(m.group(3), lineno, journal)
            journal.prices.append(Price(date, m.group(2), value, target, lineno))
        else:
            raise ParseError(f"unrecognized line: {stripped!r}", lineno)
    if cur is not None:
        _finish(cur, journal)
    return journal


def load(path) -> Journal:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())


def _convert(journal: Journal, bal: dict, target: str) -> dict:
    out: dict[str, Decimal] = {}
    for c, v in bal.items():
        if c != target:
            price = journal.price(c, target)
            if price is not None:
                c, v = target, v * price
        out[c] = out.get(c, Decimal(0)) + v
    return out


def account_balances(journal: Journal, convert: str | None = None) -> dict:
    totals: dict[str, dict[str, Decimal]] = {}
    for t in journal.transactions:
        for p in t.postings:
            segs = p.account.split(":")
            for i in range(1, len(segs) + 1):
                bucket = totals.setdefault(":".join(segs[:i]), {})
                bucket[p.commodity] = bucket.get(p.commodity, Decimal(0)) + p.amount
    result = {}
    for acc, bal in totals.items():
        if convert:
            bal = _convert(journal, bal, convert)
        result[acc] = {c: v for c, v in bal.items() if v != 0}
    return result


def format_amount(value: Decimal, commodity: str, precision: int) -> str:
    q = Decimal(value).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    return f"{q:,.{precision}f} {commodity}"


def _amount_lines(journal: Journal, bal: dict) -> list[str]:
    items = sorted((c, v) for c, v in bal.items() if v != 0)
    return [format_amount(v, c, journal.precision(c)) for c, v in items] or ["0"]


def balance_report(journal: Journal, depth: int | None = None, convert: str | None = None) -> str:
    bals = account_balances(journal, convert)
    accounts = sorted(bals, key=lambda a: a.split(":"))
    shown = set()
    for acc in accounts:
        d = acc.count(":") + 1
        if (depth is None or d <= depth) and bals[acc]:
            segs = acc.split(":")
            for i in range(1, len(segs) + 1):
                shown.add(":".join(segs[:i]))
    lines = []
    for acc in accounts:
        if acc not in shown:
            continue
        segs = acc.split(":")
        amounts = _amount_lines(journal, bals[acc])
        lines.append(f"{amounts[0]:>20}  {'  ' * (len(segs) - 1)}{segs[-1]}")
        lines.extend(f"{a:>20}" for a in amounts[1:])
    lines.append("-" * 20)
    total: dict[str, Decimal] = {}
    for acc in accounts:
        if ":" not in acc:
            for c, v in bals[acc].items():
                total[c] = total.get(c, Decimal(0)) + v
    lines.extend(f"{a:>20}" for a in _amount_lines(journal, total))
    return "".join(line + "\n" for line in lines)


def _fit(text: str, width: int) -> str:
    if len(text) > width:
        text = text[: width - 3] + "..."
    return text.ljust(width)


def register_report(journal: Journal, account: str) -> str:
    txns = journal.transactions
    order = sorted(range(len(txns)), key=lambda i: (txns[i].date, i))
    running: dict[str, Decimal] = {}
    lines = []
    for i in order:
        t = txns[i]
        for p in t.postings:
            if p.account == account or p.account.startswith(account + ":"):
                running[p.commodity] = running.get(p.commodity, Decimal(0)) + p.amount
                amt = format_amount(p.amount, p.commodity, journal.precision(p.commodity))
                run = _amount_lines(journal, running)
                lines.append(
                    f"{t.date.isoformat()} {_fit(t.payee, 24)}  {_fit(p.account, 28)}  {amt:>16}  {run[0]:>16}"
                )
                lines.extend(" " * 85 + f"{r:>16}" for r in run[1:])
    return "".join(line + "\n" for line in lines)
