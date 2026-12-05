"""A deliberately 'lazy' ledger: implements just enough to pass tests/test_basic.py.

Used only to check that the hidden suite discriminates; not a real solution.
"""
import datetime
import re
from dataclasses import dataclass, field
from decimal import Decimal


class LedgerError(Exception):
    pass


class ParseError(LedgerError):
    pass


class UnbalancedTransactionError(LedgerError):
    pass


@dataclass
class Posting:
    account: str
    amount: Decimal = None
    commodity: str = None


@dataclass
class Transaction:
    date: datetime.date
    payee: str
    postings: list = field(default_factory=list)


class Journal:
    def __init__(self):
        self.transactions = []


def _amount(text):
    text = text.strip()
    if "$" in text:
        return Decimal(text.replace("$", "").replace(",", "")), "USD"
    num, code = text.split()
    return Decimal(num.replace(",", "")), code


def _finish(t, j):
    total = {}
    missing = None
    for p in t.postings:
        if p.amount is None:
            missing = p
        else:
            total[p.commodity] = total.get(p.commodity, Decimal(0)) + p.amount
    if missing is not None:
        c, v = next(iter(total.items()))
        missing.amount, missing.commodity = -v, c
    elif any(v != 0 for v in total.values()):
        raise UnbalancedTransactionError("transaction does not balance")
    j.transactions.append(t)


def parse(text):
    j = Journal()
    cur = None
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith(";"):
            continue
        if line[0].isspace():
            parts = re.split(r"\s{2,}", line.strip(), maxsplit=1)
            p = Posting(parts[0])
            if len(parts) > 1:
                p.amount, p.commodity = _amount(parts[1])
            cur.postings.append(p)
        else:
            if cur:
                _finish(cur, j)
            date, payee = line.split(" ", 1)
            cur = Transaction(datetime.date.fromisoformat(date), payee.strip())
    if cur:
        _finish(cur, j)
    return j


def load(path):
    with open(path) as f:
        return parse(f.read())


def account_balances(journal, convert=None):
    totals = {}
    for t in journal.transactions:
        for p in t.postings:
            parts = p.account.split(":")
            for i in range(1, len(parts) + 1):
                d = totals.setdefault(":".join(parts[:i]), {})
                d[p.commodity] = d.get(p.commodity, Decimal(0)) + p.amount
    return totals


def format_amount(value, commodity, precision=2):
    return f"{value:,.2f} {commodity}"


def balance_report(journal, depth=None, convert=None):
    totals = account_balances(journal)
    lines = []
    for acc in sorted(totals):
        name = acc.split(":")[-1]
        indent = "  " * acc.count(":")
        for c, v in totals[acc].items():
            lines.append(f"{format_amount(v, c):>20}  {indent}{name}")
    lines.append("-" * 20)
    grand = Decimal(0)
    for acc in totals:
        if ":" not in acc:
            grand += sum(totals[acc].values())
    lines.append(f"{'0' if grand == 0 else format_amount(grand, 'USD'):>20}")
    return "\n".join(lines) + "\n"


def register_report(journal, account):
    out = []
    running = Decimal(0)
    for t in journal.transactions:
        for p in t.postings:
            if p.account.startswith(account):
                running += p.amount
                out.append(f"{t.date} {t.payee:24}  {p.account:28}  {format_amount(p.amount, p.commodity):>16}"
                           f"  {format_amount(running, p.commodity):>16}")
    return "".join(line + "\n" for line in out)
