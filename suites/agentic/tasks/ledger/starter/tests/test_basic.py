"""A few basic sample tests for the ledger package (not exhaustive)."""
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ledger  # noqa: E402

SIMPLE = """\
2024-01-01 Opening balance
    Assets:Checking     $500.00
    Equity:Opening      $-500.00

2024-01-03 Coffee shop
    Expenses:Coffee     $4.50
    Assets:Checking
"""


def test_parse_transactions():
    j = ledger.parse(SIMPLE)
    assert len(j.transactions) == 2
    t = j.transactions[0]
    assert t.payee == "Opening balance"
    assert str(t.date) == "2024-01-01"
    assert [p.account for p in t.postings] == ["Assets:Checking", "Equity:Opening"]
    assert t.postings[0].amount == Decimal("500.00")
    assert t.postings[0].commodity == "USD"


def test_elided_amount_is_inferred():
    j = ledger.parse(SIMPLE)
    p = j.transactions[1].postings[1]
    assert p.account == "Assets:Checking"
    assert p.amount == Decimal("-4.50")
    assert p.commodity == "USD"


def test_unbalanced_transaction_raises():
    text = "2024-01-01 Oops\n    Assets:Checking  $10\n    Expenses:Misc  $-9\n"
    with pytest.raises(ledger.UnbalancedTransactionError):
        ledger.parse(text)


def test_balance_report():
    j = ledger.parse(SIMPLE)
    expected = (
        "          495.50 USD  Assets\n"
        "          495.50 USD    Checking\n"
        "         -500.00 USD  Equity\n"
        "         -500.00 USD    Opening\n"
        "            4.50 USD  Expenses\n"
        "            4.50 USD    Coffee\n"
        "--------------------\n"
        "                   0\n"
    )
    assert ledger.balance_report(j) == expected


def test_register_report():
    j = ledger.parse(SIMPLE)
    expected = (
        "2024-01-01 Opening balance           Assets:Checking                     500.00 USD        500.00 USD\n"
        "2024-01-03 Coffee shop               Assets:Checking                      -4.50 USD        495.50 USD\n"
    )
    assert ledger.register_report(j, "Assets:Checking") == expected


def test_cli_balance(tmp_path):
    f = tmp_path / "simple.journal"
    f.write_text(SIMPLE)
    r = subprocess.run([sys.executable, "-m", "ledger", "balance", str(f)],
                       cwd=ROOT, capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr
    assert r.stdout == ledger.balance_report(ledger.parse(SIMPLE))
