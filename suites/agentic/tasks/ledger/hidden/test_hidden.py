"""Hidden test suite for the `ledger` task. Every behaviour checked here is stated in SPEC.md.

Run from the root of the work directory (the directory containing the `ledger/` package):
    python -m pytest -q _hidden
"""
import datetime
import os
import signal
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("TASK_ROOT") or os.getcwd()).resolve()
sys.path.insert(0, str(ROOT))

import ledger  # noqa: E402


@pytest.fixture(autouse=True)
def _per_test_timeout():
    def _boom(signum, frame):
        raise TimeoutError("test took longer than 30s")
    old = signal.signal(signal.SIGALRM, _boom)
    signal.alarm(30)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "ledger", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


def D(s):
    return Decimal(s)


EXAMPLE = """\
; Example journal
P 2024-01-01 EUR 1.08 USD
P 2024-03-01 EUR $1.10

2024-01-01 * Opening balance
    Assets:Bank:Checking     $1,000.00
    Equity:Opening

2024-01-05 Grocery Store   ; weekly shop
    Expenses:Food            $45.20
    Assets:Bank:Checking

2024-01-10 ! Hotel in Paris
    Expenses:Travel          100 EUR @ $1.12
    Assets:Bank:Checking
"""

EXAMPLE_BALANCE = (
    "          842.80 USD  Assets\n"
    "          842.80 USD    Bank\n"
    "          842.80 USD      Checking\n"
    "       -1,000.00 USD  Equity\n"
    "       -1,000.00 USD    Opening\n"
    "             100 EUR  Expenses\n"
    "           45.20 USD\n"
    "           45.20 USD    Food\n"
    "             100 EUR    Travel\n"
    "--------------------\n"
    "             100 EUR\n"
    "         -112.00 USD\n"
)


def txn(header, *postings):
    return header + "\n" + "".join(f"    {p}\n" for p in postings)


# ----------------------------------------------------------------------------- parsing

def test_header_fields_status_and_line_numbers():
    text = ("; comment\n\n"
            + txn("2024-02-01 * Cleared payee", "Assets:A  $1", "Assets:B  $-1") + "\n"
            + txn("2024-02-02 ! Pending payee", "Assets:A  $1", "Assets:B  $-1") + "\n"
            + txn("2024-02-03 Plain payee", "Assets:A  $1", "Assets:B  $-1"))
    j = ledger.parse(text)
    assert [t.status for t in j.transactions] == ["*", "!", ""]
    assert [t.payee for t in j.transactions] == ["Cleared payee", "Pending payee", "Plain payee"]
    assert [t.line for t in j.transactions] == [3, 7, 11]
    assert [p.line for p in j.transactions[0].postings] == [4, 5]
    assert j.transactions[0].date == datetime.date(2024, 2, 1)


def test_status_marker_empty_payee_and_slash_dates():
    j = ledger.parse(txn("2024-02-01 *Star Shop", "Assets:A  $1", "Assets:B  $-1") + "\n"
                     + txn("2024-02-02", "Assets:A  $1", "Assets:B  $-1") + "\n"
                     + txn("2024-02-03 *", "Assets:A  $1", "Assets:B  $-1"))
    assert (j.transactions[0].status, j.transactions[0].payee) == ("", "*Star Shop")
    assert (j.transactions[1].status, j.transactions[1].payee) == ("", "")
    assert (j.transactions[2].status, j.transactions[2].payee) == ("*", "")
    j = ledger.parse(txn("2024/03/09 Slashes", "Assets:A  $1", "Assets:B"))
    assert j.transactions[0].date == datetime.date(2024, 3, 9)


def test_invalid_dates_are_parse_errors():
    for bad in ["2023-02-29", "2024-13-01", "2024-1-05", "2024-01/05", "24-01-05", "2024-01-01x"]:
        text = "\n" + txn(f"{bad} Bad date", "Assets:A  $1", "Assets:B")
        with pytest.raises(ledger.ParseError) as ei:
            ledger.parse(text)
        assert ei.value.line == 2, bad


def test_dollar_amount_forms():
    j = ledger.parse(txn("2024-01-01 Dollars", "A:One  $1,234.56", "A:Two  -$1,000",
                         "A:Three  $-200.5", "A:Four  $-34.06"))
    amounts = [(p.amount, p.commodity) for p in j.transactions[0].postings]
    assert amounts == [(D("1234.56"), "USD"), (D("-1000"), "USD"), (D("-200.5"), "USD"), (D("-34.06"), "USD")]
    assert str(j.transactions[0].postings[0].amount) == "1234.56"


def test_code_amounts_with_separators_and_tabs():
    text = "2024-01-01 Codes\n\tAssets:Wallet\t1,000 EUR\n    Assets:Other  \t  -1,000 EUR\n"
    j = ledger.parse(text)
    ps = j.transactions[0].postings
    assert [(p.account, p.amount, p.commodity) for p in ps] == [
        ("Assets:Wallet", D("1000"), "EUR"), ("Assets:Other", D("-1000"), "EUR")]


def test_invalid_amounts_are_parse_errors():
    for amount in ["12.50", "12.50 usd", "$12.5.0", "1,23 EUR", "1,2345 EUR", "-$-5", "EUR 10", "$", "10 EURO_X"]:
        text = txn("2024-01-01 Bad", f"Assets:A  {amount}", "Assets:B")
        with pytest.raises(ledger.ParseError) as ei:
            ledger.parse(text)
        assert ei.value.line == 2, amount


def test_account_names_with_spaces_and_single_space_rule():
    j = ledger.parse(txn("2024-01-01 Dinner", "Expenses:Dining Out  $20", "Assets:Cash Box"))
    ps = j.transactions[0].postings
    assert ps[0].account == "Expenses:Dining Out"
    assert ps[1].account == "Assets:Cash Box"
    assert ps[1].amount == D("-20") and ps[1].inferred
    j = ledger.parse(txn("2024-01-01 Single space", "Expenses:Food 12 USD", "Assets:Cash  $-3"))
    p = j.transactions[0].postings[0]
    assert p.account == "Expenses:Food 12 USD"
    assert p.amount == D("3") and p.commodity == "USD" and p.inferred


def test_invalid_account_names():
    for account in ["Assets::Bank", ":Assets", "Assets:", "Assets: Bank"]:
        text = txn("2024-01-01 Bad account", "Assets:A  $1", f"{account}  $-1")
        with pytest.raises(ledger.ParseError) as ei:
            ledger.parse(text)
        assert ei.value.line == 3, account


def test_inferred_flag_weight_and_precision_not_counted():
    j = ledger.parse(txn("2024-01-01 X", "Expenses:A  $1.255", "Expenses:B  $2", "Assets:Cash"))
    a, b, cash = j.transactions[0].postings
    assert (a.inferred, b.inferred, cash.inferred) == (False, False, True)
    assert cash.amount == D("-3.255") and cash.commodity == "USD"
    assert cash.weight == (D("-3.255"), "USD")
    assert a.weight == (D("1.255"), "USD")
    j2 = ledger.parse(txn("2024-01-01 Y", "Expenses:A  $1", "Expenses:B  $2.5", "Assets:Cash"))
    assert j2.precision("USD") == 1


def test_two_elided_amounts_is_parse_error():
    text = "\n\n" + txn("2024-01-01 Two missing", "Expenses:A  $5", "Assets:B", "Assets:C")
    with pytest.raises(ledger.ParseError) as ei:
        ledger.parse(text)
    assert ei.value.line == 3


def test_elided_amount_cannot_be_inferred():
    multi = txn("2024-01-01 Ambiguous", "Expenses:A  $5", "Expenses:B  3 EUR", "Assets:C")
    with pytest.raises(ledger.UnbalancedTransactionError) as ei:
        ledger.parse(multi)
    assert ei.value.line == 1
    zero = "; c\n" + txn("2024-01-01 Nothing left", "Expenses:A  $5", "Expenses:B  $-5", "Assets:C")
    with pytest.raises(ledger.UnbalancedTransactionError) as ei:
        ledger.parse(zero)
    assert ei.value.line == 2


def test_elided_amount_with_other_commodity_balanced():
    j = ledger.parse(txn("2024-01-01 Mixed", "Expenses:A  5 EUR", "Expenses:B  -5 EUR", "Expenses:C  $7",
                         "Assets:Cash"))
    cash = j.transactions[0].postings[3]
    assert (cash.amount, cash.commodity) == (D("-7"), "USD")


def test_error_types_lines_and_str():
    text = ("2024-01-01 Fine\n    A:B  $1\n    A:C\n\n"
            "2024-01-02 Broken\n    A:B  $1\n    A:C  $-0.99\n")
    with pytest.raises(ledger.UnbalancedTransactionError) as ei:
        ledger.parse(text)
    err = ei.value
    assert isinstance(err, ledger.LedgerError)
    assert not isinstance(err, ledger.ParseError)
    assert err.line == 5
    assert str(err) == f"line 5: {err.message}"
    assert issubclass(ledger.ParseError, ledger.LedgerError)
    assert issubclass(ledger.UnbalancedTransactionError, ledger.LedgerError)
    e = ledger.ParseError("bad thing", 7)
    assert (e.message, e.line, str(e)) == ("bad thing", 7, "line 7: bad thing")


def test_balancing_exact_per_commodity_and_min_two_postings():
    ledger.parse(txn("2024-01-01 Exact", "A:X  $0.1", "A:Y  $0.2", "A:Z  $-0.3"))
    with pytest.raises(ledger.UnbalancedTransactionError):
        ledger.parse(txn("2024-01-01 Per commodity", "A:X  10 EUR", "A:Y  $-10"))
    with pytest.raises(ledger.ParseError) as ei:
        ledger.parse("\n" + txn("2024-01-01 Lonely", "Assets:A  $0"))
    assert ei.value.line == 2


def test_comments_everywhere():
    text = (
        "# hash comment\n"
        "; semicolon comment\n"
        "2024-01-01 Payee name ; header comment\n"
        "    ; indented comment between postings\n"
        "    Assets:A  $10 ; posting comment\n"
        "# unindented comment inside a transaction\n"
        "    Assets:B   ; elided with comment\n"
        "  # indented hash comment\n"
    )
    j = ledger.parse(text)
    assert len(j.transactions) == 1
    t = j.transactions[0]
    assert t.payee == "Payee name"
    assert [(p.account, p.amount) for p in t.postings] == [("Assets:A", D("10")), ("Assets:B", D("-10"))]


def test_transaction_boundaries():
    text = "2024-01-01 X\n    Assets:A  $1\n    Assets:B\n\n    Assets:C  $1\n"
    with pytest.raises(ledger.ParseError) as ei:
        ledger.parse(text)
    assert ei.value.line == 5
    with pytest.raises(ledger.ParseError) as ei:
        ledger.parse("    Assets:A  $1\n")
    assert ei.value.line == 1
    text = ("2024-01-01 First\n    Assets:A  $1\n    Assets:B\n"
            "P 2024-01-01 EUR $1.10\n"
            "2024-01-02 Second\n    Assets:A  $2\n    Assets:B\n"
            "2024-01-03 Third\n    Assets:A  $3\n    Assets:B\n")
    j = ledger.parse(text)
    assert [t.payee for t in j.transactions] == ["First", "Second", "Third"]
    assert [len(t.postings) for t in j.transactions] == [2, 2, 2]
    assert len(j.prices) == 1


def test_unrecognized_lines():
    for line in ["Hello world", "price 2024-01-01 EUR $1", "Payee 2024-01-01", "*2024-01-01 x"]:
        with pytest.raises(ledger.ParseError) as ei:
            ledger.parse(txn("2024-01-01 Ok", "Assets:A  $1", "Assets:B") + "\n" + line + "\n")
        assert ei.value.line == 5, line


def test_unit_cost_weight():
    j = ledger.parse(txn("2024-01-02 Buy", "Assets:Broker  10 AAPL @ $150.25", "Assets:Cash"))
    stock, cash = j.transactions[0].postings
    assert (stock.amount, stock.commodity) == (D("10"), "AAPL")
    assert stock.weight == (D("1502.50"), "USD")
    assert (cash.amount, cash.commodity) == (D("-1502.50"), "USD")
    assert j.prices == []
    j = ledger.parse(txn("2024-01-03 Sell", "Assets:Broker  -4 AAPL @ 160 USD", "Assets:Cash  $640"))
    assert j.transactions[0].postings[0].weight == (D("-640"), "USD")


def test_total_cost_weight():
    j = ledger.parse(txn("2024-01-02 Buy", "Assets:Broker  3 AAPL @@ $500.00", "Assets:Cash"))
    stock, cash = j.transactions[0].postings
    assert stock.weight == (D("500.00"), "USD")
    assert cash.amount == D("-500.00")
    j = ledger.parse(txn("2024-01-03 Sell", "Assets:Broker  -3 AAPL @@ $510", "Assets:Cash  $510"))
    assert j.transactions[0].postings[0].weight == (D("-510"), "USD")
    with pytest.raises(ledger.ParseError):
        ledger.parse(txn("2024-01-03 Neg", "Assets:Broker  3 AAPL @ $-5", "Assets:Cash"))


def test_price_directives_parsed():
    j = ledger.parse("P 2024-01-15 AAPL 185.50 USD ; close\nP 2024/02/01 EUR $1.10\n")
    p1, p2 = j.prices
    assert (p1.date, p1.commodity, p1.amount, p1.target, p1.line) == (
        datetime.date(2024, 1, 15), "AAPL", D("185.50"), "USD", 1)
    assert (p2.date, p2.commodity, p2.amount, p2.target, p2.line) == (
        datetime.date(2024, 2, 1), "EUR", D("1.10"), "USD", 2)
    for bad in ["P 2024-01-15 AAPL", "P 2024-01-32 AAPL $1", "P 2024-01-15 aapl $1", "P 2024-01-15 AAPL 5"]:
        with pytest.raises(ledger.ParseError) as ei:
            ledger.parse("\n" + bad + "\n")
        assert ei.value.line == 2


def test_price_lookup_latest_date_and_file_order_tiebreak():
    text = ("P 2024-05-01 EUR $1.20\n"
            "P 2024-01-01 EUR $1.05\n"
            "P 2024-05-01 EUR $1.25\n"
            "P 2024-03-01 EUR $1.30\n"
            "P 2024-06-01 EUR 0.9 GBP\n")
    j = ledger.parse(text)
    assert j.price("EUR", "USD") == D("1.25")
    assert j.price("EUR", "GBP") == D("0.9")
    assert j.price("USD", "EUR") is None
    assert j.price("GBP", "USD") is None


def test_display_precision_sources():
    text = ("P 2024-01-01 AAPL 185.505 USD\n"
            + txn("2024-01-01 X", "Assets:Broker  2 AAPL @ $1.5", "Assets:Cash  $-3.00") + "\n"
            + txn("2024-01-02 Y", "Assets:Gold  1.25 XAU", "Assets:Cash  -1.2500 XAU"))
    j = ledger.parse(text)
    assert j.precision("USD") == 3
    assert j.precision("AAPL") == 0
    assert j.precision("XAU") == 4
    assert j.precision("JPY") == 2


# ----------------------------------------------------------------------------- balances

def test_account_balances_rollup():
    j = ledger.parse(EXAMPLE)
    b = ledger.account_balances(j)
    assert set(b) == {"Assets", "Assets:Bank", "Assets:Bank:Checking", "Equity", "Equity:Opening",
                      "Expenses", "Expenses:Food", "Expenses:Travel"}
    assert b["Assets"] == {"USD": D("842.80")}
    assert b["Expenses"] == {"USD": D("45.20"), "EUR": D("100")}
    assert b["Expenses:Travel"] == {"EUR": D("100")}


def test_account_balances_zero_accounts_map_to_empty():
    text = (txn("2024-01-01 In", "Assets:Cash  $10", "Income:Gift") + "\n"
            + txn("2024-01-02 Out", "Expenses:Food  $10", "Assets:Cash"))
    b = ledger.account_balances(ledger.parse(text))
    assert b["Assets"] == {}
    assert b["Assets:Cash"] == {}
    assert b["Expenses:Food"] == {"USD": D("10")}


def test_account_balances_convert():
    text = ("P 2024-01-01 EUR $1.10\nP 2024-01-01 AAPL $200\nP 2024-01-01 GBP 1.2 EUR\n"
            + txn("2024-01-02 Mixed", "Assets:A  100 EUR", "Assets:B  2 AAPL", "Assets:C  5 GBP",
                  "Assets:D  $3", "Equity:E  -100 EUR", "Equity:F  -2 AAPL", "Equity:G  -5 GBP",
                  "Equity:H  $-3"))
    j = ledger.parse(text)
    b = ledger.account_balances(j, convert="USD")
    assert b["Assets:A"] == {"USD": D("110.00")}
    assert b["Assets:C"] == {"GBP": D("5")}  # GBP->EUR exists but prices are never chained
    assert b["Assets"] == {"USD": D("513.00"), "GBP": D("5")}
    assert b["Equity"] == {"USD": D("-513.00"), "GBP": D("-5")}
    b2 = ledger.account_balances(j, convert="EUR")
    assert b2["Assets:C"] == {"EUR": D("6.0")}
    assert b2["Assets:D"] == {"USD": D("3")}  # no USD->EUR price: never inverted
    text = txn("2024-01-02 Buy", "Assets:Broker  10 AAPL @ $150", "Assets:Cash")
    b = ledger.account_balances(ledger.parse(text), convert="USD")
    assert b["Assets:Broker"] == {"AAPL": D("10")}


# ----------------------------------------------------------------------------- formatting

def test_format_amount_rules():
    f = ledger.format_amount
    assert f(D("-1234.5"), "USD", 2) == "-1,234.50 USD"
    assert f(D("10"), "AAPL", 0) == "10 AAPL"
    assert f(D("1234567.891"), "EUR", 2) == "1,234,567.89 EUR"
    assert f(D("0.025"), "USD", 2) == "0.03 USD"
    assert f(D("-0.025"), "USD", 2) == "-0.03 USD"
    assert f(D("2.5"), "X", 0) == "3 X"
    assert f(D("-0.001"), "USD", 2) == "0.00 USD"
    assert f(D("-0.4"), "AAPL", 0) == "0 AAPL"
    assert f(D("999.995"), "USD", 2) == "1,000.00 USD"
    assert f(D("5"), "BTC", 4) == "5.0000 BTC"


# ----------------------------------------------------------------------------- balance report

def test_balance_report_example():
    assert ledger.balance_report(ledger.parse(EXAMPLE)) == EXAMPLE_BALANCE


def test_balance_report_depth():
    j = ledger.parse(EXAMPLE)
    assert ledger.balance_report(j, depth=2) == (
        "          842.80 USD  Assets\n"
        "          842.80 USD    Bank\n"
        "       -1,000.00 USD  Equity\n"
        "       -1,000.00 USD    Opening\n"
        "             100 EUR  Expenses\n"
        "           45.20 USD\n"
        "           45.20 USD    Food\n"
        "             100 EUR    Travel\n"
        "--------------------\n"
        "             100 EUR\n"
        "         -112.00 USD\n"
    )
    assert ledger.balance_report(j, depth=1).splitlines()[:4] == [
        "          842.80 USD  Assets",
        "       -1,000.00 USD  Equity",
        "             100 EUR  Expenses",
        "           45.20 USD",
    ]


def test_balance_report_convert_uses_latest_price():
    j = ledger.parse(EXAMPLE)
    assert ledger.balance_report(j, depth=1, convert="USD") == (
        "          842.80 USD  Assets\n"
        "       -1,000.00 USD  Equity\n"
        "          155.20 USD  Expenses\n"
        "--------------------\n"
        "           -2.00 USD\n"
    )
    full = ledger.balance_report(j, convert="USD")
    assert "          110.00 USD    Travel\n" in full


def test_balance_report_zero_parent_and_omitted_subtrees():
    text = (txn("2024-01-01 Move", "Assets:Bank  $50", "Assets:Cash  $-50") + "\n"
            + txn("2024-01-02 In and out", "Income:Gift  $-20", "Expenses:Fun  $20") + "\n"
            + txn("2024-01-03 Refund", "Expenses:Fun  $-20", "Income:Gift  $20"))
    assert ledger.balance_report(ledger.parse(text)) == (
        "                   0  Assets\n"
        f"{'50 USD':>20}    Bank\n"
        f"{'-50 USD':>20}    Cash\n"
        "--------------------\n"
        "                   0\n"
    )


def test_balance_report_depth_hides_nonzero_children_of_zero_parent():
    text = txn("2024-01-01 Move", "Assets:Bank  $50", "Assets:Cash  $-50")
    assert ledger.balance_report(ledger.parse(text), depth=1) == "--------------------\n                   0\n"


def test_balance_report_sorting_is_case_sensitive_ordinal():
    text = txn("2024-01-01 Sort", "Assets:bank  $1", "Assets:Zoo  $2", "Assets:Apple  $3",
               "Assets:Apple:Sub  $4", "Assets:Apple Pie  $5", "Liabilities")
    lines = ledger.balance_report(ledger.parse(text)).splitlines()
    names = [ln[22:] for ln in lines[:7]]
    assert names == ["Assets", "  Apple", "    Sub", "  Apple Pie", "  Zoo", "  bank", "Liabilities"]
    assert lines[1] == f"{'7 USD':>20}    Apple"  # 3 + 4 rolled up; USD precision is 0 here


def test_balance_report_uses_commodity_precision():
    text = (txn("2024-01-01 Buy", "Assets:Broker  10 AAPL @ $150", "Assets:Cash") + "\n"
            + txn("2024-01-02 Buy more", "Assets:Broker  2.5 AAPL @@ $380", "Assets:Cash"))
    assert ledger.balance_report(ledger.parse(text)) == (
        f"{'12.5 AAPL':>20}  Assets\n"
        f"{'-1,880 USD':>20}\n"
        f"{'12.5 AAPL':>20}    Broker\n"
        f"{'-1,880 USD':>20}    Cash\n"
        "--------------------\n"
        f"{'12.5 AAPL':>20}\n"
        f"{'-1,880 USD':>20}\n"
    )


def test_balance_report_conversion_rounding_half_up():
    text = ("P 2024-01-01 XYZ $0.05\n"
            + txn("2024-01-01 Tiny", "Assets:Coins  0.5 XYZ", "Equity:Open  -0.5 XYZ") + "\n"
            + txn("2024-01-02 Cash", "Assets:Cash  $1.00", "Equity:Open"))
    out = ledger.balance_report(ledger.parse(text), convert="USD")
    assert out == (
        "            1.03 USD  Assets\n"
        "            1.00 USD    Cash\n"
        "            0.03 USD    Coins\n"
        "           -1.03 USD  Equity\n"
        "           -1.03 USD    Open\n"
        "--------------------\n"
        "                   0\n"
    )
    assert ledger.balance_report(ledger.parse("; nothing\n")) == "--------------------\n                   0\n"


# ----------------------------------------------------------------------------- register report

def test_register_example_parent_account():
    j = ledger.parse(EXAMPLE)
    assert ledger.register_report(j, "Assets") == (
        "2024-01-01 Opening balance           Assets:Bank:Checking              1,000.00 USD      1,000.00 USD\n"
        "2024-01-05 Grocery Store             Assets:Bank:Checking                -45.20 USD        954.80 USD\n"
        "2024-01-10 Hotel in Paris            Assets:Bank:Checking               -112.00 USD        842.80 USD\n"
    )


def test_register_account_boundary_and_no_match():
    text = txn("2024-01-01 Two banks", "Assets:Bank  $10", "Assets:Banking  $20", "Assets:Bank:Sub  $5",
               "Equity")
    j = ledger.parse(text)
    out = ledger.register_report(j, "Assets:Bank")
    assert [ln[37:65].rstrip() for ln in out.splitlines()] == ["Assets:Bank", "Assets:Bank:Sub"]
    assert out.splitlines()[1].endswith("5 USD" + " " * 12 + "15 USD")
    assert ledger.register_report(j, "Assets:Ban") == ""
    assert ledger.register_report(j, "assets") == ""


def test_register_sorted_by_date_stable_and_slash_dates():
    text = (txn("2024/03/01 Third", "Assets:Cash  $3", "Income") + "\n"
            + txn("2024-01-01 First", "Assets:Cash  $1", "Income") + "\n"
            + txn("2024-03-01 Fourth", "Assets:Cash  $4", "Income") + "\n"
            + txn("2024-02-01 Second", "Assets:Cash  $2", "Income"))
    lines = ledger.register_report(ledger.parse(text), "Assets:Cash").splitlines()
    assert [ln[:17] for ln in lines] == ["2024-01-01 First ", "2024-02-01 Second", "2024-03-01 Third ",
                                         "2024-03-01 Fourth"]
    assert [ln[-16:] for ln in lines] == [f"{s:>16}" for s in ["1 USD", "3 USD", "6 USD", "10 USD"]]


def test_register_truncation_and_padding():
    payee = "A very long payee name that keeps going"
    account = "Expenses:Household:Kitchen:Utensils"
    text = txn(f"2024-01-01 {payee}", f"{account}  $1,234.50", "Assets:Checking Account:Main")
    j = ledger.parse(text)
    assert ledger.register_report(j, "Expenses") == (
        "2024-01-01 A very long payee nam...  Expenses:Household:Kitche...      1,234.50 USD      1,234.50 USD\n"
    )
    exact = "X" * 24
    j = ledger.parse(txn(f"2024-01-01 {exact}", "A" * 28 + "  $1", "B"))
    assert ledger.register_report(j, "A" * 28) == (
        f"2024-01-01 {exact}  {'A' * 28}  {'1 USD':>16}  {'1 USD':>16}\n")


def test_register_multi_commodity_running_total():
    text = (txn("2024-01-01 Euros", "Assets:Wallet  20 EUR", "Equity") + "\n"
            + txn("2024-01-02 Dollars", "Assets:Wallet  $5", "Equity") + "\n"
            + txn("2024-01-03 Spend euros", "Assets:Wallet  -20 EUR", "Expenses"))
    out = ledger.register_report(ledger.parse(text), "Assets")
    acct = f"{'Assets:Wallet':<28}"
    assert out == (
        f"2024-01-01 {'Euros':<24}  {acct}  {'20 EUR':>16}  {'20 EUR':>16}\n"
        f"2024-01-02 {'Dollars':<24}  {acct}  {'5 USD':>16}  {'20 EUR':>16}\n"
        + " " * 85 + f"{'5 USD':>16}\n"
        f"2024-01-03 {'Spend euros':<24}  {acct}  {'-20 EUR':>16}  {'5 USD':>16}\n"
    )
    text = txn("2024-01-01 In and out", "Assets:Cash  $5", "Assets:Cash  $-5", "Income  $1", "Expenses  $-1")
    lines = ledger.register_report(ledger.parse(text), "Assets:Cash").splitlines()
    assert lines[1] == f"2024-01-01 {'In and out':<24}  {'Assets:Cash':<28}  {'-5 USD':>16}  {'0':>16}"


# ----------------------------------------------------------------------------- CLI

def test_cli_balance_example(tmp_path):
    f = tmp_path / "example.journal"
    f.write_text(EXAMPLE)
    r = run_cli("balance", f)
    assert r.returncode == 0, r.stderr
    assert r.stdout == EXAMPLE_BALANCE


def test_cli_balance_depth_and_convert(tmp_path):
    f = tmp_path / "example.journal"
    f.write_text(EXAMPLE)
    r = run_cli("balance", f, "--depth", "1", "--convert", "USD")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ledger.balance_report(ledger.parse(EXAMPLE), depth=1, convert="USD")
    assert r.stdout.endswith("           -2.00 USD\n")
    r = run_cli("balance", f, "--convert", "EUR", "--depth", "2")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ledger.balance_report(ledger.parse(EXAMPLE), depth=2, convert="EUR")


def test_cli_register(tmp_path):
    f = tmp_path / "example.journal"
    f.write_text(EXAMPLE)
    r = run_cli("register", f, "Expenses")
    assert r.returncode == 0, r.stderr
    assert r.stdout == (
        "2024-01-05 Grocery Store             Expenses:Food                        45.20 USD         45.20 USD\n"
        "2024-01-10 Hotel in Paris            Expenses:Travel                        100 EUR           100 EUR\n"
        + " " * 85 + "       45.20 USD\n"
    )
    r = run_cli("register", f, "Liabilities")
    assert (r.returncode, r.stdout) == (0, "")


def test_cli_journal_error(tmp_path):
    f = tmp_path / "bad.journal"
    f.write_text("; header\n" + txn("2024-01-01 Broken", "Assets:A  $1", "Assets:B  $-2"))
    r = run_cli("balance", f)
    assert r.returncode == 1
    assert r.stdout == ""
    assert r.stderr.startswith("error: line 2: ")
    assert len(r.stderr.strip().splitlines()) == 1
    f.write_text("2024-01-01 Ok\n    Assets:A  $1\n    Assets:B\nnonsense\n")
    r = run_cli("register", f, "Assets")
    assert r.returncode == 1 and r.stderr.startswith("error: line 4: ")


def test_cli_missing_file_and_usage_errors(tmp_path):
    missing = tmp_path / "nope.journal"
    r = run_cli("balance", missing)
    assert r.returncode == 1
    assert r.stderr.strip() == f"error: cannot read {missing}"
    f = tmp_path / "ok.journal"
    f.write_text(EXAMPLE)
    assert run_cli("balance", f, "--depth", "0").returncode == 2
    assert run_cli("balance", f, "--depth", "x").returncode == 2
    assert run_cli("frobnicate", f).returncode == 2
    assert run_cli("register", f).returncode == 2
