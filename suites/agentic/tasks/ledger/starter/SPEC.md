# `ledger`: a plain-text double-entry accounting journal

Implement a Python package named `ledger` (the directory `ledger/` in this
folder) that parses a small plain-text accounting journal format, checks it,
and produces balance and register reports, both as a library and from the
command line. Python 3.12, standard library only.

All amounts are `decimal.Decimal`, never `float`.

---

## 1. Journal format

A journal is UTF-8 text processed line by line. Line numbers are 1-based.

### 1.1 Line kinds

Each line is exactly one of:

| Line | Meaning |
|---|---|
| empty, or only whitespace | **blank**: ends the current transaction (if any) |
| first non-whitespace character is `;` or `#` | **comment**: ignored completely; it does *not* end the current transaction, wherever it appears (including between postings, indented or not) |
| starts with a space or tab (and is not blank/comment) | **posting** belonging to the current transaction |
| starts with a digit | **transaction header** (ends any current transaction and starts a new one) |
| starts with `P` followed by a space or tab | **price directive** (ends any current transaction) |
| anything else | error: `ParseError` |

A posting line when there is no current transaction (for example the first
indented line after a blank line, or at the start of the file) is a
`ParseError` for that line.

**Inline comments.** In header, posting and price lines, a `;` and everything
after it are ignored (then trailing whitespace is ignored). So a payee cannot
contain `;`. A `#` is only special at the start of a line (see the table).

### 1.2 Transaction header

```
DATE [STATUS] PAYEE
```

* `DATE` is `YYYY-MM-DD` or `YYYY/MM/DD` (same separator both times; exactly
  4, 2 and 2 digits). It must be a real calendar date (`2023-02-29` is an
  error). An invalid date is a `ParseError` for that line.
* `DATE` is followed by whitespace (or the end of the line).
* `STATUS` is optional: a single `*` (cleared) or `!` (pending) that is followed
  by whitespace or the end of the line. It is not part of the payee.
* `PAYEE` is the rest of the line with surrounding whitespace removed (after
  removing an inline comment). It may be empty.

### 1.3 Postings

A posting line is indented by at least one space or tab:

```
    ACCOUNT[  AMOUNT[ COST]]
```

* The **account name** and the amount are separated by **two or more spaces or
  at least one tab**. The account name ends at the first tab or the first
  occurrence of two consecutive spaces. Account names may therefore contain
  single spaces (`Expenses:Dining Out`). A consequence: in
  `Expenses:Food 12 USD` (single space) the whole text is the account name and
  the amount is omitted.
* Account names are hierarchical, separated by `:` (e.g.
  `Assets:Bank:Checking`). Every segment must be non-empty and must not begin
  or end with whitespace, otherwise `ParseError` (e.g. `Assets::Bank`).
  Account names are case-sensitive.
* If nothing follows the account name, the amount is **elided** (see 1.5).

### 1.4 Amounts

An amount is one of:

* `NUMBER CODE`: a number, one or more spaces/tabs, then a commodity code of 1
  to 10 uppercase ASCII letters. An optional `-` directly precedes the number.
  Examples: `100 EUR`, `-3 AAPL`, `1,250.5 CHF`.
* `$NUMBER`: dollars; the commodity is `USD`. A single optional minus may
  appear either before or after the `$`: `-$5.00` and `$-5.00` are both
  -5.00 USD (`-$-5` is an error).

`NUMBER` is one or more digits, optionally with comma thousands separators
(groups of exactly three digits after the first group, e.g. `1,234,567`),
optionally followed by `.` and one or more digits. Commas are ignored for the
value. The value keeps the written number of decimal places
(`Decimal("12.50")`).

Anything else where an amount is expected (no commodity, e.g. `12.50`; an
unknown format) is a `ParseError`. `$` always means `USD`; output always
writes `USD`, never `$`.

**Costs.** An amount may be followed by a cost:

* `AMOUNT @ UNITPRICE`: e.g. `10 AAPL @ $150` (per-unit price)
* `AMOUNT @@ TOTALPRICE`: e.g. `10 AAPL @@ $1,500.00` (total price)

The posting's quantity is still `AMOUNT` (10 AAPL), but for balancing, its
**weight** is the cost: `quantity * unit price` for `@`, or for `@@` the total
price with the sign of the quantity. A cost amount must not be negative
(`ParseError`). Without a cost, the weight equals the amount itself. Costs
do **not** create price entries.

### 1.5 Balancing and elided amounts

When a transaction ends (at a blank line, the next header/price directive, or
end of file) it is checked:

1. It must have at least two postings, otherwise `ParseError`.
2. At most one posting may have an elided amount, otherwise `ParseError`.
3. Sum the weights of all postings that have amounts, **separately for each
   commodity**. Sums are exact decimal arithmetic.
4. If one posting's amount is elided: the residual must be non-zero in
   **exactly one** commodity; the elided posting's amount (and weight) becomes
   the negation of that residual in that commodity, and the posting is marked
   `inferred`. If the residual is non-zero in zero commodities, or in two or
   more commodities, raise `UnbalancedTransactionError`.
5. If no amount is elided: every commodity's sum must be exactly zero,
   otherwise raise `UnbalancedTransactionError`.

The `line` of an error about a transaction as a whole (rules 1, 2, 4, 5) is
the line number of its **header**. Errors about a single line (bad date,
amount, account name, unrecognised line, posting outside a transaction, bad
price directive) use that line's number.

### 1.6 Price directives

```
P DATE COMMODITY AMOUNT
```

e.g. `P 2024-03-01 EUR 1.10 USD` or `P 2024-03-01 EUR $1.10`: on that date one
unit of `COMMODITY` (1-10 uppercase letters) was worth `AMOUNT`. `DATE` uses
the same rules as in a header. Malformed directives are a `ParseError`. Price
directives may appear anywhere in the file (before or after the transactions
that use them), but not inside a transaction (a `P` line ends the current
transaction).

### 1.7 Display precision

Each commodity has a **display precision**: the largest number of decimal
places with which an amount of that commodity is *written* anywhere in the
journal: posting amounts, cost amounts (after `@`/`@@`) and price directive
amounts (the `AMOUNT`, e.g. the `USD` in `P ... EUR 1.10 USD`; the priced
commodity in a P directive does not contribute). Inferred (elided) amounts do
not count. `$1,000` has 0 places and `$45.20` has 2. A commodity that is never
written has precision 2.

---

## 2. Library API

Everything below is importable from the package: `from ledger import ...`.

### Errors

* `LedgerError(Exception)`: base class. Constructor `LedgerError(message, line)`.
  Attributes `message` (str) and `line` (int, 1-based).
  `str(err)` is exactly `"line {line}: {message}"`.
* `ParseError(LedgerError)`: malformed input.
* `UnbalancedTransactionError(LedgerError)`: a transaction that does not
  balance, or whose elided amount cannot be inferred.

### Data model

* `parse(text: str) -> Journal`, and `load(path) -> Journal` (reads the file as
  UTF-8 and parses it). Parsing stops at the first error, which is raised.
* `Journal`
  * `transactions`: list of `Transaction`, in file order.
  * `prices`: list of `Price`, in file order.
  * `precision(commodity: str) -> int`: display precision (section 1.7).
  * `price(commodity: str, target: str) -> Decimal | None`: the value of one
    unit of `commodity` in `target` according to the price directive for that
    pair with the **latest date**; if several have the same latest date, the
    one appearing **last in the file** wins. `None` if there is no directive
    for that exact pair. Prices are never inverted or chained.
* `Transaction`: attributes `date` (`datetime.date`), `status` (`"*"`, `"!"`
  or `""`), `payee` (str), `postings` (list of `Posting`, file order), `line`
  (header line number).
* `Posting`: attributes `account` (str), `amount` (`Decimal`, the quantity),
  `commodity` (str), `weight` (tuple `(Decimal, str)`: value and commodity used
  for balancing), `inferred` (bool, True only for an elided amount filled in
  by the parser), `line` (int).
* `Price`: attributes `date`, `commodity` (the priced commodity, e.g. `EUR`),
  `amount` (`Decimal`), `target` (commodity of the amount, e.g. `USD`), `line`.

### Balances

`account_balances(journal, convert=None) -> dict[str, dict[str, Decimal]]`

Maps **every account that appears in a posting and every ancestor of such an
account** (for `Assets:Bank:Checking`: `Assets`, `Assets:Bank`,
`Assets:Bank:Checking`) to its **rolled-up** balance: the sum of the posting
amounts (quantities, not weights) of that account and all its descendants,
per commodity. Commodities whose total is exactly zero are left out of the
inner dict (an account whose balance is zero in every commodity maps to `{}`).
Values are exact (unrounded).

**Conversion.** If `convert` is a commodity code `C`, each account's
per-commodity totals are converted before zero-filtering: an amount in
commodity `X != C` for which `journal.price(X, C)` is not `None` becomes
`amount * price` in `C` and is added to the `C` total; amounts in `C`, and
amounts in commodities without a direct `X -> C` price, are kept unchanged.
Prices are used regardless of transaction dates (always the latest price).

### Formatting amounts

`format_amount(value: Decimal, commodity: str, precision: int) -> str`

Round `value` to `precision` decimal places with **round-half-up** (halves go
away from zero: 0.025 -> 0.03, -0.025 -> -0.03), write it with exactly
`precision` decimal places (no decimal point when the precision is 0), a `-`
sign for negative values, and `,` thousands separators in the integer part,
followed by one space and the commodity. A value that rounds to zero never
gets a minus sign. Examples:
`format_amount(Decimal("-1234.5"), "USD", 2) == "-1,234.50 USD"`,
`format_amount(Decimal("10"), "AAPL", 0) == "10 AAPL"`,
`format_amount(Decimal("-0.001"), "USD", 2) == "0.00 USD"`.

In the reports below, "formatted" means `format_amount(v, c,
journal.precision(c))`, and an **amount list** for a balance is: one
formatted string per commodity with a non-zero value, in ascending order of
commodity code (plain string comparison), or the single string `0` if every
commodity is zero (or there are none).

### Balance report

`balance_report(journal, depth=None, convert=None) -> str`

Uses `account_balances(journal, convert)`.

* **Which accounts:** if `depth` is given, only accounts with at most `depth`
  segments are listed (deeper accounts are still included in their ancestors'
  rolled-up totals). Among those, an account is listed if its own balance is
  non-zero, or if any of its listed descendants has a non-zero balance (in
  which case the account itself may show `0`). Accounts whose whole subtree is
  zero are omitted.
* **Order:** depth-first, each account followed by its sub-accounts; siblings
  sorted by segment name using plain string comparison (case-sensitive,
  `"Z" < "a"`).
* **Account lines:** for each listed account, compute its amount list. The
  first line is the first amount right-aligned in a field of 20 characters,
  then two spaces, then two spaces per level of depth below the top
  (top-level accounts: none; `Assets:Bank`: two; `Assets:Bank:Checking`:
  four), then only the **last segment** of the account name. Each remaining
  amount in the list is on its own line, right-aligned in 20 characters with
  nothing after it.
* **Total:** then a line of exactly 20 `-` characters, then the grand total:
  the sum of all **top-level** accounts' balances (after conversion), as an
  amount list, each amount on its own line right-aligned in 20 characters.
  (Because of costs and conversion, the total is not always zero.)
* Every line ends with `\n`; there are no trailing spaces. An empty journal
  gives just the dashes line and a line with `0` right-aligned in 20
  characters.

### Register report

`register_report(journal, account) -> str`

Lists every posting whose account is `account` itself or a descendant of it
(`Assets:Bank` matches `Assets:Bank` and `Assets:Bank:Checking`, but **not**
`Assets:Banking`). Postings are listed in order of transaction date; postings
of transactions with the same date keep file order, and postings within a
transaction keep their order. A running total (per commodity, unconverted)
accumulates over the listed postings. Each posting produces one line:

```
{date} {payee:24}  {account:28}  {amount:>16}  {running:>16}
```

* `date`: `YYYY-MM-DD` (always with dashes, even if the journal used `/`).
* `payee`: left-aligned, padded with spaces to exactly 24 characters; if it
  is longer than 24 characters it is cut to its first 21 characters followed
  by `...`.
* `account`: the posting's full account name, left-aligned in 28 characters,
  cut the same way (first 25 characters + `...`) if longer than 28.
* `amount`: the posting's formatted amount (quantity, not weight),
  right-aligned in 16 characters.
* `running`: the first entry of the running total's amount list,
  right-aligned in 16 characters. If the amount list has more entries, each
  further entry is on its own extra line consisting of 85 spaces followed by
  the entry right-aligned in 16 characters.

The fields are separated as shown: one space after the date, two spaces
between the other fields. Every line ends with `\n`. If nothing matches, the
result is the empty string.

---

## 3. Command line

```
python -m ledger balance FILE [--depth N] [--convert CODE]
python -m ledger register FILE ACCOUNT
```

* `balance` writes `balance_report(journal, depth, convert)` to stdout,
  exactly (no extra blank line). `--depth` must be an integer >= 1.
* `register` writes `register_report(journal, ACCOUNT)` to stdout, exactly.
* Exit status 0 on success.
* If FILE cannot be read: print `error: cannot read FILE` (FILE as given) to
  stderr, exit status 1.
* If the journal raises a `LedgerError`: print `error: ` followed by
  `str(err)` (so `error: line N: MESSAGE`) as one line to stderr, nothing to
  stdout, exit status 1.
* Invalid command-line usage (unknown command, missing arguments, `--depth 0`,
  `--depth x`): exit status 2 (argparse's default behaviour is fine).

---

## 4. Example

`example.journal`:

```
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
```

The hotel posting's weight is 112.00 USD, so the elided checking amount is
-112.00 USD. The EUR display precision is 0 (`100 EUR`); USD's is 2.

`python -m ledger balance example.journal`:

```
          842.80 USD  Assets
          842.80 USD    Bank
          842.80 USD      Checking
       -1,000.00 USD  Equity
       -1,000.00 USD    Opening
             100 EUR  Expenses
           45.20 USD
           45.20 USD    Food
             100 EUR    Travel
--------------------
             100 EUR
         -112.00 USD
```

`python -m ledger balance example.journal --depth 1 --convert USD` (EUR is
converted at 1.10, the latest price):

```
          842.80 USD  Assets
       -1,000.00 USD  Equity
          155.20 USD  Expenses
--------------------
           -2.00 USD
```

`python -m ledger register example.journal Assets`:

```
2024-01-01 Opening balance           Assets:Bank:Checking              1,000.00 USD      1,000.00 USD
2024-01-05 Grocery Store             Assets:Bank:Checking                -45.20 USD        954.80 USD
2024-01-10 Hotel in Paris            Assets:Bank:Checking               -112.00 USD        842.80 USD
```
