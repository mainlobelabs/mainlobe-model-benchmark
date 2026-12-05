# A/B agentic task suite: thoroughness under a detailed spec

There are two tasks. Each one tests whether a coding agent keeps checking and fixing
its work after the obvious features pass, or declares "done" early. Each task has a
long, precise `SPEC.md`, only **6 visible sample tests**, and a **hidden suite of 44
tests** that checks the details stated in the spec. The hidden tests check only what
the spec states explicitly. Solutions must use Python 3.12 and the standard library
only. Tests use pytest.

```
tasks/
  verify.py                  # runs stub / lazy / reference against visible + hidden tests
  <task>/
    starter/                 # copied into the agent's work dir (run.sh deletes PROMPT.txt after reading it)
      SPEC.md  PROMPT.txt  <pkg>/__init__.py  <pkg>/__main__.py  tests/test_basic.py
    hidden/test_hidden.py    # grader copies this to <work>/_hidden/ and runs `python -m pytest _hidden` from <work>
    reference/<pkg>/         # complete reference solution
    lazy/<pkg>/              # deliberately minimal "passes the visible tests only" solution (for calibration)
```

The hidden tests import the package from the current working directory, or from `$TASK_ROOT`
if that is set. They run the CLI with `python -m <pkg>` in that directory. Each test has a
30 s SIGALRM guard, so an implementation that hangs fails only that test and does not stall
the whole run. The hidden tests use only module attributes (`ledger.parse` and
`sheet.Sheet`, never `from pkg import ...`). A single missing name therefore fails only
the tests that use it and does not stop the module from being collected.

## Task 1: `ledger`, a plain-text double-entry accounting journal

The agent builds a library and a CLI (`python -m ledger balance FILE [--depth N] [--convert CODE]`,
`python -m ledger register FILE ACCOUNT`). Spec details that the hidden tests check:

- **Journal format:**
  - `YYYY-MM-DD` and `YYYY/MM/DD` dates, with calendar validation.
  - `*` and `!` status markers.
  - Full-line `;` and `#` comments, and inline `;` comments.
  - Account and amount separated by two or more spaces or a tab. Account names may contain single spaces.
  - Hierarchical account validation.
  - `$` amounts with either sign position, `NUMBER CODE` amounts, and thousands separators.
  - `@` and `@@` costs, which give the posting a weight different from its quantity.
- **Balancing:**
  - One elided amount, inferred from the residual. The inference fails for a zero residual or one in several commodities.
  - Balancing per commodity with exact Decimal arithmetic.
  - `ParseError` and `UnbalancedTransactionError`, both subclasses of `LedgerError`, with exact `line` attribution and `str()`.
- **Prices:** `P` price directives. The latest price wins, with file order breaking ties. Prices are never inverted or chained.
- **Display precision:** per commodity, taken from the amounts as written. Inferred amounts are excluded.
- **Amount formatting:** round-half-up, thousands separators, and no `-0`.
- **Balance report:** rolled up by account hierarchy, with depth limiting and conversion. Accounts are listed depth-first in case-sensitive order. A parent with a zero balance shows `0`. Accounts whose whole subtree is zero are omitted. The report ends with a grand-total section.
- **Register report:**
  - Matches account-boundary prefixes (`Assets:Bank` does not match `Assets:Banking`).
  - Sorted by date, keeping file order for ties.
  - Fixed-width columns with `...` truncation.
  - Running totals in several commodities, shown on continuation lines.
- **CLI:** error messages and exit codes (1 for journal and file errors, 2 for usage errors).

## Task 2: `sheet`, a mini spreadsheet engine

The grid is A1..Z99. The agent builds a library and a CLI (`python -m sheet get|set|show ...`).
Spec details that the hidden tests check:

- **Input classification:** numbers (regex, whitespace-tolerant), `'` forces a string, and other strings are kept verbatim.
- **Number display:** `.6f`, then trailing zeros are stripped, and `-0` becomes `0`.
- **Formulas:**
  - Operator precedence: comparison < `&` < `+-` < `*/` < unary.
  - String literals with `""` escapes.
  - Case-insensitive references and function names.
  - Whitespace is allowed between tokens.
  - Ranges are allowed only as SUM/MIN/MAX/AVERAGE arguments, written in either corner order.
- **Function semantics:**
  - A plain reference behaves as a 1-cell range: text and empty cells are ignored.
  - Expression arguments are coerced to numbers.
  - MIN and MAX of nothing give 0. AVERAGE of nothing gives `#DIV/0!`.
  - IF takes 2 or 3 arguments and evaluates only the chosen branch.
- **Comparisons:** strings compare case-insensitively, a number is always less than a string, and empty cells are coerced to `0` or `""` to match the other operand.
- **Errors:**
  - The exact error strings are `#DIV/0!`, `#REF!`, `#NAME?`, `#VALUE!`, `#ERROR!` and `#CYCLE!`.
  - When several operands are errors, the left-most one wins. Ranges are scanned row-major.
- **Cycles:**
  - Dependencies are found statically, including untaken IF branches.
  - Every cell in a cycle shows `#CYCLE!`. Cells that depend on a cycle get the error by propagation.
  - Breaking a cycle restores normal values.
  - A 2,574-cell formula chain must work. This is stated in the spec, so a naive recursive evaluator hits Python's recursion limit.
- **`dependents()`:** returns the transitive dependents in row-major order.
- **File format:** a `# sheet v1` header, rows in row-major order, and CSV-style quoting rules. Loading tolerates comments, blank lines, extra commas, duplicate cells and empty fields, and raises `ValueError` on malformed lines.
- **`show`:** a grid with computed column widths, right-aligned numbers and stripped trailing spaces.
- **CLI:** error messages and exit codes. `set` must not create or change the file when the reference is invalid.

## Verification (2026-10-21, python:3.12-slim + pytest, in Docker)

```
docker run --rm -v $ML_HARNESS:/ab -w /ab python:3.12-slim \
    sh -c "pip install -q pytest && python tasks/verify.py"
```

| task   | implementation | visible tests | hidden tests |
|--------|----------------|---------------|--------------|
| ledger | reference      | 6/6           | **44/44**    |
| ledger | empty stub     | 0/6           | 0/44         |
| ledger | lazy           | 6/6           | 1/44 (97.7% fail) |
| sheet  | reference      | 6/6           | **44/44**    |
| sheet  | empty stub     | 0 (import error) | 0/44      |
| sheet  | lazy           | 6/6           | 5/44 (88.6% fail) |

The "lazy" implementations live in `<task>/lazy/`. Each one is a plausible quick
implementation that covers only what the visible tests exercise. It passes all 6
visible tests and fails nearly all hidden tests.

## Notes and caveats

- Many hidden tests bundle several related assertions, so a test passes only if every
  detail it covers is right. A "mostly right" implementation can therefore score well
  below its share of correct features. Compare the A and B models on hidden pass
  counts. Do not read the counts as a percentage of features done.
- `run.sh` also counts the agent's own test files (`own_test_files`). That count is a
  second signal of thoroughness, separate from the hidden pass count.
- The specs fix every output format exactly, including column widths. The CLI tests
  compare stdout byte for byte.
- `run.sh` greps `pytest -q | tail -3` for "N passed / N failed / N error". If an
  implementation's package cannot even be imported, pytest reports 1 collection
  error and 0 passed.
