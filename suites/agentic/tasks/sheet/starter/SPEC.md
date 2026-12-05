# `sheet`: a mini spreadsheet engine

Implement a Python package named `sheet` (the directory `sheet/` in this
folder): a small spreadsheet with formulas, dependency tracking, error values,
a text file format and a command-line interface. Python 3.12, standard
library only.

---

## 1. Cells and references

* The grid has columns `A`..`Z` and rows `1`..`99`. A **reference** is one
  column letter followed by a row number written without leading zeros:
  `A1`, `Z99`, `C10`. Letters are case-insensitive everywhere (`b7` is `B7`).
* Everything else (`AA1`, `A0`, `A100`, `A01`, `1A`, `A`, `""`) is not a valid
  reference. Every API method that takes a reference raises `ValueError` for
  an invalid one (leading/trailing whitespace around the reference is allowed
  and ignored by the API).
* Cells are addressed in **row-major order** when an order is needed: by row
  number first, then by column (`A1, B1, ..., Z1, A2, ...`).

## 2. Cell contents

Each cell holds a **raw** string, exactly as given to `set`. The raw string is
interpreted as follows (first matching rule wins):

1. `""`: the cell becomes empty (same as never set).
2. Starts with `=` (the very first character): a **formula** (section 3). The
   cell's value is the formula's result.
3. After removing leading/trailing whitespace, matches
   `[+-]?(digits[.digits?] | .digits)([eE][+-]?digits)?`, i.e. the regex
   `^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$`: a **number**
   (`"42"`, `" 42 "`, `"-1.5"`, `"1e3"`, `".5"`, `"5."`). `"inf"`, `"nan"`,
   `"1,000"`, `"0x10"` are *not* numbers.
4. Starts with `'`: a **string**, the raw text without that first apostrophe
   (`"'123"` is the string `"123"`; `"'"` is the empty string; the cell is
   still non-empty).
5. Anything else: a **string**, exactly the raw text (not stripped).

Raw strings containing `\n` or `\r` are rejected with `ValueError` (and the
cell is unchanged). A non-`str` raw value raises `TypeError`.

### Values

A cell's value is one of:

* `None`: empty cell,
* `float`: number (all numbers are Python floats),
* `str`: string,
* `CellError`: an error value (section 4).

### Number display format

Numbers are displayed by formatting with exactly 6 decimal places (Python
`f"{x:.6f}"`), then removing trailing zeros, then removing a trailing `.`;
the result `-0` becomes `0`. No thousands separators, no exponent notation.

| value | display |
|---|---|
| `3.0` | `3` |
| `2.5` | `2.5` |
| `1/3` | `0.333333` |
| `2/3` | `0.666667` |
| `0.1 + 0.2` | `0.3` |
| `-0.0000001` | `0` |
| `1e20` | `100000000000000000000` |

The display of a string is the string itself; of an error, its code; of an
empty cell, `""`.

## 3. Formulas

A formula is `=` followed by an expression. Whitespace is allowed between any
two tokens (also between a reference and `:` in a range).

### Tokens

* Number literals: `\d+(\.\d*)?` or `\.\d+` (no sign, no exponent: in formulas
  `1e3` is a syntax error).
* String literals: double-quoted; inside, `""` stands for one `"`
  (`="say ""hi"""` is `say "hi"`).
* Identifiers: letters optionally followed by digits (`[A-Za-z]+[0-9]*`).
  * followed by `(`: a function call (names are case-insensitive);
  * otherwise, if it has the shape letters+digits (`A1`, `AA1`, `A100`,
    `A0`): a **cell reference**. If it is not a valid reference (section 1)
    it evaluates to `#REF!`;
  * otherwise (only letters, e.g. `TRUE`, `foo`): evaluates to `#NAME?`.
* Operators and punctuation: `+ - * / & = <> < <= > >= ( ) , :`.

### Grammar and precedence (lowest to highest)

1. comparison: `=`, `<>`, `<`, `<=`, `>`, `>=` (left-associative)
2. concatenation: `&` (left-associative)
3. additive: `+`, `-` (left-associative)
4. multiplicative: `*`, `/` (left-associative)
5. unary `-` and unary `+` (may be repeated: `--3` is 3)
6. primary: number, string, reference, function call, `( expression )`

So `=1+2&3` is `"33"`, `="a"&"b"="ab"` is `1`, `=2*-3` is `-6`,
`=10-4-3` is `3`, `=8/4/2` is `1`.

A **range** `X:Y` (two references) denotes the rectangle spanned by the two
cells, in either order (`B3:A1` = `A1:B3`), and may appear **only as a whole
argument of `SUM`, `MIN`, `MAX` or `AVERAGE`**. A range anywhere else
(`=A1:A3`, `=SUM(A1:A3+1)`, `=IF(A1:A2,1,2)`) is a syntax error. If either
endpoint is an invalid reference (`A1:A100`), the range evaluates to `#REF!`.

Any syntax error makes the cell's value `#ERROR!`. Syntax errors include:
an empty formula (`=`), unbalanced parentheses, a missing operand (`=1+`),
two operands in a row (`=1 2`), an unterminated string, an unknown character,
a misplaced range (above), an empty argument (`=SUM(1,,2)`), `SUM`, `MIN`,
`MAX` or `AVERAGE` with no arguments, and `IF` with fewer than 2 or more than
3 arguments.

### Values of operands

* A reference to an empty cell yields "empty".
* **As a number** (arithmetic, unary minus/plus, IF conditions, expression
  arguments of aggregates): a number is itself; empty is `0`; a string
  (any string, even `"5"` or `""`) gives `#VALUE!`.
* **As text** (`&`): a number becomes its display string (`=1/4&"x"` is
  `"0.25x"`); a string is itself; empty is `""`. The result of `&` is always
  a string.
* If a formula's final result is "empty" (e.g. `=A9` where A9 is empty) the
  cell's value is the number `0`.

### Operators

* `+ - * /` produce numbers. Division by zero (including by an empty cell)
  gives `#DIV/0!`.
* Comparisons produce the number `1` (true) or `0` (false):
  * number vs number: numeric comparison;
  * string vs string: case-insensitive comparison (compare lower-cased
    strings), so `="abc"="ABC"` is 1 and `="a"<"B"` is 1;
  * number vs string: every number is less than every string, and they are
    never equal (`=5<"a"` is 1, `=1="1"` is 0);
  * an empty operand counts as `0` if the other side is a number, as `""` if
    the other side is a string, and two empty operands are equal.

### Functions

* `SUM(args...)`, `MIN(args...)`, `MAX(args...)`, `AVERAGE(args...)`: at least
  one argument. Each argument is either:
  * a **range** or a **single plain reference** (e.g. `A1`): the referenced
    cells' numbers are used; empty cells and string cells are ignored;
    an error value in any of these cells makes the result that error;
  * any other expression (e.g. `10`, `A1*2`, `"x"`): evaluated and used as a
    number (so a string here gives `#VALUE!`).

  `SUM` of no numbers is `0`; `MIN`/`MAX` of no numbers are `0`;
  `AVERAGE` of no numbers is `#DIV/0!`.
* `IF(cond, a)` / `IF(cond, a, b)`: `cond` is used as a number; non-zero
  means true. Only the chosen branch is evaluated, so an error in the other
  branch does not matter (`=IF(1,5,1/0)` is 5). With two arguments and a
  false condition the result is `0`. If the chosen branch is a reference to
  an empty cell, the result is "empty" (as for any reference).
* Any other function name evaluates to `#NAME?` (its arguments are not
  evaluated).

## 4. Errors

Error values are `CellError` objects with a `code` attribute; `str(err)` is
the code; two `CellError`s are equal iff their codes are equal. Codes:

| code | meaning |
|---|---|
| `#DIV/0!` | division by zero; `AVERAGE` of no numbers |
| `#REF!` | reference outside the grid (also in a range endpoint) |
| `#NAME?` | unknown function or bare identifier |
| `#VALUE!` | a string where a number is needed |
| `#ERROR!` | formula syntax error |
| `#CYCLE!` | the cell is part of a reference cycle |

**Propagation.** Errors are values that propagate: when an operation needs an
operand that is an error, the result is that error. Operands are examined left
to right and the **first** error wins (in `=A1+B1` with A1 = `#REF!` and B1 =
`#DIV/0!` the result is `#REF!`; likewise `="x"+(1/0)` is `#VALUE!` because
the left operand already fails). For aggregates the arguments are examined in
order and ranges in row-major order. Comparisons with an error operand give
the (first) error. Cells that merely depend on an erroneous cell show the
propagated error (e.g. `#CYCLE!` or `#DIV/0!`).

**Cycles.** Dependencies are determined *statically* from the formula text:
a formula depends on every valid reference it contains and every cell of every
range with valid endpoints, including references inside `IF` branches that
are not taken and inside arguments of unknown functions. A cell is *in a cycle*
if it depends on itself directly or indirectly (e.g. `A1: =A1+1`, or `A1: =B1`
/ `B1: =A1`, or `A1: =SUM(A1:A3)`). Every cell in a cycle has the value
`#CYCLE!`. Cells outside the cycle that use those cells are evaluated
normally and so usually get `#CYCLE!` by propagation (but `=IF(1,5,A1)`,
outside the cycle, is still `5`). Formulas with syntax errors have no
dependencies.

**Recalculation.** After every `set`/`clear`/`load`, all values are up to date:
changing a cell immediately changes everything that depends on it, and
breaking a cycle (changing one of its cells) makes the remaining cells compute
normal values again. Any sheet that fits in the grid must work, including a
chain of formulas through all 2,574 cells (each cell referring to the
previous one in row-major order, `B1: =A1+1`, `C1: =B1+1`, ..., `Z99: =Y99+1`),
loaded with `loads` and then edited with `set` (so evaluation must not hit
Python's recursion limit).

## 5. API

```python
from sheet import Sheet, CellError, format_number
```

* `Sheet()`: an empty sheet.
* `set(ref, raw)`: set a cell's raw contents (section 2); `raw == ""` clears it.
* `clear(ref)`: same as `set(ref, "")`.
* `raw(ref) -> str`: the raw contents exactly as set (`""` for empty).
* `get(ref)`: the current value (`None`, `float`, `str` or `CellError`).
* `display(ref) -> str`: the displayed value (section 2).
* `dependents(ref) -> list[str]`: every cell whose formula depends on `ref`,
  directly or transitively (static dependencies as defined under *Cycles*),
  as upper-case reference names in row-major order, without duplicates.
  `ref` itself is included only if it is in a cycle. `ref` may be empty.
* `dumps() -> str` / `Sheet.loads(text) -> Sheet` (classmethod): the file
  format (section 6) as a string.
* `save(path)` / `Sheet.load(path)` (classmethod): write/read the file format
  (UTF-8).
* `render() -> str`: the grid shown by `python -m sheet show` (section 7).
* `format_number(x: float) -> str`: the number display format (section 2).

## 6. File format

UTF-8 text, lines separated by `\n`.

**Writing (`dumps`/`save`):** first the line `# sheet v1`, then one line per
non-empty cell in row-major order: `REF,FIELD` where `REF` is the upper-case
reference and `FIELD` is the cell's raw contents, quoted if necessary. The
field is **quoted** if it contains a `,` or a `"` or begins or ends with a
space or tab: it is then wrapped in `"` and every `"` inside is doubled.
Otherwise it is written as is. The output ends with `\n`. An empty sheet is
just `# sheet v1\n`.

```
# sheet v1
A1,Item
B1,"Price, in USD"
A2,"say ""hi"""
B2,=SUM(B3:B5)
C2," padded "
```

**Reading (`loads`/`load`):** lines that are empty or contain only whitespace,
and lines whose first non-whitespace character is `#`, are ignored. Every other
line is `REF,FIELD`: `REF` is everything before the first `,` (surrounding
whitespace ignored; must be a valid reference, case-insensitive). If the text
after that comma starts with `"`, it is a quoted field: it runs to the closing
`"` (a doubled `""` is one `"`), and the closing quote must be the last
character of the line. Otherwise the field is the entire rest of the line
verbatim (it may contain more commas, e.g. `A1,a,b` gives the raw `a,b`).
Lines are applied in order (a later line for the same cell wins); an empty
field clears the cell. Formulas are evaluated after loading. A line without a
comma, with an invalid reference, an unterminated quoted field, or text after
the closing quote raises `ValueError`.

## 7. Command line

```
python -m sheet get FILE REF          # print display(REF) followed by a newline
python -m sheet set FILE REF RAW      # set REF to RAW, save FILE, print display(REF) + newline
python -m sheet show FILE             # print render()
```

* `set` creates FILE if it does not exist (starting from an empty sheet);
  otherwise it loads FILE, applies the change and saves it back.
* `get` of an empty cell prints just a newline.
* On success the exit status is 0.
* Errors: a FILE that does not exist or cannot be read (for `get`/`show`),
  a malformed FILE, or an invalid REF: print one line starting with `error: `
  to stderr and exit with status 1 (for an invalid REF, `set` must not create or
  change FILE). Invalid usage (unknown command, missing arguments): exit
  status 2 (argparse's default).

### `render()` / `show` format

If the sheet has no non-empty cells the output is empty (nothing printed).
Otherwise the grid covers columns `A` through the right-most column that has a
non-empty cell, and rows `1` through the lowest row that has a non-empty cell.

* Each column's width is the maximum of 1 and the lengths of the displayed
  values in that column (within the grid).
* The row-label width is the number of digits of the last row number.
* The header line is: the row-label width in spaces, then for each column
  ` | ` followed by the column letter left-aligned in the column width.
* Then one line per row: the row number right-aligned in the row-label width,
  then for each column ` | ` followed by the displayed value, **right-aligned**
  if the value is a number and **left-aligned** otherwise (strings, errors,
  empty cells).
* Trailing spaces are removed from every line; every line ends with `\n`.

Example (`B1` = `Qty`, `D2` = `=B2*C2`, `D4` = `=SUM(D2:D3)`, `E4` = `=D4/0`,
`A6` = `'007`, ...):

```
  | A      | B   | C     | D     | E
1 | Item   | Qty | Price | Total |
2 | Apples |   3 |   0.5 |   1.5 |
3 | Pears  |   2 |  1.25 |   2.5 |
4 | Sum    |     |       |     4 | #DIV/0!
5 |        |     |       |       |
6 | 007    |     |       |       |
```
