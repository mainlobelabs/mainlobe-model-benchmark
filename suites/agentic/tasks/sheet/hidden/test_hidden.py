"""Hidden test suite for the `sheet` task. Every behaviour checked here is stated in SPEC.md.

Run from the root of the work directory (the directory containing the `sheet/` package):
    python -m pytest -q _hidden
"""
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("TASK_ROOT") or os.getcwd()).resolve()
sys.path.insert(0, str(ROOT))

import sheet  # noqa: E402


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
    return subprocess.run([sys.executable, "-m", "sheet", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


def make(**cells):
    s = sheet.Sheet()
    for ref, raw in cells.items():
        s.set(ref, raw)
    return s


def ev(formula, **cells):
    """Display value of `formula` placed in Z99 of a sheet with `cells`."""
    s = make(**cells)
    s.set("Z99", formula)
    return s.display("Z99")


# ----------------------------------------------------------------------------- contents & display

def test_number_inputs_and_display():
    cases = {"5": "5", "2.50": "2.5", "1e3": "1000", "-0": "0", "+7": "7", ".5": "0.5", "5.": "5",
             "-1.25E2": "-125", "  42 ": "42", "\t3\t": "3"}
    for raw, shown in cases.items():
        s = make(A1=raw)
        assert s.display("A1") == shown, raw
        assert isinstance(s.get("A1"), float), raw
        assert s.raw("A1") == raw


def test_non_numbers_are_strings_verbatim():
    for raw in ["inf", "nan", "1,000", "0x10", "12abc", " hello ", "1e", "--5", "#DIV/0!"]:
        s = make(A1=raw)
        assert s.get("A1") == raw and isinstance(s.get("A1"), str), raw
        assert s.display("A1") == raw


def test_apostrophe_forces_string():
    s = make(A1="'123", A2="'", A3="''x", A4="=A1&A1")
    assert s.get("A1") == "123" and isinstance(s.get("A1"), str)
    assert s.raw("A1") == "'123"
    assert s.get("A2") == ""
    assert s.raw("A2") == "'"
    assert s.get("A3") == "'x"
    assert s.get("A4") == "123123"
    assert ev("=A1+1", A1="'5") == "#VALUE!"


def test_empty_and_clear():
    s = make(A1="5", B1="=A1*2")
    assert s.get("C3") is None and s.display("C3") == "" and s.raw("C3") == ""
    s.set("A1", "")
    assert s.get("A1") is None and s.raw("A1") == ""
    assert s.get("B1") == 0
    s.set("A1", "4")
    s.clear("A1")
    assert s.get("A1") is None
    assert s.get("B1") == 0


def test_references_case_insensitive_and_whitespace():
    s = sheet.Sheet()
    s.set("b7", "3")
    assert s.get("B7") == 3
    assert s.get(" b7 ") == 3
    s.set("C1", "=b7*2")
    assert s.get("c1") == 6
    assert s.raw("C1") == "=b7*2"


def test_invalid_references_raise_value_error():
    s = sheet.Sheet()
    for bad in ["AA1", "A0", "A100", "A01", "1A", "A", "", "A1B", "@1"]:
        with pytest.raises(ValueError):
            s.set(bad, "1")
        with pytest.raises(ValueError):
            s.get(bad)
        with pytest.raises(ValueError):
            s.display(bad)
    s.set("Z99", "ok")
    assert s.get("Z99") == "ok"


def test_set_rejects_line_breaks_and_non_strings():
    s = make(A1="keep")
    for bad in ["a\nb", "x\r", "=1+\n2"]:
        with pytest.raises(ValueError):
            s.set("A1", bad)
    with pytest.raises(TypeError):
        s.set("A1", 5)
    assert s.raw("A1") == "keep"


def test_format_number_rules():
    f = sheet.format_number
    assert f(3.0) == "3"
    assert f(2.5) == "2.5"
    assert f(1 / 3) == "0.333333"
    assert f(2 / 3) == "0.666667"
    assert f(0.1 + 0.2) == "0.3"
    assert f(-0.0000001) == "0"
    assert f(-0.0) == "0"
    assert f(1e20) == "100000000000000000000"
    assert f(-1234567.5) == "-1234567.5"
    assert f(0.0000005001) == "0.000001"
    assert ev("=-1/3") == "-0.333333"
    assert ev("=10000000*10000000*1000000") == "100000000000000000000"
    assert ev("=0.1+0.2") == "0.3"


# ----------------------------------------------------------------------------- formulas

def test_precedence_and_associativity():
    assert ev("=2+3*4") == "14"
    assert ev("=(2+3)*4") == "20"
    assert ev("=10-4-3") == "3"
    assert ev("=8/4/2") == "1"
    assert ev("=2*3+4*5") == "26"
    assert ev("=((1+2))*(3)") == "9"
    assert ev("=7/2") == "3.5"


def test_unary_operators():
    assert ev("=-A1", A1="4") == "-4"
    assert ev("=--3") == "3"
    assert ev("=-2*-3") == "6"
    assert ev("=2*-3") == "-6"
    assert ev("=+5") == "5"
    assert ev("=-(1+2)") == "-3"
    assert ev("=-A1", A1="x") == "#VALUE!"


def test_whitespace_and_lowercase():
    assert ev("= A1 + 1 ", A1="2") == "3"
    assert ev("=sum( a1 : a3 )", A1="1", A2="2", A3="3") == "6"
    assert ev("=Sum(A1:A2)*2", A1="1", A2="2") == "6"
    assert ev("=if( 1 , 2 , 3 )") == "2"


def test_empty_references():
    assert ev("=A9") == "0"
    s = make(B1="=A9")
    assert s.get("B1") == 0.0 and isinstance(s.get("B1"), float)
    assert ev("=A9+1") == "1"
    assert ev("=A9&\"x\"") == "x"
    assert ev("=IF(1,A9,5)") == "0"


def test_strings_in_arithmetic_are_value_errors():
    assert ev("=A1+1", A1="abc") == "#VALUE!"
    assert ev("=A1*2", A1="'5") == "#VALUE!"
    assert ev('="3"+1') == "#VALUE!"
    assert ev('=""*1') == "#VALUE!"
    assert ev("=A1/1", A1="=\"\"") == "#VALUE!"


def test_concatenation():
    assert ev('="a"&"b"') == "ab"
    assert ev('=1/4&"x"') == "0.25x"
    assert ev("=A1&B1") == ""
    assert ev('="Total: "&SUM(A1:A2)', A1="2", A2="3.5") == "Total: 5.5"
    assert ev("=1+2&3") == "33"
    assert ev("=1&2+3") == "15"
    s = make(A1="=1&2")
    assert s.get("A1") == "12" and isinstance(s.get("A1"), str)
    assert ev('="say ""hi"""') == 'say "hi"'
    assert ev('=""""') == '"'


def test_numeric_comparisons():
    assert ev("=1<2") == "1"
    assert ev("=2<=2") == "1"
    assert ev("=3<>3") == "0"
    assert ev("=3=3") == "1"
    assert ev("=1>2") == "0"
    assert ev("=2>=3") == "0"
    assert ev("=1+1=2") == "1"
    assert ev("=1<2<3") == "1"
    assert ev("=3>2>1") == "0"


def test_string_and_mixed_comparisons():
    assert ev('="abc"="ABC"') == "1"
    assert ev('="a"<"B"') == "1"
    assert ev('="b"<"A"') == "0"
    assert ev('=5<"a"') == "1"
    assert ev('="a">5') == "1"
    assert ev('=1="1"') == "0"
    assert ev('=1<>"1"') == "1"
    assert ev('="a"&"b"="ab"') == "1"
    assert ev("=A9=0") == "1"
    assert ev('=A9=""') == "1"
    assert ev("=A9=B9") == "1"
    assert ev('=A9<"a"') == "1"


def test_if_basic_and_lazy_branches():
    s = make(A1="15", B1='=IF(A1>10,"big","small")')
    assert s.get("B1") == "big"
    s.set("A1", "3")
    assert s.get("B1") == "small"
    assert ev("=IF(1,5,1/0)") == "5"
    assert ev("=IF(0,1/0,7)") == "7"
    assert ev("=IF(0,5)") == "0"
    assert ev("=IF(2-2,5)") == "0"
    assert ev("=IF(-1,5)") == "5"
    assert ev("=IF(A9,1,2)") == "2"
    assert ev("=IF(1,FOO(),2)") == "#NAME?"
    assert ev("=IF(0,FOO(),2)") == "2"


def test_if_errors():
    assert ev('=IF("yes",1,2)') == "#VALUE!"
    assert ev("=IF(1/0,1,2)") == "#DIV/0!"
    assert ev("=IF(1)") == "#ERROR!"
    assert ev("=IF(1,2,3,4)") == "#ERROR!"
    assert ev("=IF()") == "#ERROR!"
    assert ev("=IF(A1:A2,1,2)") == "#ERROR!"


def test_sum_ranges_and_mixed_arguments():
    cells = dict(A1="1", A2="2", A3="3", B1="10", B2="20", B3="30")
    assert ev("=SUM(A1:A3)", **cells) == "6"
    assert ev("=SUM(A1:A3,10,B1)", **cells) == "26"
    assert ev("=SUM(A1:B3)", **cells) == "66"
    assert ev("=SUM(B3:A1)", **cells) == "66"
    assert ev("=SUM(A3:A1)", **cells) == "6"
    assert ev("=SUM(A1*2,B1:B2)", **cells) == "32"
    assert ev("=SUM(A2:A2)", **cells) == "2"


def test_aggregates_ignore_text_and_empty_in_ranges_and_refs():
    cells = dict(A1="4", A2="text", A3="'7", A5="-2")
    assert ev("=SUM(A1:A6)", **cells) == "2"
    assert ev("=SUM(A2)", **cells) == "0"
    assert ev("=SUM(A2,A1)", **cells) == "4"
    assert ev('=SUM("x")', **cells) == "#VALUE!"
    assert ev("=SUM(A2&\"\")", **cells) == "#VALUE!"
    assert ev("=SUM(A2+0)", **cells) == "#VALUE!"
    assert ev("=SUM(C1:C9)") == "0"


def test_min_max():
    cells = dict(A1="4", A2="-3", A3="x", A4="10")
    assert ev("=MIN(A1:A4)", **cells) == "-3"
    assert ev("=MAX(A1:A4)", **cells) == "10"
    assert ev("=MAX(A1:A4,99)", **cells) == "99"
    assert ev("=MIN(A1,A2,-50)", **cells) == "-50"
    assert ev("=MIN(C1:C5)") == "0"
    assert ev("=MAX(A3)", **cells) == "0"
    assert ev("=MAX(-5,-7)") == "-5"


def test_average():
    cells = dict(A1="1", A2="2", A3="hello", A4="6")
    assert ev("=AVERAGE(A1:A4)", **cells) == "3"
    assert ev("=AVERAGE(A1:A2)", **cells) == "1.5"
    assert ev("=AVERAGE(A1:A2,9)", **cells) == "4"
    assert ev("=AVERAGE(C1:C3)") == "#DIV/0!"
    assert ev("=AVERAGE(A3)", **cells) == "#DIV/0!"
    assert ev("=AVERAGE(1,2)") == "1.5"
    assert ev("=AVERAGE(A1:A4)/3", **cells) == "1"


def test_names_and_unknown_functions():
    assert ev("=FOO(1)") == "#NAME?"
    assert ev("=TRUE") == "#NAME?"
    assert ev("=abc+1") == "#NAME?"
    assert ev("=foo(1/0)") == "#NAME?"
    assert ev("=average(2,4)") == "3"
    assert ev("=mAx(2,4)") == "4"


def test_syntax_errors():
    for f in ["=", "=1+", "=(1", "=1)", "=1 2", "=A1:A3", "=SUM()", "=MIN()", "=SUM(1,,2)", '="abc',
              "=1e3", "=2%", "=SUM(A1:A3+1)", "=A1 A2", "=*3", "=SUM(A1:)", "=1+(2*3"]:
        assert ev(f) == "#ERROR!", f


def test_div_by_zero():
    assert ev("=1/0") == "#DIV/0!"
    assert ev("=1/A9") == "#DIV/0!"
    assert ev("=5/(2-2)") == "#DIV/0!"
    assert ev("=0/5") == "0"


def test_ref_errors():
    assert ev("=AA1") == "#REF!"
    assert ev("=A100") == "#REF!"
    assert ev("=A0") == "#REF!"
    assert ev("=A01") == "#REF!"
    assert ev("=SUM(A1:A100)") == "#REF!"
    assert ev("=SUM(AA1:A3)") == "#REF!"
    s = make(A1="=ZZ5", B1="=A1+1", C1="=SUM(A1:A1)", D1='=A1&"x"')
    assert [s.display(r) for r in ["A1", "B1", "C1", "D1"]] == ["#REF!"] * 4
    assert s.get("A1") == sheet.CellError("#REF!")


def test_error_propagation_and_first_error_wins():
    s = make(A1="=1/0", B1="=A1+1", C1="=SUM(A1:B1)", D1='=A1&"x"', E1="=-A1", F1="=MAX(5,A1)",
             G1="=IF(A1,1,2)", H1="=A1>0")
    for r in ["A1", "B1", "C1", "D1", "E1", "F1", "G1", "H1"]:
        assert s.display(r) == "#DIV/0!", r
    s = make(A1="=A100", B1="=1/0")
    s.set("C1", "=A1+B1")
    s.set("C2", "=B1+A1")
    s.set("C3", '="x"+(1/0)')
    s.set("C4", "=SUM(B1,A1)")
    s.set("C5", "=SUM(A1:B1)")
    s.set("C6", "=B1&A1")
    assert [s.display(f"C{i}") for i in range(1, 7)] == ["#REF!", "#DIV/0!", "#VALUE!", "#DIV/0!", "#REF!",
                                                         "#DIV/0!"]


def test_cell_error_objects():
    s = make(A1="=1/0", A2="=FOO()", A3="=1+")
    e = s.get("A1")
    assert isinstance(e, sheet.CellError)
    assert e.code == "#DIV/0!" and str(e) == "#DIV/0!"
    assert e == sheet.CellError("#DIV/0!")
    assert e != sheet.CellError("#REF!")
    assert s.get("A2").code == "#NAME?"
    assert s.get("A3").code == "#ERROR!"
    assert s.raw("A3") == "=1+"


# ----------------------------------------------------------------------------- dependencies & cycles

def test_recalculation_chain():
    s = make(A1="1", B1="=A1+1", C1="=B1*2", D1="=SUM(A1:C1)")
    assert [s.get(r) for r in ["B1", "C1", "D1"]] == [2, 4, 7]
    s.set("A1", "10")
    assert [s.get(r) for r in ["B1", "C1", "D1"]] == [11, 22, 43]
    s.set("B1", "=A1-10")
    assert [s.get(r) for r in ["B1", "C1", "D1"]] == [0, 0, 10]
    s.set("Z1", "=E5")
    s.set("E5", "3")
    assert s.get("Z1") == 3


def test_self_and_range_cycles():
    assert ev("=Z99+1") == "#CYCLE!"
    s = make(A1="=SUM(A1:A3)", A2="5")
    assert s.display("A1") == "#CYCLE!"
    assert s.get("A1") == sheet.CellError("#CYCLE!")
    assert s.get("A2") == 5


def test_multi_cell_cycle_marks_all_members_and_dependents():
    s = make(A1="=B1", B1="=C1+1", C1="=A1*2", D1="=A1*2", E1="7", F1="=E1+1", G1="=IF(1,5,A1)")
    assert [s.display(r) for r in ["A1", "B1", "C1"]] == ["#CYCLE!"] * 3
    assert s.display("D1") == "#CYCLE!"
    assert s.get("F1") == 8
    assert s.get("G1") == 5


def test_cycle_detection_is_static():
    s = make(A1="=IF(1,5,B1)", B1="=A1")
    assert s.display("A1") == "#CYCLE!"
    assert s.display("B1") == "#CYCLE!"
    s = make(A1="=FOO(B1)", B1="=A1")
    assert s.display("A1") == "#CYCLE!"
    s = make(A1="=1+", B1="=A1")
    assert s.display("A1") == "#ERROR!" and s.display("B1") == "#ERROR!"


def test_breaking_a_cycle_restores_values():
    s = make(A1="=B1+1", B1="=A1+1", C1="=A1+B1")
    assert s.display("C1") == "#CYCLE!"
    s.set("B1", "10")
    assert [s.get(r) for r in ["A1", "B1", "C1"]] == [11, 10, 21]
    s.set("B1", "=C1")
    assert [s.display(r) for r in ["A1", "B1", "C1"]] == ["#CYCLE!"] * 3
    s.clear("C1")
    assert [s.get(r) for r in ["A1", "B1"]] == [1, 0]


def test_long_chain_through_whole_grid():
    refs = [f"{c}{r}" for r in range(1, 100) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    text = "A1,1\n" + "".join(f"{cur},={prev}+1\n" for prev, cur in zip(refs, refs[1:]))
    s = sheet.Sheet.loads(text)
    assert s.get("Z99") == len(refs)
    s.set("A1", "5")
    assert s.get("Z99") == len(refs) + 4
    s.set("A1", "=Z99")
    assert s.display("M50") == "#CYCLE!"
    s.set("A1", "0")
    assert s.get("B1") == 1


def test_dependents():
    s = make(A1="1", B2="=A1*2", A3="=B2+1", C1="=SUM(A1:A2)", D9="=A3", E1="=5", F1='=IF(0,1,A1)')
    assert s.dependents("A1") == ["C1", "F1", "B2", "A3", "D9"]
    assert s.dependents("a2") == ["C1"]
    assert s.dependents("D9") == []
    assert s.dependents("Z50") == []
    s2 = make(A1="=B1", B1="=A1", C1="=B1")
    assert s2.dependents("A1") == ["A1", "B1", "C1"]
    assert s2.dependents("C1") == []
    with pytest.raises(ValueError):
        s.dependents("A0")


# ----------------------------------------------------------------------------- file format

def test_dumps_format_order_and_quoting():
    s = sheet.Sheet()
    s.set("B2", "=SUM(b3:b5)")
    s.set("A2", 'say "hi"')
    s.set("B1", "Price, in USD")
    s.set("A1", "Item")
    s.set("C2", " padded ")
    s.set("D2", "tab\t")
    s.set("C1", "'007")
    s.set("A3", "1e3")
    s.set("Z1", "x")
    s.set("Z1", "")
    assert s.dumps() == (
        "# sheet v1\n"
        "A1,Item\n"
        "B1,\"Price, in USD\"\n"
        "C1,'007\n"
        "A2,\"say \"\"hi\"\"\"\n"
        "B2,=SUM(b3:b5)\n"
        "C2,\" padded \"\n"
        "D2,\"tab\t\"\n"
        "A3,1e3\n"
    )
    assert sheet.Sheet().dumps() == "# sheet v1\n"


def test_loads_round_trip_and_evaluation():
    s = make(A1="3", B1="=A1*2", C1='=A1&", "&B1', A2='q"uote', B2=" lead", C2="#notcomment", D2="'5")
    t = sheet.Sheet.loads(s.dumps())
    for ref in ["A1", "B1", "C1", "A2", "B2", "C2", "D2"]:
        assert t.raw(ref) == s.raw(ref), ref
        assert t.display(ref) == s.display(ref), ref
    assert t.get("B1") == 6
    assert t.get("C1") == "3, 6"
    assert t.dumps() == s.dumps()


def test_loads_lenient_rules():
    text = ("\n"
            "   # indented comment\n"
            "a1,=B1+1\n"
            "  B1 ,5\n"
            "C1,a,b,c\n"
            "D1,\"x,\"\"y\"\"\"\n"
            "E1,\n"
            "F1,first\n"
            "F1,second\n"
            "G1,=A1&\"!\"\n"
            "   \n")
    s = sheet.Sheet.loads(text)
    assert s.get("A1") == 6
    assert s.raw("C1") == "a,b,c"
    assert s.get("D1") == 'x,"y"'
    assert s.get("E1") is None
    assert s.get("F1") == "second"
    assert s.get("G1") == "6!"


def test_loads_errors():
    for bad in ["A1 5\n", "AA1,5\n", "A1,\"unterminated\n", "A1,\"closed\" extra\n", ",5\n"]:
        with pytest.raises(ValueError):
            sheet.Sheet.loads("# sheet v1\n" + bad)


def test_save_and_load_files(tmp_path):
    s = make(A1="2", A2="=A1^2", B1="=A1*21", C3="hello, there")
    p = tmp_path / "book.sheet"
    s.save(p)
    assert p.read_text(encoding="utf-8") == s.dumps()
    t = sheet.Sheet.load(p)
    assert t.get("B1") == 42
    assert t.display("A2") == "#ERROR!"
    assert t.get("C3") == "hello, there"


# ----------------------------------------------------------------------------- render & CLI

def test_render_grid():
    s = sheet.Sheet()
    for ref, raw in [("A1", "Item"), ("B1", "Qty"), ("C1", "Price"), ("D1", "Total"),
                     ("A2", "Apples"), ("B2", "3"), ("C2", "0.5"), ("D2", "=B2*C2"),
                     ("A3", "Pears"), ("B3", "2"), ("C3", "1.25"), ("D3", "=B3*C3"),
                     ("A4", "Sum"), ("D4", "=SUM(D2:D3)"), ("E4", "=D4/0"), ("A6", "'007")]:
        s.set(ref, raw)
    assert s.render() == (
        "  | A      | B   | C     | D     | E\n"
        "1 | Item   | Qty | Price | Total |\n"
        "2 | Apples |   3 |   0.5 |   1.5 |\n"
        "3 | Pears  |   2 |  1.25 |   2.5 |\n"
        "4 | Sum    |     |       |     4 | #DIV/0!\n"
        "5 |        |     |       |       |\n"
        "6 | 007    |     |       |       |\n"
    )
    assert sheet.Sheet().render() == ""


def test_render_label_width_and_alignment():
    s = make(B10="-7.5", A1="'12", C2="=1/0")
    assert s.render() == (
        "   | A  | B    | C\n"
        " 1 | 12 |      |\n"
        " 2 |    |      | #DIV/0!\n"
        + "".join(f"{r:>2} |    |      |\n" for r in range(3, 10))
        + "10 |    | -7.5 |\n"
    )


def test_cli_set_get_show(tmp_path):
    f = tmp_path / "new.sheet"
    r = run_cli("set", f, "A1", "20")
    assert (r.returncode, r.stdout) == (0, "20\n"), r.stderr
    r = run_cli("set", f, "b1", "=A1/8")
    assert (r.returncode, r.stdout) == (0, "2.5\n"), r.stderr
    assert f.read_text() == "# sheet v1\nA1,20\nB1,=A1/8\n"
    r = run_cli("get", f, "B1")
    assert (r.returncode, r.stdout) == (0, "2.5\n")
    r = run_cli("get", f, "C5")
    assert (r.returncode, r.stdout) == (0, "\n")
    r = run_cli("set", f, "A1", "=B1")
    assert (r.returncode, r.stdout) == (0, "#CYCLE!\n")
    r = run_cli("show", f)
    assert r.returncode == 0
    assert r.stdout == "  | A       | B\n1 | #CYCLE! | #CYCLE!\n"


def test_cli_errors(tmp_path):
    f = tmp_path / "s.sheet"
    r = run_cli("set", f, "AA1", "5")
    assert r.returncode == 1 and r.stderr.startswith("error: ")
    assert not f.exists()
    r = run_cli("get", tmp_path / "missing.sheet", "A1")
    assert r.returncode == 1 and r.stderr.startswith("error: ")
    r = run_cli("show", tmp_path / "missing.sheet")
    assert r.returncode == 1 and r.stderr.startswith("error: ")
    f.write_text("# sheet v1\nA1,5\n")
    r = run_cli("get", f, "A100")
    assert r.returncode == 1 and r.stderr.startswith("error: ")
    r = run_cli("set", f, "A0", "1")
    assert r.returncode == 1
    assert f.read_text() == "# sheet v1\nA1,5\n"
    bad = tmp_path / "bad.sheet"
    bad.write_text("A1 has no comma\n")
    r = run_cli("show", bad)
    assert r.returncode == 1 and r.stderr.startswith("error: ")
    assert run_cli("frobnicate", f).returncode == 2
    assert run_cli("get", f).returncode == 2
    e = tmp_path / "empty.sheet"
    e.write_text("# sheet v1\n")
    r = run_cli("show", e)
    assert (r.returncode, r.stdout) == (0, "")
