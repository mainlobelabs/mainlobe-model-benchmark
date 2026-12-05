"""A few basic sample tests for the sheet package (not exhaustive)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sheet import Sheet  # noqa: E402


def test_numbers_and_strings():
    s = Sheet()
    s.set("A1", "42")
    s.set("A2", "hello")
    assert s.get("A1") == 42
    assert s.display("A1") == "42"
    assert s.get("A2") == "hello"
    assert s.raw("A1") == "42"


def test_arithmetic_formula():
    s = Sheet()
    s.set("A1", "2")
    s.set("B1", "3")
    s.set("C1", "=A1+B1*4")
    assert s.get("C1") == 14
    s.set("C2", "=(A1+B1)*4")
    assert s.display("C2") == "20"


def test_sum_range():
    s = Sheet()
    for i, v in enumerate(["1", "2", "3.5"], start=1):
        s.set(f"A{i}", v)
    s.set("B1", "=SUM(A1:A3)")
    assert s.display("B1") == "6.5"


def test_string_concatenation():
    s = Sheet()
    s.set("A1", "Hello")
    s.set("B1", '=A1&", world"')
    assert s.get("B1") == "Hello, world"


def test_division_by_zero():
    s = Sheet()
    s.set("A1", "=1/0")
    assert s.display("A1") == "#DIV/0!"


def test_recalculation():
    s = Sheet()
    s.set("A1", "1")
    s.set("B1", "=A1*10")
    assert s.get("B1") == 10
    s.set("A1", "5")
    assert s.get("B1") == 50
