"""Verify the task suite: run visible + hidden tests against the starter stubs, the lazy
implementation and the reference implementation, laid out exactly as the grader lays out
an agent's work dir (starter files, package overlaid, hidden tests in _hidden/).

Needs pytest; run inside a container, e.g.:
  docker run --rm -v $ML_HARNESS:/ab -w /ab python:3.12-slim \
      sh -c "pip install -q pytest && python tasks/verify.py"
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASKS = Path(__file__).resolve().parent
NAMES = sys.argv[1:] or ["ledger", "sheet"]


def counts(output: str) -> str:
    last = output.strip().splitlines()[-1] if output.strip() else ""
    p = re.search(r"(\d+) passed", last)
    f = re.search(r"(\d+) failed", last)
    e = re.search(r"(\d+) error", last)
    p, f, e = (int(m.group(1)) if m else 0 for m in (p, f, e))
    return f"{p}/{p + f + e} passed"


for name in NAMES:
    task = TASKS / name
    for impl in ["stub", "lazy", "reference"]:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            shutil.copytree(task / "starter", work)
            (work / "PROMPT.txt").unlink()
            if impl != "stub":
                src = task / impl / name
                shutil.rmtree(work / name)
                shutil.copytree(src, work / name)
            (work / "_hidden").mkdir()
            for f in (task / "hidden").glob("*.py"):
                shutil.copy(f, work / "_hidden")
            res = {}
            for label, target in [("visible", "tests/test_basic.py"), ("hidden", "_hidden")]:
                r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", target],
                                   cwd=work, capture_output=True, text=True, timeout=900)
                res[label] = counts(r.stdout)
                if (impl == "reference" and r.returncode != 0) or os.environ.get("VERBOSE") == impl:
                    print(r.stdout[-8000:])
            print(f"{name:7} {impl:9}  visible {res['visible']:>14}   hidden {res['hidden']:>14}", flush=True)
