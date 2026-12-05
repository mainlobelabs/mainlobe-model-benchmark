import sys

from . import balance_report, load, register_report

cmd, path = sys.argv[1], sys.argv[2]
j = load(path)
if cmd == "balance":
    sys.stdout.write(balance_report(j))
else:
    sys.stdout.write(register_report(j, sys.argv[3]))
