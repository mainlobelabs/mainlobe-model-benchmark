import argparse
import sys

from . import LedgerError, balance_report, parse, register_report


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid depth: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("depth must be at least 1")
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ledger")
    sub = parser.add_subparsers(dest="command", required=True)
    bal = sub.add_parser("balance")
    bal.add_argument("file")
    bal.add_argument("--depth", type=_positive_int)
    bal.add_argument("--convert")
    reg = sub.add_parser("register")
    reg.add_argument("file")
    reg.add_argument("account")
    args = parser.parse_args(argv)
    try:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        print(f"error: cannot read {args.file}", file=sys.stderr)
        return 1
    try:
        journal = parse(text)
    except LedgerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.command == "balance":
        out = balance_report(journal, depth=args.depth, convert=args.convert)
    else:
        out = register_report(journal, args.account)
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
