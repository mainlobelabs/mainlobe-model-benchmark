import argparse
import os
import sys

from . import Sheet


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="sheet")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("get")
    g.add_argument("file")
    g.add_argument("ref")
    s = sub.add_parser("set")
    s.add_argument("file")
    s.add_argument("ref")
    s.add_argument("value")
    sh = sub.add_parser("show")
    sh.add_argument("file")
    args = parser.parse_args(argv)

    if args.command == "set" and not os.path.exists(args.file):
        sheet = Sheet()
    else:
        try:
            sheet = Sheet.load(args.file)
        except OSError:
            print(f"error: cannot read {args.file}", file=sys.stderr)
            return 1
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    try:
        if args.command == "get":
            print(sheet.display(args.ref))
        elif args.command == "set":
            sheet.set(args.ref, args.value)
            sheet.save(args.file)
            print(sheet.display(args.ref))
        else:
            sys.stdout.write(sheet.render())
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
