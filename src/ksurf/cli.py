"""Command-line interface for K-SURF.

    ksurf restore 걷+어 VV+EC
    ksurf restore 걷+어 VV+EC --arg 길
    ksurf restore 것+이+ㄴ데 NNB+VCP+EC --json
    echo "걷+어\tVV+EC" | ksurf restore -

The two positional arguments are the `+`-joined canonical morphemes and their
POS tags, the same CMOR/CPOS format the library and eval sets use. With `-`,
each stdin line is a tab-separated `CMOR<TAB>CPOS` pair.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Tuple

from . import restore
from .types import RESOLVED


def _parse_arg(spec: str) -> Tuple[str, ...]:
    """`길` or `길/ACC` -> a head[/case] tuple."""
    return tuple(part for part in spec.split("/") if part)


def _restore_one(cmor: str, cpos: str, arg_specs: List[str]):
    forms = [f for f in cmor.split("+") if f]
    tags = [t for t in cpos.split("+") if t]
    if len(forms) != len(tags):
        raise ValueError(f"morpheme/POS count differs: {cmor!r} vs {cpos!r}")
    morphemes = list(zip(forms, tags))
    arguments = [_parse_arg(a) for a in arg_specs]
    return restore(morphemes, arguments)


def _format_text(cmor: str, result) -> str:
    if result.surface is None:
        cands = "/".join(dict.fromkeys(r.surface for r in result.readings if r.surface))
        lines = [f"{cmor}\t-> ? ({cands})"]
    else:
        lines = [f"{cmor}\t-> {result.surface}"]
    if result.alternatives:
        lines.append(f"\talternatives: {', '.join(result.alternatives)}")
    if result.status != RESOLVED or result.lexeme:
        lines.append(f"\tstatus: {result.status}")
    if result.lexeme:
        lines.append(f"\tlexeme: {result.lexeme}")
    if result.explanation:
        lines.append(f"\t{result.explanation}")
    return "\n".join(lines)


def _format_json(cmor: str, cpos: str, result) -> str:
    return json.dumps(
        {
            "cmor": cmor,
            "cpos": cpos,
            "surface": result.surface,
            "alternatives": list(result.alternatives),
            "status": result.status,
            "lexeme": result.lexeme,
            "realization_class": result.realization_class,
            "explanation": result.explanation,
            "readings": [r.surface for r in result.readings],
        },
        ensure_ascii=False,
    )


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ksurf", description="Korean surface-form restoration")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("restore", help="restore one eojeol from morphemes and POS")
    r.add_argument("cmor", help="'+'-joined morphemes, e.g. 걷+어 (or - to read CMOR<TAB>CPOS from stdin)")
    r.add_argument("cpos", nargs="?", help="'+'-joined POS tags, e.g. VV+EC")
    r.add_argument("--arg", action="append", default=[], metavar="HEAD[/CASE]",
                   help="a predicate argument, used only to disambiguate a homonymous stem")
    r.add_argument("--json", action="store_true", help="emit one JSON object per eojeol")

    args = parser.parse_args(argv)

    if args.command == "restore":
        if args.cmor == "-":
            for line in sys.stdin:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    print(f"skipping malformed line: {line!r}", file=sys.stderr)
                    continue
                cmor, cpos = parts[0], parts[1]
                result = _restore_one(cmor, cpos, args.arg)
                print(_format_json(cmor, cpos, result) if args.json else _format_text(cmor, result))
            return 0
        if not args.cpos:
            parser.error("cpos is required unless cmor is '-'")
        result = _restore_one(args.cmor, args.cpos, args.arg)
        print(_format_json(args.cmor, args.cpos, result) if args.json else _format_text(args.cmor, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
