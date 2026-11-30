"""Command-line entry points for the public K-NLP modules."""

import argparse
import json
import sys

from . import __version__, kmorph, ksurf
from ._runtime import ModelNotFoundError


def _options(parser):
    parser.add_argument("--pos", "--scheme", choices=("sejong", "kaist", "penn"), default="sejong")
    parser.add_argument("--models", default=None, help="trained model root; defaults to K_NLP_MODELS or ./models")


def main(argv=None):
    parser = argparse.ArgumentParser(description="K-NLP Korean morphological analysis and surface generation")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analyze", help="analyze a sentence into canonical morphemes and native POS tags")
    _options(analysis)
    analysis.add_argument("--backend", choices=("rules", "kanana", "stanza"), default="rules")
    analysis.add_argument("--device", default=None)
    analysis.add_argument("text")
    generation = commands.add_parser("generate", help="generate a sentence from morphological analyses")
    _options(generation)
    generation.add_argument("--untagged", action="store_true", help="infer POS tags from the Sejong inventory")
    generation.add_argument("text")
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            result = kmorph.analyze(args.text, pos=args.pos, backend=args.backend, models=args.models, device=args.device)
        else:
            if args.untagged and args.pos != "sejong":
                parser.error("--untagged uses Sejong tag inference; omit --pos or use --pos sejong")
            result = ksurf.generate(args.text, pos=None if args.untagged else args.pos, models=args.models)
    except (ModelNotFoundError, ImportError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    return 0


def morph_main():
    """Backward-compatible k-morph executable plus the public subcommands."""
    if sys.argv[1:] and sys.argv[1] in {"analyze", "generate", "--version"}:
        return main()
    from .morph.cli import main as legacy_main
    return legacy_main()
