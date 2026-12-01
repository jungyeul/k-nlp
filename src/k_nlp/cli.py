"""Command-line entry points for the public K-NLP modules."""

import argparse
import json
import sys

from . import __version__
from .kmorph import kpos, ksurf
from .downloads import download
from ._runtime import ModelNotFoundError


def _options(parser):
    parser.add_argument("--pos", "--scheme", choices=("sejong", "kaist", "penn"), default="sejong")
    parser.add_argument("--models", default=None, help="trained model root; defaults to K_NLP_MODELS or the downloaded user cache")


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
    fetch = commands.add_parser("download", help="download and cache analysis/generation models")
    fetch.add_argument("--backend", choices=("rules", "kanana"), default="rules")
    fetch.add_argument("--models", default=None)
    fetch.add_argument("--source", default=None, help="optional release archive path or URL")
    fetch.add_argument("--sha256", default=None)
    fetch.add_argument("--force", action="store_true")
    fetch.add_argument("--no-backbone", action="store_true")
    fetch.add_argument("--no-progress", action="store_true", help="hide archive download progress bars")
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            root = download(backend=args.backend, models=args.models, source=args.source,
                            sha256=args.sha256, force=args.force, backbone=not args.no_backbone,
                            progress=not args.no_progress)
            print(json.dumps({"models": str(root), "backend": args.backend}, ensure_ascii=False))
            return 0
        if args.command == "analyze":
            result = kpos.analyze(args.text, pos=args.pos, backend=args.backend, models=args.models, device=args.device)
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
    if sys.argv[1:] and sys.argv[1] in {"analyze", "generate", "download", "--version"}:
        return main()
    from .morph.cli import main as legacy_main
    return legacy_main()
