"""K-Morph command-line interface."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .model import KMorph
from .schemes import SCHEMES,UPOS_SCHEMES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme",choices=(*SCHEMES,*UPOS_SCHEMES),default="sejong")
    parser.add_argument("--models",type=Path,default=None)
    parser.add_argument("--backend",choices=("rules","kanana","stanza"),default="rules")
    parser.add_argument("--device",default=None)
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("text")
    args=parser.parse_args()
    model=KMorph(args.scheme,args.models,backend=args.backend,device=args.device)
    result=model.generate(args.text) if args.generate else model.analyze(args.text)
    output=asdict(result) if args.generate else [asdict(row) for row in result]
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
