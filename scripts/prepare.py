"""Prepare K-Morph data from the declared Penn split and UD v2.9 files."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from k_nlp.morph.corpus import (
    conllu_sentences,digest,merge_eojeols,penn_sentences,serialize,sejong_sentences,write_jsonl,
)
from k_nlp.morph.schemes import rule_analysis


def prepared(destination, scheme, split, paths, reader, *, merge=False):
    target=destination/scheme
    target.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    def records():
        for source in paths:
            for sid,rows in reader(source):
                if merge:
                    rows=merge_eojeols(rows)
                if scheme in {"kaist","penn"}:
                    for row in rows:
                        rule_analysis(scheme,row.analysis)
                counts["sentences"]+=1
                counts["tokens"]+=len(rows)
                counts["morphemes"]+=sum(len(row.analysis) for row in rows)
                yield serialize(rows,source.stem+":"+sid,source.name)
    write_jsonl(target/(split+".jsonl.gz"),records())
    result={"counts":dict(counts),"documents":{p.name:digest(p) for p in paths}}
    print(scheme,split,result["counts"],flush=True)
    return result


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    split_paths={split:[] for split in ("train","dev","test")}
    older={p.name:p for p in args.extra.glob("*.utf8")}
    newer=[]
    seen=set()
    for path in sorted(args.penn.glob("*.utf8")):
        if re.fullmatch(r"\d{2}[.]k[.]fid[.]utf8",path.name):
            if path.name in older and digest(path)!=digest(older[path.name]):
                raise ValueError(f"{path.name}: older corpus copies differ")
            split_paths["train"].append(older.get(path.name,path))
            seen.add(path.name)
        elif (match:=re.fullmatch(r"(\d{6})[.]fid[.]utf8",path.name)):
            ending=match[1][-1]
            split_paths["test" if ending=="0" else "dev" if ending=="9" else "train"].append(path)
            newer.append(path)
        else:
            raise ValueError(f"unexpected Penn filename {path.name}")
    for name,path in sorted(older.items()):
        if name not in seen:
            if not re.fullmatch(r"\d{2}[.]k[.]fid[.]utf8",name):
                raise ValueError(f"unexpected extra-training filename {name}")
            split_paths["train"].append(path)
    if len(newer)!=112 or len(older)!=33:
        raise ValueError("unexpected Penn release document counts")
    manifest={}
    manifest["penn"]={split:prepared(args.output,"penn",split,paths,penn_sentences)
                      for split,paths in split_paths.items()}
    manifest["penn"]["split_policy"]={"two_digit_ids":"extra training, included once",
                                      "six_digit_ids":{"0":"test","9":"dev","others":"train"},
                                      "older_release_label":"Ver1.1 as named in the supplied corpus"}
    hashes={split:{digest(path) for path in paths} for split,paths in split_paths.items()}
    for left,right in (("train","dev"),("train","test"),("dev","test")):
        if hashes[left] & hashes[right]:
            raise ValueError("Penn source document overlaps between splits")
    for name,root,scheme in (("kaist",args.kaist,"kaist"),("gsd",args.gsd,None)):
        upos="upos-"+name
        manifest[upos]={}
        if scheme:
            manifest[scheme]={}
        for split in ("train","dev","test"):
            paths=[root/f"ko_{name}-ud-{split}.conllu"]
            manifest[upos][split]=prepared(args.output,upos,split,paths,conllu_sentences)
            if scheme:
                manifest[scheme][split]=prepared(args.output,scheme,split,paths,conllu_sentences,merge=True)
    if args.sejong:
        manifest["sejong"]={split:prepared(args.output,"sejong",split,sorted((args.sejong/split).glob("*.xml")),sejong_sentences)
                            for split in ("train","dev","test")}
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("penn","extra","kaist","gsd","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--sejong",type=Path)
    main(parser.parse_args())
