"""Measure each model on its own held-out test set."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from functools import lru_cache
import multiprocessing
import json
from pathlib import Path

import ksurf
from ksurf.context import Context,_arguments
from ksurf.types import Morpheme
from .corpus import read_prepared,digest
from .model import KMorph,load_json
from .schemes import SCHEMES,UPOS_SCHEMES,rule_analysis,realization_pairs
from .train import accumulate,measures


def realization_results(scheme,analyses,*,context_policy="arguments",models=Path("models")):
    from ksurf.context import realization_context
    parsed=tuple(tuple(Morpheme(form,tag) for form,tag in realization_pairs(scheme,rule_analysis(scheme,analysis)))
                 for analysis in analyses)
    surfaces=tuple(ksurf.engine.realize(row) if row else "" for row in parsed)
    evidence=None
    if context_policy=="arguments":
        evidence=_lexical_evidence(Path(models),scheme)
    elif context_policy!="legacy":
        raise ValueError("unknown realization context policy")
    for i,row in enumerate(parsed):
        if context_policy=="legacy":
            start,end=max(0,i-2),i+3
            local=parsed[start:end]
            context=Context(local,i-start,surfaces[start:end],_arguments(local,i-start,2))
        elif ksurf.disambiguate.needs_context(row):
            context=realization_context(parsed,i,surfaces,evidence)
        else:
            context=None
        yield ksurf.restore(row,context=context)


@lru_cache(maxsize=16)
def _lexical_evidence(models,scheme):
    from ksurf.selection import LexicalEvidence
    path=models/"realization"/(scheme+"-arguments.json.gz")
    return LexicalEvidence.load(path) if path.exists() else None


def restoration(scheme,analyses,*,context_policy="arguments",models=Path("models")):
    for result in realization_results(scheme,analyses,context_policy=context_policy,models=models):
        accepted={form for form in (result.surface,*result.alternatives,*(r.surface for r in result.readings)) if form}
        yield result.surface,accepted


def score_rows(model,sentences):
    counts=Counter()
    for rows in sentences:
        result=model.analyze([row.surface for row in rows])
        if len(result)!=len(rows):
            raise ValueError("the model must return one prediction per input unit")
        counts["sentences"]+=1
        if model.scheme in UPOS_SCHEMES:
            counts["tokens"]+=len(rows)
            counts["upos_exact"]+=sum(pred.upos==row.upos for pred,row in zip(result,rows))
            continue
        for pred,row in zip(result,rows):
            accumulate(counts,pred.morphemes,row.analysis)
            counts["gold_analysis_in_shortlist"]+=row.analysis in pred.candidates
        for label,analyses in (("predicted",[pred.morphemes for pred in result]),("gold",[row.analysis for row in rows])):
            for row,(preferred,accepted) in zip(rows,restoration(model.scheme,analyses,models=model.models)):
                counts[label+"_restoration_exact"]+=preferred==row.surface
                counts[label+"_restoration_coverage"]+=row.surface in accepted
    return counts


def start_worker(scheme,models):
    global _model
    _model=KMorph(scheme,models)


def score_batch(rows):
    return score_rows(_model,rows)


def batches(rows):
    while batch:=tuple(islice(rows,100)):
        yield batch


def evaluate(args):
    rows=read_prepared(args.data/args.scheme/"test.jsonl.gz")
    if args.jobs==1:
        counts=score_rows(KMorph(args.scheme,args.models),rows)
    else:
        counts=Counter()
        with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("fork"),
                                 initializer=start_worker,initargs=(args.scheme,args.models)) as pool:
            for local in pool.map(score_batch,batches(rows)):
                counts.update(local)
    if args.scheme in UPOS_SCHEMES:
        metrics={"token_upos_accuracy":counts["upos_exact"]/counts["tokens"]}
    else:
        metrics=measures(counts)
        for key in ("gold_analysis_in_shortlist","predicted_restoration_exact","predicted_restoration_coverage",
                    "gold_restoration_exact","gold_restoration_coverage"):
            metrics[key]=counts[key]/counts["tokens"]
    manifest=json.loads((args.data/"manifest.json").read_text())[args.scheme]
    if counts["tokens"]!=manifest["test"]["counts"]["tokens"]:
        raise ValueError("the complete declared test set must be scored")
    directory=args.models/args.scheme
    model_file=directory/("model.json.gz" if args.scheme in UPOS_SCHEMES else "native.json.gz")
    settings=load_json(model_file)
    settings={key:value for key,value in settings.items()
              if key not in {"model","native_morphemes","native_transitions"}}
    report={"scheme":args.scheme,"backend":"rules_context" if args.scheme in SCHEMES else "word_upos",
            "unit":"UD token" if args.scheme in UPOS_SCHEMES else "eojeol",
            "test":manifest["test"],"settings":settings,
            "model_sha256":{p.name:digest(p) for p in sorted(directory.glob("*.gz"))},
            "counts":dict(counts),"metrics":metrics}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["metrics"],indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme",choices=(*SCHEMES,*UPOS_SCHEMES),required=True)
    parser.add_argument("--data",type=Path,default=Path(".data"))
    parser.add_argument("--models",type=Path,default=Path("models"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=1)
    args=parser.parse_args()
    if args.jobs<1:
        parser.error("jobs must be positive")
    evaluate(args)
