"""Train native morphological analyzers or independent word-level UPOS taggers."""

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import multiprocessing
from pathlib import Path
import random

from .corpus import read_prepared,read_jsonl
from .model import (
    MorphModel,save_json,upos_predictions,upos_state,
)
from .schemes import SCHEMES,UPOS_SCHEMES,rule_analysis
from ._legacy.ksurf_jamo_analyzer import UPOSGuesser,form_features
from ._legacy.ksurf_jamo_context import PairwiseTrainer

SCALES=(0.5,1,2,0.25,4,0)


def fit_upos(path):
    priors=Counter()
    form=defaultdict(Counter)
    for rows in read_prepared(path):
        for row in rows:
            tag=row.upos
            priors[tag]+=1
            for feature in form_features(row.surface):
                form[feature][tag]+=1
    model=UPOSGuesser(priors,dict(form),{})
    context=defaultdict(Counter)
    for rows in read_prepared(path):
        preliminary=tuple(model.guess_form(row.surface)[0][0] for row in rows)
        for i,row in enumerate(rows):
            for event in model.events(preliminary,i):
                context[event][row.upos]+=1
    model.context=dict(context)
    return model


def fit_native_upos(path,scheme):
    priors=Counter()
    form=defaultdict(Counter)
    from ._legacy.ksurf_jamo_analyzer import projected_upos
    for rows in read_prepared(path):
        for row in rows:
            tag=projected_upos(rule_analysis(scheme,row.analysis))
            priors[tag]+=1
            for feature in form_features(row.surface):
                form[feature][tag]+=1
    model=UPOSGuesser(priors,dict(form),{})
    context=defaultdict(Counter)
    for rows in read_prepared(path):
        preliminary=tuple(model.guess_form(row.surface)[0][0] for row in rows)
        for i,row in enumerate(rows):
            tag=projected_upos(rule_analysis(scheme,row.analysis))
            for event in model.events(preliminary,i):
                context[event][tag]+=1
    model.context=dict(context)
    return model


def fit_counts(path,scheme,output,beam,manifest):
    internal=Counter()
    native=Counter()
    transitions=defaultdict(Counter)
    original_transitions=defaultdict(Counter)
    tokens=sentences=0
    for rows in read_prepared(path):
        sentences+=1
        for row in rows:
            tokens+=1
            native.update(row.analysis)
            analysis=rule_analysis(scheme,row.analysis)
            internal.update(analysis)
            tags=["<START>",*[tag for _,tag in analysis],"<END>"]
            for a,b in zip(tags,tags[1:]):
                transitions[a][b]+=1
            tags=["<START>",*[tag for _,tag in row.analysis],"<END>"]
            for a,b in zip(tags,tags[1:]):
                original_transitions[a][b]+=1
    counts={"summary":{"train_eojeols":tokens,"lookup":False},
            "model":{"morpheme_counts":[[f,t,n] for (f,t),n in sorted(internal.items())],
                     "within_eojeol_pos_transitions":dict(transitions),"surface_analyses":{}}}
    native_state={"scheme":scheme,"beam":beam,"scale":1,
                  "native_morphemes":[[f,t,n] for (f,t),n in sorted(native.items())],
                  "native_transitions":dict(original_transitions),
                  "training":{"sentences":sentences,"eojeols":tokens,"documents":manifest}}
    save_json(output/"counts.json.gz",counts)
    save_json(output/"native.json.gz",native_state)
    return native_state


def start_worker(directory):
    global _model
    _model=MorphModel(directory)


def choices(batch):
    examples=[]
    counts=Counter()
    for rows in batch:
        surfaces,priors,pools=_model.proposals(row.surface for row in rows)
        for row,pool,features in zip(rows,pools,_model.features_for(surfaces,priors,pools)):
            counts["sampled_eojeols"]+=1
            if len(pool)<2:
                continue
            counts["ambiguous_eojeols"]+=1
            gold=next((i for i,c in enumerate(pool) if c.analysis==row.analysis),None)
            if gold is None:
                counts["gold_outside_shortlist"]+=1
                continue
            examples.append((gold,[(c.score,keys) for c,keys in zip(pool,features)]))
            counts["training_choices"]+=1
    return examples,counts


def sampled_batches(path,stride):
    rng=random.Random(31)
    selected=(rows for rows in read_prepared(path) if rng.randrange(stride)==0)
    while batch:=list(islice(selected,100)):
        yield batch


def accumulate(counts,prediction,gold):
    forms=tuple(form for form,_ in prediction)
    gold_forms=tuple(form for form,_ in gold)
    matches=[0]*(len(gold_forms)+1)
    for form in forms:
        current=[0]
        for i,gold_form in enumerate(gold_forms,1):
            current.append(matches[i-1]+1 if form==gold_form else max(matches[i],current[-1]))
        matches=current
    counts["matched_morphemes"]+=matches[-1]
    counts["predicted_morphemes"]+=len(forms)
    counts["gold_morphemes"]+=len(gold)
    counts["tokens"]+=1
    counts["segmentation_exact"]+=forms==gold_forms
    counts["xpos_exact"]+=tuple(tag for _,tag in prediction)==tuple(tag for _,tag in gold)
    counts["joint_exact"]+=prediction==gold


def measures(counts):
    return {"segmentation_f1":2*counts["matched_morphemes"]/
            max(1,counts["gold_morphemes"]+counts["predicted_morphemes"]),
            "eojeol_segmentation_accuracy":counts["segmentation_exact"]/counts["tokens"],
            "eojeol_xpos_accuracy":counts["xpos_exact"]/counts["tokens"],
            "eojeol_joint_accuracy":counts["joint_exact"]/counts["tokens"]}


def tune_document(batch):
    totals={scale:Counter() for scale in SCALES}
    for rows in batch:
        surfaces,priors,pools=_model.proposals(row.surface for row in rows)
        for scale in SCALES:
            ranked=_model.ranked(surfaces,priors,pools,scale)
            for row,choice in zip(rows,_model.choose(surfaces,ranked)):
                accumulate(totals[scale],choice.analysis if choice else (),row.analysis)
    return totals


def train_morph(args,manifest):
    source=args.data/args.scheme
    directory=args.models/args.scheme
    directory.mkdir(parents=True,exist_ok=True)
    state=fit_counts(source/"train.jsonl.gz",args.scheme,directory,args.beam,manifest["train"])
    model=fit_native_upos(source/"train.jsonl.gz",args.scheme)
    save_json(directory/"upos.json.gz",upos_state(model))
    print(args.scheme,"counts and UPOS fitted on",state["training"]["eojeols"],"eojeols",flush=True)
    trainer=PairwiseTrainer()
    stats=Counter()
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("fork"),
                             initializer=start_worker,initargs=(directory,)) as pool:
        for i,(examples,local) in enumerate(pool.map(choices,sampled_batches(source/"train.jsonl.gz",args.stride))):
            for gold,options in examples:
                trainer.update(options,gold)
            stats.update(local)
            if i%10==0:
                print(args.scheme,stats["training_choices"],"ranking choices",flush=True)
    save_json(directory/"reranker.json.gz",dict(trainer.weights))
    by_scale={scale:Counter() for scale in SCALES}
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("fork"),
                             initializer=start_worker,initargs=(directory,)) as pool:
        for results in pool.map(tune_document,sampled_batches(source/"dev.jsonl.gz",1)):
            for scale,counts in results.items():
                by_scale[scale].update(counts)
    scores={scale:measures(counts) for scale,counts in by_scale.items()}
    scale=max(SCALES,key=lambda s:scores[s]["segmentation_f1"]+scores[s]["eojeol_xpos_accuracy"])
    state.update(scale=scale,reranker_training=dict(stats),sentence_sample_stride=args.stride,
                 dev_tuning={"selected_scale":scale,"scores":scores,"reference":manifest["dev"]})
    save_json(directory/"native.json.gz",state)
    print(args.scheme,"selected scale",scale,"dev",scores[scale],flush=True)


def train_upos(args,manifest):
    source=args.data/args.scheme
    model=fit_upos(source/"train.jsonl.gz")
    counts=Counter()
    correct={scale:0 for scale in SCALES}
    for rows in read_prepared(source/"dev.jsonl.gz"):
        surfaces=[row.surface for row in rows]
        counts["tokens"]+=len(rows)
        for scale in SCALES:
            correct[scale]+=sum(tag==row.upos for tag,row in zip(upos_predictions(model,surfaces,scale),rows))
    scale=max(SCALES,key=correct.get)
    state={"scheme":args.scheme,"scale":scale,"model":upos_state(model),"training":manifest["train"],
           "dev_tuning":{str(s):correct[s]/counts["tokens"] for s in SCALES}}
    save_json(args.models/args.scheme/"model.json.gz",state)
    print(args.scheme,"selected context scale",scale,"dev accuracy",correct[scale]/counts["tokens"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme",choices=(*SCHEMES,*UPOS_SCHEMES),required=True)
    parser.add_argument("--data",type=Path,default=Path(".data"))
    parser.add_argument("--models",type=Path,default=Path("models"))
    parser.add_argument("--beam",type=int,default=36)
    parser.add_argument("--stride",type=int,default=8)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    if min(args.beam,args.stride,args.jobs)<1:
        parser.error("beam, stride, and jobs must be positive")
    manifest=json.loads((args.data/"manifest.json").read_text())[args.scheme]
    if args.scheme in UPOS_SCHEMES:
        train_upos(args,manifest)
    else:
        train_morph(args,manifest)


if __name__=="__main__":
    main()
