"""Rebuild the original full-training Sejong symbolic model for K-Morph."""

import argparse
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import multiprocessing
from pathlib import Path
import random

from k_nlp.morph.corpus import digest,sejong_sentences
from k_nlp.morph.model import save_json,upos_state
from k_nlp.morph._legacy.ksurf_jamo_analyzer import JamoAnalyzer,UPOSGuesser
from k_nlp.morph._legacy.ksurf_jamo_context import CandidateFeatures,PairwiseTrainer,base_score,save_models
from k_nlp.morph._legacy.ksurf_local_context import window_events
import ksurf


def start_worker(analyzer,features):
    global _analyzer,_features
    _analyzer,_features=analyzer,features


def document(path):
    rng=random.Random(path.name)
    counts=Counter()
    examples=[]
    for _,rows in sejong_sentences(path):
        if rng.randrange(8):
            continue
        surfaces,priors,pools=_analyzer.proposal_pools(row.surface for row in rows)
        neighbours=tuple(pool[0].analysis if pool else () for pool in pools)
        for i,(row,(guess,prior),pool) in enumerate(zip(rows,priors,pools)):
            counts["sampled_eojeols"]+=1
            if len(pool)<2:
                continue
            counts["ambiguous_sampled_eojeols"]+=1
            gold=next((j for j,candidate in enumerate(pool[:12]) if candidate.analysis==row.analysis),None)
            if gold is None:
                counts["gold_outside_shortlist"]+=1
                continue
            events=window_events(surfaces,neighbours,i,(),2)
            options=[(base_score(candidate,prior),_features.local(row.surface,candidate.analysis,guess,candidate.guessed)
                      +_features.context(candidate.analysis,events)) for candidate in pool[:12]]
            examples.append((gold,options))
            counts["training_choices"]+=1
    return path.name,counts,examples


def main(args):
    paths=sorted((args.dataset/"train").glob("*.xml"))
    if len(paths)!=249:
        raise ValueError("the corrected Sejong train split must have 249 documents")
    directory=args.models/"sejong"
    directory.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    transitions=defaultdict(Counter)
    tokens=0
    for path in paths:
        for _,rows in sejong_sentences(path):
            tokens+=len(rows)
            for row in rows:
                counts.update(row.analysis)
                tags=["<START>",*[tag for _,tag in row.analysis],"<END>"]
                for a,b in zip(tags,tags[1:]):
                    transitions[a][b]+=1
    if tokens!=9180730:
        raise ValueError("the corrected Sejong row count differs")
    serialized=[[f,t,n] for (f,t),n in sorted(counts.items())]
    save_json(directory/"counts.json.gz",{
        "summary":{"train_eojeols":tokens,"lookup":False},
        "model":{"morpheme_counts":serialized,"within_eojeol_pos_transitions":dict(transitions),"surface_analyses":{}}})
    factory=lambda:(rows for path in paths for _,rows in sejong_sentences(path))
    upos=UPOSGuesser.fit(factory)
    save_json(directory/"upos.json.gz",upos_state(upos))
    print("Sejong counts and UPOS fitted",tokens,flush=True)
    analyzer=JamoAnalyzer(directory/"counts.json.gz",Path(ksurf.__file__).parent.parent,upos,beam=36)
    forms=Counter()
    for (form,_),n in counts.items():
        forms[form]+=n
    heads=sorted(f for f,n in forms.items() if n>=100 and len(analyzer.by_form.get(f,()))>1)
    features=CandidateFeatures(counts,heads)
    trainer=PairwiseTrainer()
    total=Counter()
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("fork"),
                             initializer=start_worker,initargs=(analyzer,features)) as pool:
        remaining=iter(paths)
        queue=deque(pool.submit(document,p) for p in islice(remaining,args.jobs*2))
        while queue:
            name,local,examples=queue.popleft().result()
            for gold,options in examples:
                trainer.update(options,gold)
            total.update(local)
            path=next(remaining,None)
            if path is not None:
                queue.append(pool.submit(document,path))
            print(name,local["training_choices"],"choices",flush=True)
    summary={"common_heads":heads,"beam":36,"window":2,"shortlist":12,"sentence_sample_stride":8,
             "training_files_sha256":{p.name:digest(p) for p in paths},"training_counts":dict(total)}
    save_models(directory/"legacy-reranker.json.gz",PairwiseTrainer(),trainer,summary)
    state={"scheme":"sejong","legacy_reranker":True,"scale":0.5,"beam":36,
           "native_morphemes":serialized,"native_transitions":dict(transitions),
           "training":{"eojeols":tokens,"documents":summary["training_files_sha256"]},
           "reranker_training":dict(total)}
    save_json(directory/"native.json.gz",state)
    print("Sejong symbolic model rebuilt",dict(total),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--models",type=Path,default=Path("models"))
    parser.add_argument("--jobs",type=int,default=4)
    main(parser.parse_args())
