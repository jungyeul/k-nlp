"""K-Morph public interface, using native XPOS and shared realization rules."""

from collections import Counter,defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import re

import ksurf
from ._legacy.ksurf_jamo_analyzer import JamoAnalyzer,UPOSGuesser,form_features,normalize,projected_upos
from ._legacy.ksurf_jamo_context import CandidateFeatures,base_score,load_reranker
from ._legacy.ksurf_local_context import window_events
from .schemes import SCHEMES,UPOS_SCHEMES,rule_analysis,rule_tag,realization_pairs
from .._model_paths import models_root
from ._legacy.ksurf_analyzer import Edge
from ._legacy.ksurf_jamo_analyzer import jamo_key


def save_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".tmp")
    with gzip.open(temporary,"wt",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,separators=(",",":"))
    temporary.replace(path)


def load_json(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        return json.load(stream)


def upos_state(model):
    return {"priors":dict(model.priors),
            "form":[[key,dict(value)] for key,value in model.form.items()],
            "context":[[key,dict(value)] for key,value in model.context.items()]}


def upos_from_state(state):
    return UPOSGuesser(state["priors"],{tuple(k):v for k,v in state["form"]},
                       {tuple(k):v for k,v in state["context"]})


def upos_predictions(model,surfaces,scale=1):
    base=tuple(model.guess_form(surface) for surface in surfaces)
    preliminary=tuple(scores[0][0] for scores in base)
    for i,initial in enumerate(base):
        scores=dict(initial)
        for event in model.events(preliminary,i):
            weight=scale*(0.38 if abs(event[0])==1 else 0.20)
            for label,value in model.context_evidence(event).items():
                scores[label]+=weight*value
        yield max(scores,key=scores.get)


@dataclass(frozen=True)
class TokenAnalysis:
    surface: str
    morphemes: tuple = ()
    upos: str = ""
    candidates: tuple = ()


@dataclass(frozen=True)
class Generation:
    surface: str | None
    alternatives: tuple
    analyses: tuple
    inferred_tags: bool
    lexeme: str = ""
    realization_class: str = ""
    explanation: str = ""
    spelling_alternatives: tuple = ()
    lexical_readings: tuple = ()


@dataclass(frozen=True)
class NativeCandidate:
    analysis: tuple
    internal: tuple
    score: float
    guessed: bool
    source: object


class NativeBridge:
    def __init__(self,scheme,state):
        self.scheme=scheme
        self.counts={(f,t):n for f,t,n in state["native_morphemes"]}
        self.transitions={left:Counter(right) for left,right in state["native_transitions"].items()}
        self.by_internal=defaultdict(Counter)
        self.by_rule_tag=defaultdict(Counter)
        self.by_form=defaultdict(Counter)
        for (form,tag),n in self.counts.items():
            internal=rule_tag(scheme,form,tag)
            self.by_internal[form,internal][tag]+=n
            self.by_rule_tag[internal][tag]+=n
            self.by_form[form][tag]+=n

    def transition(self,left,right):
        counts=self.transitions.get(left,{})
        return math.log((counts.get(right,0)+0.1)/(sum(counts.values())+0.1*(len(counts)+1)))

    @lru_cache(maxsize=65536)
    def tagged_options(self,internal):
        states=[((),0.0)]
        for form,tag in internal:
            options=self.by_internal.get((form,tag),self.by_rule_tag.get(tag,{}))
            ranked=sorted(options.items(),key=lambda pair:(-pair[1],pair[0]))
            compatible=[(native,n) for native,n in ranked if rule_tag(self.scheme,form,native)==tag][:3]
            if not compatible:
                return ()
            total=sum(options.values())
            next_states=[]
            for analysis,score in states:
                previous=analysis[-1][1] if analysis else "<START>"
                for native,n in compatible:
                    value=score+self.transition(previous,native)+math.log((n+1)/(total+len(options)))
                    next_states.append((analysis+((form,native),),value))
            states=sorted(next_states,key=lambda item:(item[1],item[0]),reverse=True)[:4]
        return tuple((analysis,(score+self.transition(analysis[-1][1],"<END>"))/(len(analysis)+1))
                     for analysis,score in states)


class NativeChart(JamoAnalyzer):
    def __init__(self,scheme,*args,**kwargs):
        self.scheme=scheme
        super().__init__(*args,**kwargs)
        if scheme=="penn":
            aliases={"은":("는",),"는":("은",),"을":("를",),"를":("을",),
                     "이":("가",),"가":("이",),"과":("와",),"와":("과",),
                     "으로":("로",),"로":("으로",)}
            for form,tag in self.counts:
                variants=aliases.get(form,()) if tag.startswith("J") else ()
                if tag=="ETM" and form in {"은","을"}:
                    variants=("ㄴ" if form=="은" else "ㄹ",)
                if tag=="EF" and form.startswith("는다"):
                    variants=("ㄴ다"+form[2:],)
                if tag in {"EF","EC"} and form.startswith("습니다"):
                    variants=("ㅂ니다"+form[3:],)
                for visible in variants:
                    self.inverse.add(jamo_key(visible),Edge(((form,tag),)))

    def _morphs(self,analysis):
        return super()._morphs(realization_pairs(self.scheme,analysis))


class MorphModel:
    def __init__(self,directory):
        self.directory=Path(directory)
        self.state=load_json(self.directory/"native.json.gz")
        self.scheme=self.state["scheme"]
        self.upos=upos_from_state(load_json(self.directory/"upos.json.gz"))
        self.chart=NativeChart(self.scheme,self.directory/"counts.json.gz",Path(ksurf.__file__).parent.parent,
                                self.upos,beam=self.state["beam"])
        self.bridge=NativeBridge(self.scheme,self.state)
        self.weights=load_json(self.directory/"reranker.json.gz") if (self.directory/"reranker.json.gz").exists() else {}
        self.scale=self.state.get("scale",1.0)
        self.legacy=None
        if self.state.get("legacy_reranker"):
            self.legacy=load_reranker(self.directory/"legacy-reranker.json.gz",self.chart.counts)
            self.legacy.weight_scale=self.scale
        forms=Counter()
        for (form,_),n in self.chart.counts.items():
            forms[form]+=n
        heads=[f for f,n in forms.items() if n>=100 and len(self.chart.by_form.get(f,()))>1]
        self.features=CandidateFeatures(self.chart.counts,heads)

    def proposals(self,surfaces):
        surfaces,priors,pools=self.chart.proposal_pools(surfaces)
        lexical=self.chart.select_sentence(surfaces,pools)
        native=[]
        for (_,prior),pool,decision in zip(priors,pools,lexical):
            shortlist=list(pool[:12])
            if decision.choice and decision.choice not in shortlist:
                shortlist.append(decision.choice)
            options={}
            for candidate in shortlist:
                for analysis,native_score in self.bridge.tagged_options(candidate.analysis):
                    score=base_score(candidate,prior)
                    if self.scheme!="sejong":
                        score+=0.15*native_score
                    option=NativeCandidate(analysis,candidate.analysis,score,candidate.guessed,candidate)
                    if analysis not in options or score>options[analysis].score:
                        options[analysis]=option
            native.append(tuple(sorted(options.values(),key=lambda c:(c.score,c.analysis),reverse=True)[:12]))
        return surfaces,priors,tuple(native)

    def features_for(self,surfaces,priors,pools):
        neighbours=tuple(pool[0].internal if pool else () for pool in pools)
        for i,(surface,(guess,_),pool) in enumerate(zip(surfaces,priors,pools)):
            events=window_events(surfaces,neighbours,i,(),2)
            group=[]
            for candidate in pool:
                local=self.features.local(surface,candidate.internal,guess,candidate.guessed)
                context=self.features.context(candidate.internal,events)
                native=["native_shape|"+"+".join(t for _,t in candidate.analysis)]
                native.extend("native_pair|"+a+"|"+b for (_,a),(_,b) in zip(candidate.analysis,candidate.analysis[1:]))
                native.extend("native_morph|"+f+"|"+t for f,t in candidate.analysis if self.bridge.counts.get((f,t),0)>=12)
                for offset in (-2,-1,1,2):
                    j=i+offset
                    tag=pools[j][0].analysis[-1 if offset<0 else 0][1] if 0<=j<len(pools) and pools[j] else "<BOUNDARY>"
                    native.append(f"native_context|{offset}|{tag}|{candidate.analysis[0][1]}")
                group.append(tuple(dict.fromkeys((*local,*context,*native))))
            yield tuple(group)

    def ranked(self,surfaces,priors,pools,scale=None):
        factor=self.scale if scale is None else scale
        result=[]
        for pool,features in zip(pools,self.features_for(surfaces,priors,pools)):
            scored=[(c,c.score+factor*sum(self.weights.get(f,0) for f in keys)) for c,keys in zip(pool,features)]
            result.append(tuple(c for c,_ in sorted(scored,key=lambda item:(item[1],item[0].analysis),reverse=True)))
        return tuple(result)

    def choose(self,surfaces,pools):
        internal=tuple(tuple(c.source for c in pool) for pool in pools)
        decisions=self.chart.select_sentence(surfaces,internal)
        for pool,decision in zip(pools,decisions):
            yield next((c for c in pool if decision.choice and c.internal==decision.choice.analysis),
                       pool[0] if pool else None)

    def analyze(self,surfaces):
        if self.legacy:
            surfaces=tuple(map(normalize,surfaces))
            decisions,_=self.chart.analyze_sentence(surfaces,reranker=self.legacy)
            results=[]
            for surface,decision in zip(surfaces,decisions):
                candidates=tuple(c.analysis for c in decision.candidates[:12])
                chosen=decision.choice.analysis if decision.choice else ()
                if chosen and chosen not in candidates:
                    candidates+= (chosen,)
                results.append(TokenAnalysis(surface,chosen,candidates=candidates))
            return tuple(results)
        surfaces,priors,pools=self.proposals(surfaces)
        ranked=self.ranked(surfaces,priors,pools)
        return tuple(TokenAnalysis(surface,choice.analysis if choice else (),
                                   candidates=tuple(c.analysis for c in pool))
                     for surface,(guess,_),pool,choice in zip(surfaces,priors,ranked,self.choose(surfaces,ranked)))


class KMorph:
    """Select Sejong, KAIST, Penn, or a UD word-level UPOS model."""

    def __init__(self,scheme="sejong",models=None,backend="rules",device=None):
        if scheme not in (*SCHEMES,*UPOS_SCHEMES):
            raise ValueError(f"unknown scheme {scheme!r}")
        if backend not in {"rules","kanana","stanza"}:
            raise ValueError(f"unknown backend {backend!r}")
        if scheme in UPOS_SCHEMES and backend != "rules":
            raise ValueError("neural UPOS experiments are deferred")
        self.backend=backend
        self.device=device
        self.scheme=scheme
        self.models=models_root(models)
        self._model=None
        self._generation_bridge=None
        self._lexical_evidence=None
        self._lexical_evidence_loaded=False

    @property
    def model(self):
        if self._model is None:
            folder=self.models/self.scheme
            if self.backend=="kanana":
                from .kanana import HybridModel
                self._model=HybridModel(self.scheme,self.models,self.device)
            elif self.backend=="stanza":
                from .stanza_backend import StanzaModel
                self._model=StanzaModel(self.scheme,self.models/"stanza"/self.scheme,self.device)
            elif self.scheme in UPOS_SCHEMES:
                state=load_json(folder/"model.json.gz")
                self._model=upos_from_state(state["model"]),state["scale"]
            else:
                self._model=MorphModel(folder)
        return self._model

    def analyze(self,text):
        if self.backend != "rules":
            return self.model.analyze(text)
        if self.scheme in UPOS_SCHEMES:
            surfaces=re.findall(r"\w+(?:[-'.]\w+)*|[^\w\s]",text) if isinstance(text,str) else list(text)
            model,scale=self.model
            return tuple(TokenAnalysis(word,upos=tag) for word,tag in zip(surfaces,upos_predictions(model,surfaces,scale)))
        surfaces=text.split() if isinstance(text,str) else list(text)
        return self.model.analyze(surfaces)

    def analyze_sentences(self,text):
        if self.backend != "stanza":
            raise ValueError("trained sentence segmentation requires the Stanza backend")
        return self.model.analyze_sentences(text)

    def generate(self,morphemes,arguments=()):
        if self.scheme not in SCHEMES:
            raise ValueError("surface generation needs a morphological tag inventory")
        if isinstance(morphemes,str):
            items=morphemes.split("+")
            if all("/" in item for item in items):
                analyses=[(tuple(tuple(item.rsplit("/",1)) for item in items),0)]
                inferred=False
            elif any("/" in item for item in items):
                raise ValueError("provide POS for every morpheme, or provide untagged morphemes")
            else:
                analyses=self._infer_tags(items)
                inferred=True
        else:
            items=list(morphemes)
            if all(isinstance(item,str) for item in items):
                analyses=self._infer_tags(items)
                inferred=True
            else:
                analyses=[(tuple(map(tuple,items)),0)]
                inferred=False
        if not analyses:
            raise ValueError("no tag sequence is available for these morphemes")
        results=[]
        for analysis,_ in analyses:
            pairs=realization_pairs(self.scheme,rule_analysis(self.scheme,analysis))
            context=None
            if arguments:
                from ksurf.context import Context
                morphs=tuple(ksurf.Morpheme(f,t) for f,t in pairs)
                if ksurf.disambiguate.needs_context(morphs):
                    context=Context((morphs,),0,(ksurf.engine.realize(morphs),),
                                    ksurf._as_arguments(arguments),True,self.lexical_evidence)
            results.append((analysis,ksurf.restore(pairs,arguments=arguments,context=context)))
        preferred=results[0][1].surface
        forms={form for _,result in results for form in
               (result.surface,*result.alternatives,*(reading.surface for reading in result.readings)) if form}
        chosen = results[0][1]
        return Generation(preferred,tuple(sorted(forms-{preferred})),tuple(analysis for analysis,_ in results),inferred,
                          chosen.lexeme,chosen.realization_class,chosen.explanation,
                          chosen.alternatives,chosen.readings)

    @property
    def lexical_evidence(self):
        if not self._lexical_evidence_loaded:
            path=self.models/"realization"/(self.scheme+"-arguments.json.gz")
            if path.exists():
                from ksurf.selection import LexicalEvidence
                self._lexical_evidence=LexicalEvidence.load(path)
            self._lexical_evidence_loaded=True
        return self._lexical_evidence

    def generate_sentence(self,eojeols):
        """Return one Generation per tagged eojeol, using its clause arguments.

        Eojeols may be tagged strings, form/tag sequences, or TokenAnalysis
        records. Observed spellings in TokenAnalysis are not used.
        """
        from ksurf.context import realization_context
        from ksurf.types import Morpheme
        if self.scheme not in SCHEMES:
            raise ValueError("surface generation needs a morphological tag inventory")
        analyses=[]
        for item in eojeols:
            if isinstance(item,TokenAnalysis):
                analysis=item.morphemes
            elif isinstance(item,str):
                pieces=item.split("+")
                if not all("/" in piece for piece in pieces):
                    raise ValueError("sentence generation requires tagged morphemes for each eojeol")
                analysis=tuple(tuple(piece.rsplit("/",1)) for piece in pieces)
            else:
                analysis=tuple(tuple(pair) for pair in item)
            analyses.append(tuple(analysis))
        parsed=tuple(tuple(Morpheme(f,t) for f,t in realization_pairs(self.scheme,rule_analysis(self.scheme,a)))
                     for a in analyses)
        surfaces=tuple(ksurf.engine.realize(m) if m else "" for m in parsed)
        results=[]
        for i,morphs in enumerate(parsed):
            context=(realization_context(parsed,i,surfaces,self.lexical_evidence)
                     if ksurf.disambiguate.needs_context(morphs) else None)
            result=ksurf.restore(morphs,context=context)
            forms={f for f in (result.surface,*result.alternatives,*(r.surface for r in result.readings)) if f}
            results.append(Generation(result.surface,tuple(sorted(forms-{result.surface})),(analyses[i],),False,
                                      result.lexeme,result.realization_class,result.explanation,
                                      result.alternatives,result.readings))
        return tuple(results)

    def _infer_tags(self,forms):
        if not forms or any(not form for form in forms):
            raise ValueError("morpheme forms must be nonempty")
        if self._generation_bridge is None:
            if self._model is not None:
                self._generation_bridge=self.model.bridge
            else:
                path=(self.models/"stanza"/self.scheme/"morphemes.json.gz" if self.backend=="stanza"
                      else self.models/self.scheme/"native.json.gz")
                self._generation_bridge=NativeBridge(self.scheme,load_json(path))
        bridge=self._generation_bridge
        fallback=Counter()
        for category in ("NNG","NNP","VV","VA"):
            fallback.update(dict(bridge.by_rule_tag.get(category,Counter()).most_common(1)))
        options=[bridge.by_form.get(normalize(form),fallback) for form in forms]
        states=[((),0)]
        for form,counts in zip(forms,options):
            new=[]
            for analysis,score in states:
                previous=analysis[-1][1] if analysis else "<START>"
                for tag,n in sorted(counts.items(),key=lambda item:(-item[1],item[0]))[:4]:
                    new.append((analysis+((normalize(form),tag),),score+math.log(n/sum(counts.values()))+
                                bridge.transition(previous,tag)))
            states=sorted(new,key=lambda item:(item[1],item[0]),reverse=True)[:32]
        return sorted(((analysis,score+bridge.transition(analysis[-1][1],"<END>")) for analysis,score in states),
                      key=lambda item:(item[1],item[0]),reverse=True)
