"""Read native Penn trees, corrected Sejong, and UD Korean without retagging."""

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re
from xml.sax.saxutils import unescape

from ._legacy.ksurf_jamo_analyzer import normalize


@dataclass(frozen=True)
class Token:
    surface: str
    analysis: tuple
    upos: str = ""
    space_after: bool = True


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_jsonl(path, records):
    temporary=path.with_suffix(".tmp")
    with gzip.open(temporary,"wt",encoding="utf-8",compresslevel=3) as stream:
        for record in records:
            stream.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
    temporary.replace(path)


def read_prepared(path):
    for record in read_jsonl(path):
        yield tuple(Token(item["surface"],tuple(map(tuple,item["analysis"])),
                          item.get("upos",""),item.get("space_after",True))
                    for item in record["tokens"])


def serialize(rows, sentence_id, document):
    return {"id":sentence_id,"document":document,"tokens":[
        {"surface":row.surface,"analysis":row.analysis,"upos":row.upos,"space_after":row.space_after}
        for row in rows]}


def conllu_sentences(path):
    rows=[]
    sentence_id=""
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.startswith("# sent_id = "):
                sentence_id=line.strip().partition(" = ")[2]
            if line.startswith("#"):
                continue
            if not line.strip():
                if rows:
                    yield sentence_id,tuple(rows)
                    rows=[]
                continue
            fields=line.rstrip("\n").split("\t")
            if len(fields)!=10:
                raise ValueError(f"{path}: invalid CoNLL-U row")
            if not fields[0].isdigit():
                continue
            forms=fields[2].split("+")
            tags=fields[4].split("+")
            if len(forms)!=len(tags):
                raise ValueError(f"{path}: morphemes and XPOS do not align")
            rows.append(Token(normalize(fields[1]),tuple((normalize(f),t) for f,t in zip(forms,tags)),
                              fields[3],"SpaceAfter=No" not in fields[9].split("|")))
    if rows:
        yield sentence_id,tuple(rows)


def merge_eojeols(tokens):
    merged=[]
    for token in tokens:
        if merged and not merged[-1].space_after:
            previous=merged.pop()
            merged.append(Token(previous.surface+token.surface,previous.analysis+token.analysis,
                                "",token.space_after))
        else:
            merged.append(Token(token.surface,token.analysis,"",token.space_after))
    return tuple(merged)


def penn_sentences(path):
    text=path.read_text(encoding="utf-8-sig")
    for block in re.split(r"(?m)^;;",text)[1:]:
        header,body=block.split("\n",1)
        fields=header.split(":",2)
        if len(fields)!=3:
            raise ValueError(f"{path}: missing Penn surface header")
        sentence_id=":".join(fields[:2])
        units=fields[2].strip().split()
        leaves=[item for item in body.replace("("," ").replace(")"," ").split() if "/" in item]
        if len(units)!=len(leaves):
            raise ValueError(f"{path}/{sentence_id}: surface and tree terminal counts differ")
        rows=[]
        for surface,leaf in zip(units,leaves):
            analysis=[]
            for morph in leaf.split("+"):
                form,sep,tag=morph.rpartition("/")
                if not sep or not form or not re.fullmatch("[A-Z]+",tag):
                    raise ValueError(f"{path}/{sentence_id}: invalid morphological terminal {leaf}")
                form={"-LRB-":"(","-RRB-":")"}.get(form,form)
                analysis.append((normalize(form),tag))
            attached=surface.startswith("~")
            surface=normalize(surface.removeprefix("~").replace("-LRB-","(").replace("-RRB-",")"))
            if not surface:
                raise ValueError(f"{path}/{sentence_id}: empty Penn surface")
            if attached:
                if not rows:
                    raise ValueError(f"{path}/{sentence_id}: attachment without a preceding eojeol")
                previous=rows.pop()
                rows.append(Token(previous.surface+surface,previous.analysis+tuple(analysis)))
            else:
                rows.append(Token(surface,tuple(analysis)))
        yield sentence_id,tuple(rows)


def sejong_sentences(path):
    prefix=path.stem+"-"
    rows=[]
    sentence_id=""
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.startswith(prefix):
                rid,surface,annotation=line.rstrip("\r\n").split("\t")
                sentence_id=sentence_id or rid
                pairs=tuple(tuple(piece.rsplit("/",1)) for piece in unescape(annotation).split(" + "))
                rows.append(Token(normalize(unescape(surface)),tuple((normalize(f),t) for f,t in pairs)))
                if not re.search(r"""[.!?…。！？]["'”’」』)\]]*$""",surface):
                    continue
            elif line.strip() not in {"</p>","</s>","</head>","</body>","</author>"}:
                continue
            if rows:
                yield sentence_id,tuple(rows)
                rows=[]
                sentence_id=""
    if rows:
        yield sentence_id,tuple(rows)
