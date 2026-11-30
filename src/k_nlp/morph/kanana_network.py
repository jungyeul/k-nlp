"""Fine-tune a pretrained backbone on surface-to-morpheme edits."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from time import monotonic

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .neural_data import MAX_SLOTS


class LoRA(nn.Module):
    def __init__(self, linear, rank=8):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features,rank,bias=False)
        self.up = nn.Linear(rank,linear.out_features,bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = 2.0

    def forward(self, inputs):
        return self.linear(inputs) + self.up(self.down(inputs))*self.scale


class NeuralAnalyzer(nn.Module):
    def __init__(self, checkpoint, actions, tags):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(checkpoint,torch_dtype=torch.bfloat16,
                                                  attn_implementation="sdpa",local_files_only=True)
        self.backbone.config.use_cache = False
        self.backbone.requires_grad_(False)
        if self.backbone.config.model_type == "xlm-roberta":
            for layer in self.backbone.encoder.layer[-12:]:
                attention = layer.attention.self
                attention.query = LoRA(attention.query)
                attention.value = LoRA(attention.value)
        else:
            for layer in self.backbone.layers[-12:]:
                attention = layer.self_attn
                attention.q_proj = LoRA(attention.q_proj)
                attention.v_proj = LoRA(attention.v_proj)
        width = 192
        self.project = nn.Linear(self.backbone.config.hidden_size,width)
        self.char_embed = nn.Embedding(65536,48)
        self.char_project = nn.Linear(48,width,bias=False)
        self.boundary = nn.Embedding(4,width)
        self.context = nn.TransformerEncoderLayer(width,4,dim_feedforward=384,dropout=0.1,
                                                  batch_first=True,norm_first=True)
        self.norm = nn.LayerNorm(width)
        self.edits = nn.Linear(width,actions)
        self.tags = nn.Linear(width,MAX_SLOTS*tags)
        self.tag_count = tags

    def encode_features(self, ids, token_mask, positions, chars, boundaries, char_mask):
        hidden = self.backbone(input_ids=ids,attention_mask=token_mask).last_hidden_state
        hidden = hidden.gather(1,positions.unsqueeze(-1).expand(-1,-1,hidden.shape[-1]))
        features = self.project(hidden) + self.char_project(self.char_embed(chars)) + self.boundary(boundaries)
        return self.norm(self.context(features,src_key_padding_mask=~char_mask))

    def forward(self, *inputs):
        features = self.encode_features(*inputs)
        return self.edits(features), self.tags(features).unflatten(-1,(MAX_SLOTS,self.tag_count))


def prepare_record(words, tokenizer):
    text = " ".join(words)
    encoded = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    ids = encoded["input_ids"]
    positions = [-1]*len(text)
    for i,(start,end) in enumerate(encoded["offset_mapping"]):
        for index in range(start,end):
            positions[index] = i
    if not ids:
        ids = [tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0]
    # SentencePiece can normalize away an original character. Use an adjacent
    # token's representation while keeping the original character for edits.
    previous = next((value for value in positions if value >= 0),0)
    for i,value in enumerate(positions):
        if value >= 0:
            previous = value
        else:
            positions[i] = previous
    selected = []
    chars = []
    boundaries = []
    offset = 0
    for word in words:
        for i,char in enumerate(word):
            position = positions[offset+i]
            selected.append(position)
            chars.append(ord(char)%65536)
            boundaries.append((i==0) + 2*(i==len(word)-1))
        offset += len(word)+1
    return ids,selected,chars,boundaries


def compile_records(rows, tokenizer, action_id, tag_id, *, training):
    records = []
    for row in rows:
        words,targets = row if training else (row,None)
        raw = prepare_record(words,tokenizer)
        edit_labels, tag_labels = [], []
        if targets is not None:
            for word,target in zip(words,targets):
                if target is None:
                    edit_labels.extend([-100]*len(word))
                    tag_labels.extend([[-100]*MAX_SLOTS for _ in word])
                    continue
                for form,tags in target:
                    edit_labels.append(action_id[form])
                    tag_labels.append([tag_id[tag] for tag in tags] + [-100]*(MAX_SLOTS-len(tags)))
        records.append((words,*raw,edit_labels,tag_labels))
    return records


def make_batch(records, device, pad_id, training):
    token_width = max(len(record[1]) for record in records)
    char_width = max(len(record[2]) for record in records)
    def tensor(values,dtype=torch.long):
        return torch.tensor(values,dtype=dtype).to(device)
    tokens = tensor([r[1]+[pad_id]*(token_width-len(r[1])) for r in records])
    token_mask = tensor([[1]*len(r[1])+[0]*(token_width-len(r[1])) for r in records])
    positions,chars,boundaries = (tensor([r[i]+[0]*(char_width-len(r[i])) for r in records]) for i in (2,3,4))
    mask = tensor([[True]*len(r[2])+[False]*(char_width-len(r[2])) for r in records],torch.bool)
    inputs = (tokens,token_mask,positions,chars,boundaries,mask)
    if not training:
        return inputs
    edit_targets = tensor([r[5]+[-100]*(char_width-len(r[5])) for r in records])
    tag_targets = tensor([r[6]+[[-100]*MAX_SLOTS]*(char_width-len(r[6])) for r in records])
    return inputs,edit_targets,tag_targets


def training_batches(records, size, epoch):
    rng = random.Random(31+epoch)
    order = list(range(len(records)))
    rng.shuffle(order)
    buckets = []
    for start in range(0,len(order),size*24):
        group = sorted(order[start:start+size*24],key=lambda i:len(records[i][1]))
        buckets.extend(group[i:i+size] for i in range(0,len(group),size))
    rng.shuffle(buckets)
    for batch in buckets:
        yield [records[i] for i in batch]


def loss_denominators(batch):
    edits = Counter(value for row in batch for value in row[5] if value != -100)
    tags = Counter(value for row in batch for group in row[6] for value in group if value != -100)
    return 1.5*edits.total()-0.5*edits[0], tags.total()-0.25*tags[0]


def decode(words, edits, tags, last_tags, action_forms, tag_names):
    result = []
    position = 0
    for word in words:
        parts = []
        buffer = []
        fallback = None
        for char in word:
            action = action_forms[edits[position]]
            output = char if action is None else action
            for j,new_char in enumerate(output):
                buffer.append(new_char)
                label = tag_names[tags[position][j]]
                fallback = tag_names[last_tags[position][j]]
                if label is not None:
                    parts.append(("".join(buffer),label))
                    buffer.clear()
            position += 1
        if buffer:
            parts.append(("".join(buffer),fallback))
        result.append(parts)
    return result

