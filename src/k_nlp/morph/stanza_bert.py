"""Select the attention implementation while Stanza constructs BERT."""

from contextlib import contextmanager


@contextmanager
def stanza_attention(implementation=None):
    if implementation in (None, "default"):
        yield
        return
    from stanza.models.common import bert_embedding
    from transformers import AutoModel
    original = bert_embedding.load_bert

    def load(model_name, tokenizer_kwargs=None, local_files_only=False):
        if not model_name:
            return None, None
        model = AutoModel.from_pretrained(model_name,
            local_files_only=local_files_only, attn_implementation=implementation)
        tokenizer = bert_embedding.load_tokenizer(model_name,
            tokenizer_kwargs=tokenizer_kwargs, local_files_only=local_files_only)
        return model, tokenizer

    bert_embedding.load_bert = load
    try:
        yield
    finally:
        bert_embedding.load_bert = original
