"""Optional Stanza sentence/token, POS, and native-morpheme backend."""

from collections import Counter
import json
from pathlib import Path

from .model import TokenAnalysis, NativeBridge, load_json
from .neural_data import decode_form


def tagged_morphemes(lemma, xpos):
    if not lemma or not xpos or lemma == "_" or xpos == "_":
        return ()
    forms = tuple(decode_form(form) for form in lemma.split("+"))
    tags = tuple(xpos.split("+"))
    if len(forms) != len(tags) or any(not form for form in forms):
        return ()
    return tuple(zip(forms, tags))


class StanzaModel:
    def __init__(self, scheme, directory, device=None):
        import stanza
        from stanza.pipeline.core import DownloadMethod
        self.scheme = scheme
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "config.json").read_text())
        if self.config["scheme"] != scheme:
            raise ValueError("Stanza checkpoint tag inventory differs from the requested scheme")
        self.device = device
        self.errors = Counter()
        self._bridge = None
        native = load_json(self.directory / "morphemes.json.gz")
        self.allowed_tags = frozenset(t for _, t, _ in native["native_morphemes"])
        resource_dir = self.directory.parent / "resources"
        def resource(name):
            return str((self.directory / self.config[name]).resolve())
        settings = dict(lang="ko", dir=str(resource_dir), package=None,
                        download_method=DownloadMethod.NONE, verbose=False,
                        processors="tokenize,pos", tokenize_model_path=resource("tokenizer"),
                        pos_model_path=resource("pos"), pos_pretrain_path=resource("pretrain"),
                        pos_batch_size=8, pos_batch_maximum_tokens=128)
        if self.config.get("forward_charlm"):
            settings.update(pos_forward_charlm_path=resource("forward_charlm"),
                            pos_backward_charlm_path=resource("backward_charlm"))
        if device is not None:
            settings["device"] = device
        from .stanza_bert import stanza_attention
        with stanza_attention(self.config.get("bert_attention_implementation")):
            self.pipeline = stanza.Pipeline(**settings)
        lemma_settings = dict(lang="ko", dir=str(resource_dir), package=None,
                              download_method=DownloadMethod.NONE, verbose=False,
                              processors="lemma", lemma_model_path=resource("lemma"),
                              lemma_pretagged=True, lemma_ensemble_dict=False,
                              lemma_batch_size=64, lemma_store_results=False)
        if device is not None:
            lemma_settings["device"] = device
        self.lemma_pipeline = stanza.Pipeline(**lemma_settings)

    @property
    def bridge(self):
        if self._bridge is None:
            self._bridge = NativeBridge(self.scheme, load_json(self.directory / "morphemes.json.gz"))
        return self._bridge

    def _decode(self, doc):
        original = [word.upos for sentence in doc.sentences for word in sentence.words]
        for sentence in doc.sentences:
            for word in sentence.words:
                word.upos = word.xpos
        self.lemma_pipeline(doc)
        old = iter(original)
        result = []
        for sentence in doc.sentences:
            current = []
            for word in sentence.words:
                word.upos = next(old)
                analysis = tagged_morphemes(word.lemma, word.xpos)
                if any(tag not in self.allowed_tags for _, tag in analysis):
                    analysis = ()
                if not analysis:
                    self.errors["unaligned_morphemes_and_tags"] += 1
                current.append(TokenAnalysis(word.text, analysis))
            result.append(tuple(current))
        return tuple(result)

    def analyze(self, text):
        if isinstance(text, str):
            return tuple(word for sentence in self.analyze_sentences(text) for word in sentence)
        from stanza.models.common.doc import Document
        surfaces = list(text)
        if not surfaces:
            return ()
        return self.analyze_many([surfaces])[0]

    def analyze_many(self, sentences):
        from stanza.models.common.doc import Document
        doc = Document([[{"id": i + 1, "text": word} for i, word in enumerate(words)] for words in sentences])
        self.pipeline.processors["pos"].process(doc)
        return self._decode(doc)

    def analyze_sentences(self, text):
        if not text.strip():
            return ()
        return self._decode(self.pipeline(text))
