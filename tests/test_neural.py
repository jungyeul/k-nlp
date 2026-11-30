"""Native alignment and neural-backend integration regressions."""

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from k_nlp import KMorph
from k_nlp.morph.corpus import Token
from k_nlp.morph.neural_data import word_edits, canonical, ParagraphWriter
from k_nlp.morph.stanza_backend import tagged_morphemes
from k_nlp.morph.kanana import symbolic_options
from k_nlp.morph.train_stanza import sentence_batches
from k_nlp.morph.model import save_json


class NeuralTests(unittest.TestCase):
    def test_alignment_recovers_morphemes_and_native_tags(self):
        for surface, analysis in (
            ('나섰다', (('나서','VV'),('었','EP'),('다','EF'))),
            ('갔다.', (('가','pvg'),('었','ep'),('다','ef'),('.','sf'))),
            ('그는', (('그','NPN'),('은','PAU'))),
        ):
            result, buffer = [], ''
            for char,(edit,tags) in zip(surface,word_edits(surface,analysis)):
                output=char if edit is None else edit
                for letter,tag in zip(output,tags):
                    buffer+=letter
                    if tag is not None:
                        result.append((buffer,tag))
                        buffer=''
            self.assertEqual(tuple(result),analysis)
            self.assertEqual(buffer,'')

    def test_literal_delimiters_are_preserved(self):
        analysis=(('C++','SL'),('+','SW'),('10%','SN'))
        encoded=canonical(analysis)
        self.assertEqual(tagged_morphemes(encoded,'SL+SW+SN'),analysis)
        self.assertEqual(tagged_morphemes(encoded,'SL+SN'),())

    def test_sentence_and_eojeol_boundary_labels(self):
        text,labels=StringIO(),StringIO()
        writer=ParagraphWriter(text,labels,2)
        writer.add((Token('그는',()),Token('갔다.',())))
        writer.add((Token('왔다.',()),))
        self.assertEqual(text.getvalue(),'그는 갔다. 왔다.\n\n')
        self.assertEqual(len(text.getvalue()),len(labels.getvalue()))
        marks=labels.getvalue().strip()
        self.assertEqual(marks[1],'1')
        self.assertEqual(marks[5],'2')
        self.assertEqual(marks[9],'2')

    def test_context_scores_stay_with_their_word(self):
        @dataclass(frozen=True)
        class Candidate:
            analysis: tuple
            score: float
        a,b=(('하','VV'),),(('하','VX'),)
        pools=((Candidate(a,9),Candidate(b,3)),(Candidate(a,8),Candidate(b,5)))
        model=SimpleNamespace(scale=1,weights={})
        model.proposals=lambda words:(tuple(words),(),pools)
        model.features_for=lambda *_:(((),()),((),()))
        model.ranked=lambda *_:pools
        model.choose=lambda *_:(pools[0][0],pools[1][0])
        _,options=symbolic_options(model,['하','하'])
        self.assertEqual(options[0][1][1],3)
        self.assertEqual(options[1][1][1],5)

    def test_sejong_neural_candidates_preserve_legacy_scores_and_lexical_choice(self):
        @dataclass(frozen=True)
        class Candidate:
            analysis: tuple
        a = Candidate((("묻", "VV"), ("어", "EC")))
        b = Candidate((("물", "VV"), ("어", "EC")))
        c = Candidate((("묻어", "NNG"),))
        pools = ((a, b, c),)
        chart = SimpleNamespace(
            proposal_pools=lambda words: (tuple(words.split() if isinstance(words, str) else words), (), pools),
            select_sentence=lambda *_: (SimpleNamespace(choice=c),))
        ranker = SimpleNamespace(scored_fronts=lambda *_: (((b, 17.0), (a, 9.0)),))
        model = SimpleNamespace(chart=chart, legacy=ranker)
        for text in (["묻어"], "묻어"):
            surfaces, options = symbolic_options(model, text)
            self.assertEqual(surfaces, ("묻어",))
            self.assertEqual(options, (((c.analysis, 17.0), (b.analysis, 17.0), (a.analysis, 9.0)),))

    def test_token_budget_batches_keep_every_sentence(self):
        class Data:
            data=[SimpleNamespace(text=['x']*n) for n in (3,20,1,40,8,2)]
            def __len__(self):
                return len(self.data)
        data=Data()
        batches=sentence_batches(data,1111,3,24)
        self.assertEqual(sorted(i for batch in batches for i in batch),list(range(len(data))))
        for batch in batches:
            self.assertTrue(len(batch)<=3)
            self.assertTrue(sum(len(data.data[i].text) for i in batch)<=24 or len(batch)==1)

    def test_untagged_generation_does_not_load_a_neural_backbone(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            save_json(root/'stanza/penn/morphemes.json.gz',{
                'native_morphemes':[['나서','VV',10],['었','EPF',10],['다','EFN',10]],
                'native_transitions':{'<START>':{'VV':10},'VV':{'EPF':10},'EPF':{'EFN':10},'EFN':{'<END>':10}}})
            model=KMorph('penn',models=root,backend='stanza')
            self.assertEqual(model.generate('나서+었+다').surface,'나섰다')
            self.assertIsNone(model._model)

    def test_both_backends_share_tagged_generation(self):
        for backend in ('kanana','stanza'):
            self.assertEqual(KMorph('penn',backend=backend).generate('나서/VV+었/EPF+다/EFN').surface,'나섰다')


if __name__=='__main__':
    unittest.main()
