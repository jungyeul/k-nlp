"""Check that lexical selection uses arguments without target-spelling leakage."""

from pathlib import Path
import tempfile
import unittest

import ksurf
from ksurf.context import realization_context
from ksurf.selection import LexicalEvidence
from ksurf.types import Morpheme
from k_nlp import KMorph


def parse(eojeols):
    return tuple(tuple(Morpheme(f,t) for f,t in word) for word in eojeols)


class ArgumentGenerationTests(unittest.TestCase):
    def test_dative_is_available_beyond_pos_window(self):
        sentence=parse([
            [("선생님","NNG"),("께","JKB")], [("아주","MAG")],
            [("작","VA"),("은","ETM")], [("목소리","NNG"),("로","JKB")],
            [("조심스럽","VA"),("게","EC")], [("묻","VV"),("었","EP"),("다","EF")]])
        context=realization_context(sentence,5)
        self.assertIn(("선생님","DAT"),[(a.head,a.case) for a in context.arguments])
        result=ksurf.restore(sentence[-1],context=context)
        self.assertEqual(result.surface,"물었다")
        self.assertEqual(result.realization_class,"digeut_irregular")

    def test_temporal_modifier_head_does_not_select_lexeme(self):
        sentence=parse([[("나이","NNG"),("를","JKO")],
                        [("묻","VV"),("을","ETM")],[("때","NNG")]])
        context=realization_context(sentence,1)
        self.assertNotIn("때",[a.head for a in context.arguments])
        self.assertEqual(ksurf.restore(sentence[1],context=context).surface,"물을")

    def test_productive_auxiliary_does_not_force_ask(self):
        sentence=parse([[("씨앗","NNG"),("을","JKO")],
                        [("묻","VV"),("어","EC"),("주","VX"),("었","EP"),("다","EF")]])
        result=ksurf.restore(sentence[1],context=realization_context(sentence,1))
        self.assertEqual(result.realization_class,"regular")
        self.assertTrue(result.surface.startswith("묻어"))

    def test_interrogative_content_is_an_argument(self):
        sentence=parse([[("하","VV"),("느냐","EF"),("를","JKO")],
                        [("묻","VV"),("었","EP"),("다","EF")]])
        context=realization_context(sentence,1)
        self.assertIn("QUOT",[a.case for a in context.arguments])
        self.assertEqual(ksurf.restore(sentence[1],context=context).surface,"물었다")

    def test_quoted_predicate_triggers_selection(self):
        sentence=parse([[("이유","NNG"),("를","JKO")],
                        [('"',"SS"),("묻","VV"),("었","EP"),("다","EF")]])
        self.assertTrue(ksurf.disambiguate.needs_context(sentence[1]))
        result=ksurf.restore(sentence[1],context=realization_context(sentence,1))
        self.assertEqual(result.surface,'"물었다')

    def test_sentence_generation_preserves_native_analyses(self):
        for scheme,words in [
            ("sejong",["땅/NNG+에/JKB","씨앗/NNG+을/JKO","묻/VV+었/EP+다/EF"]),
            ("kaist",["땅/ncn+에/jca","씨앗/ncn+을/jco","묻/pvg+었/ep+다/ef"]),
            ("penn",["땅/NNC+에/PAD","씨앗/NNC+을/PCA","묻/VV+었/EPF+다/EFN"]),
        ]:
            with self.subTest(scheme=scheme),tempfile.TemporaryDirectory() as directory:
                result=KMorph(scheme,models=directory).generate_sentence(words)
                self.assertEqual(result[-1].surface,"묻었다")
                self.assertEqual(result[-1].realization_class,"regular")
                self.assertEqual(result[-1].analyses[0],tuple(tuple(p.rsplit("/",1)) for p in words[-1].split("+")))

    def test_probability_features_ignore_target_spelling(self):
        sentence=parse([[("나이","NNG"),("를","JKO")],[("묻","VV"),("었","EP"),("다","EF")]])
        model=LexicalEvidence()
        context=realization_context(sentence,1)
        for _ in range(4): model.update("묻","digeut_irregular",context.arguments,context)
        a=realization_context(sentence,1,["나이를","물었다"])
        b=realization_context(sentence,1,["나이를","묻었다"])
        self.assertEqual(model.components("묻",a.arguments,a),model.components("묻",b.arguments,b))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"evidence.json.gz"
            model.save(path)
            self.assertEqual(LexicalEvidence.load(path).choose("묻",a.arguments,a),"digeut_irregular")

    def test_unseen_argument_keeps_existing_lexical_evidence(self):
        sentence=parse([[("걷","VV"),("어","EC")]])
        model=LexicalEvidence()
        known=realization_context(parse([[("길","NNG"),("을","JKO")],[(m.form,m.pos) for m in sentence[0]]]),1)
        for _ in range(4): model.update("걷","digeut_irregular",known.arguments,known)
        from ksurf.context import Context
        from ksurf.types import Argument
        context=Context(sentence,0,("",),(Argument("돈"),),True,model)
        self.assertEqual(ksurf.restore(sentence[0],context=context).surface,"걷어")

    def test_omitted_arguments_remain_open_without_statistics(self):
        sentence=parse([[("묻","VV"),("었","EP"),("다","EF")]])
        result=ksurf.restore(sentence[0],context=realization_context(sentence,0))
        self.assertIsNone(result.surface)


if __name__=="__main__":
    unittest.main()
