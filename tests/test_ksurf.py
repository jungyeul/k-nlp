"""Unit tests for the K-SURF library.

Run with `python -m pytest tests/` or `python -m unittest`.
"""

import unicodedata
import unittest

from ksurf import restore, restore_sentence
from ksurf.context import arguments_for
from ksurf.engine import realize_from_strings
from ksurf.labeling import labels_for
from ksurf.types import AMBIGUOUS, RESOLVED


class TestRealization(unittest.TestCase):
    def _surface(self, cmor, cpos):
        return realize_from_strings(cmor, cpos)

    def test_regular_and_irregular_conjugation(self):
        cases = {
            ("먹+어요", "VV+EF"): "먹어요",
            ("춥+어요", "VA+EF"): "추워요",          # ㅂ irregular
            ("듣+어", "VV+EC"): "들어",               # ㄷ irregular
            ("모르+아서", "VV+EC"): "몰라서",          # 르 irregular
            ("낫+아", "VV+EC"): "나아",               # ㅅ irregular
            ("그렇+어", "VA+EC"): "그래",             # ㅎ irregular
            ("쓰+어", "VV+EC"): "써",                 # ㅡ drop
            ("가+았+다", "VV+EP+EF"): "갔다",          # same-vowel deletion
        }
        for (cmor, cpos), want in cases.items():
            self.assertEqual(self._surface(cmor, cpos), want, cmor)

    def test_color_shape_h_irregular(self):
        # These were the NIKL-expansion gaps.
        self.assertEqual(self._surface("동그랗+아요", "VA+EF"), "동그래요")
        self.assertEqual(self._surface("하얗+아", "VA+EC"), "하얘")
        # 좋다 is regular, not ㅎ-irregular.
        self.assertEqual(self._surface("좋+아요", "VA+EF"), "좋아요")

    def test_compound_predicate_spelling(self):
        self.assertEqual(self._surface("자+아+내+었+다", "VV+EC+VX+EP+EF"), "자아냈다")   # preserve
        self.assertEqual(self._surface("들+어+나+았+다", "VV+EC+VX+EP+EF"), "드러났다")   # respell
        self.assertEqual(self._surface("가+아+보+ㄹ", "VV+EC+VX+ETM"), "가볼")            # default
        # 나아오다 is a headword, but 나+아 always drops the vowel: only 나와
        r = restore([("나", "VV"), ("아", "EC"), ("오", "VX"), ("아", "EC")])
        self.assertEqual(r.surface, "나와")
        self.assertNotIn("나아와", r.alternatives)
        self.assertNotIn("나오아", r.alternatives)       # 오다 always fuses
        # A registered compound keeps its linking vowel: 피어나다, not 펴나다
        r = restore([("피", "VV"), ("어", "EC"), ("나", "VX"), ("았", "EP"), ("다", "EF")])
        self.assertEqual(r.surface, "피어났다")
        self.assertEqual(r.alternatives, ())
        # ...and its headword spells the stem: no 까이어나다 from 깨다~까이다
        r = restore([("깨", "VV"), ("어", "EC"), ("나", "VX"), ("았", "EP"), ("다", "EF")])
        self.assertEqual(set(r.alternatives) | {r.surface}, {"깨났다", "깨어났다"})

    def test_bonmal_junmal_pairs(self):
        # The registered 준말 spelling, not the stem with 어 dropped (더디지다)
        r = restore([("더디", "VA"), ("어", "EC"), ("지", "VX"), ("었", "EP"), ("다", "EF")])
        self.assertNotIn("더디졌다", r.alternatives)
        self.assertIn("더디어졌다", r.alternatives)
        # 거두다 is the 본말 of 걷다 收 (regular), never 걷다 步: 걷었다, not 걸었다
        r = restore([("거두", "VV"), ("었", "EP"), ("다", "EF")])
        self.assertIn("걷었다", r.alternatives)
        self.assertNotIn("걸었다", r.alternatives)

    def test_conjoining_jamo_input_is_nfc(self):
        # Kiwi emits conjoining jamo (ᆫ U+11AB); output must match the ㄴ form
        # and be NFC.
        composed = self._surface("세계+적+이+ᆫ", "NNG+XSN+VCP+ETM")
        compatible = self._surface("세계+적+이+ㄴ", "NNG+XSN+VCP+ETM")
        self.assertEqual(composed, "세계적인")
        self.assertEqual(composed, compatible)
        self.assertEqual(composed, unicodedata.normalize("NFC", composed))


class TestRestore(unittest.TestCase):
    def test_alternatives_are_variants(self):
        r = restore([("것", "NNB"), ("이", "VCP"), ("ㄴ데", "EC")])
        self.assertEqual(r.surface, "건데")
        self.assertIn("것인데", r.alternatives)

    def test_argument_disambiguation(self):
        walk = restore([("걷", "VV"), ("어", "EC")], ["길"])
        self.assertEqual(walk.surface, "걸어")
        self.assertEqual(walk.status, RESOLVED)
        self.assertIn("걷다", walk.lexeme)

    def test_ambiguous_without_argument(self):
        # With no evidence nothing is chosen: no frequency default, and the
        # competing surfaces are only visible in `readings`.
        r = restore([("걷", "VV"), ("어", "EC")])
        self.assertEqual(r.status, AMBIGUOUS)
        self.assertIsNone(r.surface)
        self.assertEqual(r.alternatives, ())
        self.assertEqual({rd.surface for rd in r.readings}, {"걸어", "걷어"})

    def test_readings_that_realize_alike_fix_the_surface(self):
        r = restore([("이르", "VV"), ("ㄹ", "ETM")])
        self.assertEqual(r.status, AMBIGUOUS)
        self.assertEqual(r.surface, "이를")

    def test_argument_flips_the_reading(self):
        r = restore([("걷", "VV"), ("었", "EP"), ("다", "EF")],
                    arguments=[("빨래", "ACC")])
        self.assertEqual(r.surface, "걷었다")

    def test_continuation_identifies_the_compound(self):
        r = restore([("걷", "VV"), ("어", "EC"), ("차", "VV"), ("아", "EC")])
        self.assertEqual(r.surface, "걷어차")
        self.assertEqual(r.realization_class, "regular")

    def test_judged_noun_decides_when_the_resources_are_silent(self):
        r = restore([("걷", "VV"), ("어서", "EC")], ["관광지"])
        self.assertEqual(r.surface, "걸어서")
        self.assertIn("judged noun 관광지", r.explanation)


class TestSentence(unittest.TestCase):
    def test_restore_sentence_joins_the_eojeols(self):
        text = restore_sentence([
            [("나", "NP"), ("는", "JX")],
            [("학교", "NNG"), ("에", "JKB")],
            [("가", "VV"), ("았", "EP"), ("다", "EF")],
        ])
        self.assertEqual(text, "나는 학교에 갔다")

    def test_restore_sentence_resolves_ambiguity_from_neighbours(self):
        buried = restore_sentence([
            [("땅", "NNG"), ("에", "JKB")],
            [("씨앗", "NNG"), ("을", "JKO")],
            [("묻", "VV"), ("었", "EP"), ("다", "EF")],
        ])
        asked = restore_sentence([
            [("이유", "NNG"), ("를", "JKO")],
            [("묻", "VV"), ("었", "EP"), ("다", "EF")],
        ])
        self.assertEqual(buried, "땅에 씨앗을 묻었다")
        self.assertEqual(asked, "이유를 물었다")

    def test_restore_sentence_reads_a_topic_as_a_frame_signal(self):
        # 묻다03 問 takes …에 대하여 for …을 (표준국어대사전 문법란)
        text = restore_sentence([
            [("이", "MM")],
            [("점", "NNG"), ("에", "JKB")],
            [("대하", "VV"), ("아", "EC")],
            [("많이", "MAG")],
            [("묻", "VV"), ("었", "EP"), ("지요", "EF"), (".", "SF")],
        ])
        self.assertEqual(text, "이 점에 대해 많이 물었지요.")

    def test_only_adverbial_daehae_marks_a_topic(self):
        # 에 대한 modifies the noun after it, not the predicate
        args = arguments_for([("사건+에", "NNG+JKB"), ("대하+ㄴ", "VV+ETM"),
                              ("기억+을", "NNG+JKO"), ("묻+었+다", "VV+EP+EF")], 3)
        self.assertNotIn("ABOUT", {a.case for a in args})

    def test_restore_sentence_reads_sentence_cues(self):
        text = restore_sentence([
            [("역", "NNG"), ("까지", "JX")],
            [("걷", "VV"), ("어서", "EC")],
            [("가", "VV"), ("았", "EP"), ("다", "EF")],
        ])
        self.assertEqual(text, "역까지 걸어서 갔다")

    def test_judged_nouns_overrule_a_judged_following_verb(self):
        # 나오다 is judged 問, but 사진 and 속 point to 染/埋 (묻어)
        text = restore_sentence([
            [("사진", "NNG")],
            [("속", "NNG"), ("에서", "JKB"), ("는", "JX")],
            [("행복", "NNG"), ("하", "XSA"), ("ㅁ", "ETN"), ("이", "JKS")],
            [("묻", "VV"), ("어", "EC")],
            [("나오", "VV"), ("았", "EP"), ("다", "EF")],
        ])
        self.assertEqual(text, "사진 속에서는 행복함이 묻어 나왔다")

    def test_restore_sentence_writes_an_open_ambiguity_as_its_candidates(self):
        self.assertEqual(restore_sentence([[("걷", "VV"), ("어서", "EC")]]), "걷어서/걸어서")


class TestLabels(unittest.TestCase):
    def test_labels_describe_the_alternation(self):
        self.assertIn("ㅂ 불규칙", labels_for("아쉽+운+것+ㄹ", "VA+ETM+NNG+JKO", "아쉬운걸"))
        self.assertIn("것 준말", labels_for("아쉽+운+것+ㄹ", "VA+ETM+NNG+JKO", "아쉬운걸"))
        self.assertIn("조사 축약", labels_for("빼+고는", "VV+EC", "빼곤"))
        self.assertIn("ㅣ 탈락", labels_for("신문+이+이든", "NNG+VCP+EC", "신문이든"))
        # Regular concatenation carries no label.
        self.assertEqual(labels_for("책+은", "NNG+JX", "책은"), [])


if __name__ == "__main__":
    unittest.main()
