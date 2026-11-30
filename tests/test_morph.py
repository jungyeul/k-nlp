"""Regression checks for native annotation preservation and realization."""

from pathlib import Path
import tempfile
import unittest

from k_nlp import KMorph
from k_nlp.morph.corpus import Token,merge_eojeols,penn_sentences


class MorphTests(unittest.TestCase):
    def test_three_native_tagged_inputs(self):
        for scheme,analysis in (
            ("sejong","나서/VV+었/EP+다/EF"),
            ("kaist","나서/pvg+었/ep+다/ef"),
            ("penn","나서/VV+었/EPF+다/EFN"),
        ):
            self.assertEqual(KMorph(scheme).generate(analysis).surface,"나섰다")

    def test_context_selects_lexical_realization_in_each_scheme(self):
        for scheme,analysis in (
            ("sejong","걷/VV+어/EC"),
            ("kaist","걷/pvg+어/ecs"),
            ("penn","걷/VV+어/ECS"),
        ):
            model=KMorph(scheme)
            self.assertEqual(model.generate(analysis,arguments=["길"]).surface,"걸어")
            self.assertEqual(model.generate(analysis,arguments=["돈"]).surface,"걷어")

    def test_penn_canonical_allomorphs(self):
        model=KMorph("penn")
        for analysis,surface in (
            ("그/NPN+은/PAU","그는"),
            ("하/VV+은/EAN","한"),
            ("모르/VV+는다/EFN","모른다"),
            ("무전망/NNC+이/CO+습니다/EFN","무전망입니다"),
        ):
            result=model.generate(analysis)
            self.assertEqual(result.surface,surface)
            self.assertEqual(result.analyses[0],tuple(tuple(m.rsplit("/",1)) for m in analysis.split("+")))

    def test_penn_particles_after_inflected_hosts(self):
        model = KMorph("penn")
        for analysis, surface in (
            ("대하/VV+어서/ECS+은/PAU", "대해서는"),
            ("위하/VV+어서/ECS+은/PAU", "위해서는"),
            ("학교/NNC+을/PCA", "학교를"),
            ("책/NNC+을/PCA", "책을"),
            ("학교/NNC+이/PCA", "학교가"),
            ("집/NNC+이/PCA", "집이"),
            ("KOTRA/NFW+은/PAU", "KOTRA는"),
            ("1/NNU+으로/PAD", "1로"),
            ('판단/NNC+"/SRQ+을/PCA', '판단"을'),
            ("상원의원/NNC+(/SLQ+애리조나/NPR+)/SRQ+이/PCA", "상원의원(애리조나)이"),
        ):
            with self.subTest(analysis=analysis):
                result = model.generate(analysis)
                self.assertEqual(result.surface, surface)
                self.assertEqual(result.analyses[0], tuple(tuple(m.rsplit("/", 1))
                                 for m in analysis.split("+")))

    def test_penn_past_harmony_and_irregular_stems(self):
        model = KMorph("penn")
        for stem, tag, surface in (
            ("않", "VX", "않았다"), ("받", "VV", "받았다"),
            ("먹", "VV", "먹었다"), ("모르", "VV", "몰랐다"),
            ("기쁘", "VJ", "기뻤다"), ("따르", "VV", "따랐다"),
            ("돕", "VV", "도왔다"), ("고맙", "VJ", "고마웠다"),
            ("괴롭", "VJ", "괴로웠다"), ("하", "VV", "했다"),
            ("만들", "VV", "만들었다"), ("이끌", "VV", "이끌었다"),
        ):
            with self.subTest(stem=stem):
                self.assertEqual(model.generate(f"{stem}/{tag}+었/EPF+다/EFN").surface,
                                 surface)

    def test_penn_eu_ending_allomorphs(self):
        for stem, surface in (("따르", "따르면"), ("살", "살면"),
                              ("받", "받으면"), ("듣", "들으면")):
            with self.subTest(stem=stem):
                self.assertEqual(KMorph("penn").generate(
                    f"{stem}/VV+으면/ECS").surface, surface)

    def test_kaist_bound_endings_preserve_stem_and_past(self):
        model = KMorph("kaist")
        for analysis, surface in (
            ("좋/paa+ㄴ/etm", "좋은"), ("좋/paa+ㄹ/etm", "좋을"),
            ("넣/pvg+ㅁ/etn", "넣음"), ("파랗/paa+ㄴ/etm", "파란"),
            ("살/pvg+ㄴ/etm", "산"), ("살/pvg+ㅁ/etn", "삶"),
            ("끝나/pvg+ㅆ/ep+ㄹ/etm", "끝났을"),
            ("있/paa+ㄴ/etm", "있는"), ("먹/pvg+ㄴ/etm", "먹은"),
            ("가/pvg+ㄴ/etm", "간"), ("가/pvg+는/etm", "가는"),
        ):
            with self.subTest(analysis=analysis):
                self.assertEqual(model.generate(analysis).surface, surface)

    def test_sejong_supplied_allomorphs_are_preserved(self):
        from k_nlp.morph.schemes import realization_pairs
        analysis = (("받", "VV"), ("었", "EP"), ("다", "EF"))
        self.assertEqual(realization_pairs("sejong", analysis), analysis)

    def test_penn_attachment_preserves_native_morphemes(self):
        content=";;01:1: 나는 갔다 ~.\n(S 나/NPN+은/PAU (VP 가/VV+었/EPF+다/EFN) ./SFN)\n"
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"01.k.fid.utf8"
            path.write_text(content)
            sentence_id,rows=next(penn_sentences(path))
        self.assertEqual(sentence_id,"01:1")
        self.assertEqual([row.surface for row in rows],["나는","갔다."])
        self.assertEqual(rows[0].analysis,(("나","NPN"),("은","PAU")))
        self.assertEqual(rows[1].analysis[-1],(".","SFN"))

    def test_ud_merges_only_attached_tokens_for_morphology(self):
        words=(Token("갔다",(("가","pvg"),("었","ep"),("다","ef")),"VERB",False),
               Token(".", ((".","sf"),),"PUNCT",True))
        result=merge_eojeols(words)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].surface,"갔다.")
        self.assertEqual(len(words),2)


if __name__=="__main__":
    unittest.main()
