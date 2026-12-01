"""Public K-Morph package hierarchy and earlier import compatibility."""

import importlib
import unittest

import k_nlp
from k_nlp.kmorph import kpos, ksurf


class NamespaceTests(unittest.TestCase):
    def test_kmorph_groups_the_two_public_modules(self):
        self.assertIs(k_nlp.kmorph.kpos, kpos)
        self.assertIs(k_nlp.kmorph.ksurf, ksurf)
        self.assertIs(importlib.import_module("k_nlp.kmorph.kpos"), kpos)
        self.assertIs(importlib.import_module("k_nlp.kmorph.ksurf"), ksurf)
        self.assertTrue(hasattr(k_nlp.kmorph, "__path__"))

    def test_earlier_analysis_imports_reuse_the_same_functions(self):
        from k_nlp import kmorph
        self.assertIs(kmorph.analyze, kpos.analyze)
        self.assertIs(kmorph.analyze_sentences, kpos.analyze_sentences)
        self.assertIs(kmorph.clear_cache, kpos.clear_cache)
        self.assertEqual(kmorph.analyze(""), kpos.analyze(""))

    def test_earlier_generation_import_reuses_the_same_function(self):
        previous = importlib.import_module("k_nlp.ksurf")
        self.assertIs(previous.generate, ksurf.generate)
        self.assertIs(previous.SentenceGeneration, ksurf.SentenceGeneration)
        self.assertEqual(previous.generate("나서/VV+었/EP+다/EF").surface, "나섰다")

    def test_analysis_records_work_across_the_two_import_styles(self):
        from k_nlp import kmorph, ksurf as previous
        records = kmorph.analyze("")
        self.assertEqual(ksurf.generate(records).surface, "")
        self.assertEqual(previous.generate(kpos.analyze("")).surface, "")


if __name__ == "__main__":
    unittest.main()
