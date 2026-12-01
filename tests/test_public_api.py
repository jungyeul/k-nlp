"""Public sentence API and installed-package behavior."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, PropertyMock

from k_nlp import KMorph, ModelNotFoundError, SentenceAnalysis
from k_nlp.kmorph import kpos, ksurf
from k_nlp.cli import main
from k_nlp.morph.model import TokenAnalysis, save_json


class PublicApiTests(unittest.TestCase):
    def tearDown(self):
        kpos.clear_cache()

    def test_tagged_generation_works_without_models_for_all_schemes(self):
        cases = [
            ("sejong", "나서/VV+었/EP+다/EF", "나섰다"),
            ("kaist", "좋/paa+ㄴ/etm", "좋은"),
            ("penn", "그/NPN+은/PAU", "그는"),
        ]
        with tempfile.TemporaryDirectory() as models:
            for pos, source, expected in cases:
                with self.subTest(pos=pos):
                    result = ksurf.generate(source, pos=pos, models=models)
                    self.assertEqual(result.surface, expected)
                    self.assertEqual(result.pos, pos)
                    self.assertFalse(result.inferred_tags)
                    self.assertEqual(len(result), 1)
                    self.assertEqual(result[0].analyses[0], tuple(tuple(p.rsplit("/", 1)) for p in source.split("+")))

    def test_sentence_context_selects_ask_and_bury(self):
        with tempfile.TemporaryDirectory() as models:
            asked = ksurf.generate("그/NP+는/JX 나이/NNG+를/JKO 묻/VV+었/EP+다/EF", models=models)
            buried = ksurf.generate("땅/NNG+에/JKB 씨앗/NNG+을/JKO 묻/VV+었/EP+다/EF", models=models)
        self.assertEqual(asked.surface, "그는 나이를 물었다")
        self.assertEqual(asked[-1].realization_class, "digeut_irregular")
        self.assertEqual(buried.surface, "땅에 씨앗을 묻었다")
        self.assertEqual(buried[-1].realization_class, "regular")

    def test_generation_does_not_load_an_analysis_backend(self):
        with patch.object(KMorph, "model", new_callable=PropertyMock) as backend:
            backend.side_effect = AssertionError("generation loaded an analysis backend")
            result = ksurf.generate("나서/VV+었/EP+다/EF")
        self.assertEqual(result.surface, "나섰다")

    def test_records_reuse_scheme_and_ignore_observed_spellings(self):
        with tempfile.TemporaryDirectory() as models:
            records = SentenceAnalysis((
                TokenAnalysis("wrong", (("그", "NPN"), ("은", "PAU"))),
                TokenAnalysis("also wrong", (("가", "VV"), ("었", "EPF"), ("다", "EFN"))),
            ), "penn", "kanana", Path(models))
            result = ksurf.generate(records)
        self.assertEqual(result.pos, "penn")
        self.assertEqual(result.surface, "그는 갔다")
        self.assertEqual(records[0].surface, "wrong")
        self.assertEqual(records[:1].pos, "penn")
        self.assertEqual(records[:1].models, records.models)
        with self.assertRaisesRegex(ValueError, "analysis records use"):
            ksurf.generate(records, pos="sejong")
        with self.assertRaisesRegex(ValueError, "already contain POS"):
            ksurf.generate(records, pos=None)

    def test_unresolved_readings_are_not_silently_chosen(self):
        with tempfile.TemporaryDirectory() as models:
            result = ksurf.generate("묻/VV+었/EP+다/EF", models=models)
        self.assertIsNone(result.surface)
        self.assertEqual(result.unresolved, (0,))
        self.assertEqual({r.surface for r in result[0].lexical_readings}, {"묻었다", "물었다"})
        self.assertEqual(result[0].spelling_alternatives, ())

    def test_literal_delimiters_are_supported_with_pairs(self):
        result = ksurf.generate([[("C++", "SL")], [("/", "SP")]])
        self.assertEqual(result.surface, "C++ /")
        self.assertEqual(ksurf.generate([("나서", "VV"), ("었", "EP"), ("다", "EF")]).surface, "나섰다")

    def test_invalid_or_mixed_tag_sequences_have_clear_errors(self):
        for source in ("나서/VV+었+다/EF", "나서/VV++다/EF", "나서/NO_SUCH_TAG"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                ksurf.generate(source)
        with self.assertRaisesRegex(ValueError, "unsupported kaist tag"):
            ksurf.generate("나서/VV+었/EP+다/EF", pos="kaist")
        with self.assertRaisesRegex(ValueError, "pos must be"):
            ksurf.generate("나서/VV", pos="other")
        with self.assertRaisesRegex(ValueError, "pos=None"):
            ksurf.generate("나서+었+다")
        with self.assertRaisesRegex(ValueError, "remove '/POS'"):
            ksurf.generate("나서/VV+었/EP+다/EF", pos=None)
        with self.assertRaisesRegex(ValueError, "at least one"):
            ksurf.generate([TokenAnalysis("unparsed", ())])

    def test_empty_sentences_need_no_models(self):
        self.assertEqual(ksurf.generate("").surface, "")
        self.assertEqual(ksurf.generate([], pos=None).surface, "")
        result = kpos.analyze("", models="/no-model-directory")
        self.assertEqual(len(result), 0)
        self.assertEqual(result.pos, "sejong")

    def test_missing_models_identify_the_operation_and_remedy(self):
        with tempfile.TemporaryDirectory() as models:
            with self.assertRaisesRegex(ModelNotFoundError, "K_NLP_MODELS"):
                kpos.analyze("그는 갔다.", models=models)
            with self.assertRaisesRegex(ModelNotFoundError, "Untagged generation"):
                ksurf.generate("나서+었+다", pos=None, models=models)

    def test_untagged_generation_uses_inventory_and_sentence_context(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pairs = [("그", "NP"), ("는", "JX"), ("나이", "NNG"), ("를", "JKO"),
                     ("묻", "VV"), ("었", "EP"), ("다", "EF")]
            save_json(root / "sejong/native.json.gz", {
                "native_morphemes": [[f, t, 10] for f, t in pairs],
                "native_transitions": {"<START>": {"NP": 10, "NNG": 10, "VV": 10},
                    "NP": {"JX": 10}, "NNG": {"JKO": 10}, "VV": {"EP": 10},
                    "EP": {"EF": 10}, "JX": {"<END>": 10}, "JKO": {"<END>": 10}, "EF": {"<END>": 10}},
            })
            result = ksurf.generate("그+는 나이+를 묻+었+다", pos=None, models=root)
        self.assertEqual(result.surface, "그는 나이를 물었다")
        self.assertTrue(result.inferred_tags)
        self.assertTrue(all(word.inferred_tags for word in result))

    def test_analyze_retains_backend_scheme_and_model_location(self):
        rows = (TokenAnalysis("그는", (("그", "NPN"), ("은", "PAU"))),)
        class Stub:
            def analyze(self, text):
                self.text = text
                return rows
        stub = Stub()
        with tempfile.TemporaryDirectory() as models:
            with patch("k_nlp.kmorph.kpos.model_for", return_value=stub), patch("k_nlp.kmorph.kpos.require_analysis_models"):
                result = kpos.analyze(["그는"], pos="penn", backend="kanana", models=models)
            self.assertEqual(result.models, Path(models).resolve())
        self.assertEqual(result.pos, "penn")
        self.assertEqual(result.backend, "kanana")
        self.assertEqual(tuple(result), rows)
        self.assertEqual(stub.text, ("그는",))
        json.dumps(result.as_dict())

    def test_model_root_environment_is_used(self):
        from k_nlp._runtime import model_for
        with tempfile.TemporaryDirectory() as models, patch.dict(os.environ, {"K_NLP_MODELS": models}):
            self.assertEqual(model_for("sejong").models, Path(models).resolve())

    def test_input_boundaries_are_validated(self):
        with self.assertRaisesRegex(ValueError, "without whitespace"):
            kpos.analyze(["그는 갔다"])
        with self.assertRaises(TypeError):
            kpos.analyze(b"hello")
        with self.assertRaisesRegex(ValueError, "requires backend"):
            kpos.analyze_sentences("그는 갔다.", backend="rules")

    def test_cli_returns_sentence_json_and_reports_missing_models(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(main(["generate", "나서/VV+었/EP+다/EF"]), 0)
        result = json.loads(stream.getvalue())
        self.assertEqual(result["surface"], "나섰다")
        self.assertEqual(result["pos"], "sejong")
        self.assertIn("eojeols", result)
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as models, redirect_stderr(stream), self.assertRaises(SystemExit) as error:
            main(["analyze", "--models", models, "그는 갔다."])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("K_NLP_MODELS", stream.getvalue())
        self.assertNotIn("Traceback", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
