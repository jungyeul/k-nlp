"""Model downloads, integrity checks, and working-directory-independent use."""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch

import k_nlp
from k_nlp import ModelDownloadError, download
from k_nlp.kmorph import kpos, ksurf
from k_nlp.cli import main
from k_nlp._model_paths import models_root


def archive(path, *, changed=False, unsafe=None, omit=None, backend="rules"):
    pairs = [["나서", "VV", 10], ["었", "EP", 10], ["다", "EF", 10]]
    native = {"native_morphemes": pairs,
              "native_transitions": {"<START>": {"VV": 10}, "VV": {"EP": 10},
                                     "EP": {"EF": 10}, "EF": {"<END>": 10}}}
    if changed:
        native["native_morphemes"][0][2] = 99
    data = {}
    if backend == "rules":
        for pos in ("sejong", "kaist", "penn"):
            for name in ("native", "counts", "upos"):
                import gzip
                value = native if name == "native" else {}
                data[f"models/{pos}/{name}.json.gz"] = gzip.compress(json.dumps(value).encode(), mtime=0)
    else:
        for pos in ("sejong", "kaist", "penn"):
            for name in ("config.json", "calibration.json", "adapter.pt"):
                data[f"models/kanana/{pos}/{name}"] = b"test adapter" if name.endswith(".pt") else b"{}"
    if omit:
        del data[omit]
    manifest = {"files": [{"path": name, "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                          for name, payload in data.items()]}
    with tarfile.open(path, "w:gz") as stream:
        for name, payload in {**data, "models/manifest.json": json.dumps(manifest).encode()}.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            stream.addfile(info, io.BytesIO(payload))
        if unsafe:
            info = tarfile.TarInfo(unsafe)
            info.size = 1
            stream.addfile(info, io.BytesIO(b"x"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def server(payload, *, content_length=True):
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            self.send_response(200)
            if content_length:
                self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass
    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{http.server_port}/models.tar.gz", calls
    finally:
        http.shutdown()
        worker.join()
        http.server_close()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()
        self.bundle = self.root / "release.tar.gz"
        self.sha = archive(self.bundle)
        self.models = self.root / "cache/models"
        self.catalog = {"rules": {"sha256": self.sha, "url": None, "local_path": "missing-release.tar.gz"},
                        "kanana": {"sha256": self.sha, "url": None, "local_path": "missing-neural.tar.gz"}}
        self.mock = patch("k_nlp.downloads._catalog", return_value=self.catalog)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.addCleanup(kpos.clear_cache)

    def test_local_archive_is_installed_once_and_reused(self):
        result = download(source=self.bundle, models=self.models)
        self.assertEqual(result, self.models)
        for pos in ("sejong", "kaist", "penn"):
            self.assertTrue((result / pos / "native.json.gz").is_file())
        self.bundle.unlink()
        self.assertEqual(download(models=self.models), self.models)

    def test_no_argument_download_fetches_configured_url_and_caches_it(self):
        with server(self.bundle.read_bytes()) as (url, calls), patch.dict(os.environ, {"K_NLP_HOME": str(self.root / "home")}):
            self.catalog["rules"]["url"] = url
            with patch.dict(os.environ):
                os.environ.pop("K_NLP_MODELS", None)
                first = download()
                second = download()
            self.assertEqual(first, self.root / "home/models")
            self.assertEqual(first, second)
            self.assertEqual(calls, ["/models.tar.gz"])

    def test_remote_progress_reaches_total_on_stderr_and_cache_is_quiet(self):
        output, progress = io.StringIO(), io.StringIO()
        with server(self.bundle.read_bytes()) as (url, _):
            with redirect_stdout(output), redirect_stderr(progress):
                download(source=url, models=self.models)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Downloading models.tar.gz", progress.getvalue())
        self.assertIn("100%", progress.getvalue())
        cached = io.StringIO()
        with redirect_stderr(cached):
            download(models=self.models)
        self.assertEqual(cached.getvalue(), "")

    def test_remote_progress_can_be_disabled(self):
        progress = io.StringIO()
        with server(self.bundle.read_bytes()) as (url, _), redirect_stderr(progress):
            download(source=url, models=self.models, progress=False)
        self.assertEqual(progress.getvalue(), "")

    def test_progress_without_content_length_still_counts_bytes(self):
        progress = io.StringIO()
        with server(self.bundle.read_bytes(), content_length=False) as (url, _), redirect_stderr(progress):
            download(source=url, models=self.models)
        self.assertIn("Downloading models.tar.gz", progress.getvalue())
        self.assertNotIn("100%", progress.getvalue())
        self.assertIn("B", progress.getvalue())
        self.assertTrue((self.models / "sejong/native.json.gz").is_file())

    def test_cli_no_progress_keeps_json_output_clean(self):
        output, progress = io.StringIO(), io.StringIO()
        with server(self.bundle.read_bytes()) as (url, _):
            with redirect_stdout(output), redirect_stderr(progress):
                code = main(["download", "--source", url, "--models", str(self.models),
                             "--sha256", self.sha, "--no-progress"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["models"], str(self.models))
        self.assertEqual(progress.getvalue(), "")

    def test_cache_location_is_shared_by_tag_inference_and_legacy_api(self):
        with patch.dict(os.environ, {"K_NLP_HOME": str(self.root / "home")}):
            with patch.dict(os.environ):
                os.environ.pop("K_NLP_MODELS", None)
                download(source=self.bundle)
                result = ksurf.generate("나서+었+다", pos=None)
                self.assertEqual(result.surface, "나섰다")
                self.assertEqual(k_nlp.KMorph().models, models_root())

    def test_wrong_archive_checksum_keeps_existing_data(self):
        sentinel = self.models / "keep.txt"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ModelDownloadError, "SHA-256"):
            download(source=self.bundle, models=self.models, sha256="0" * 64)
        self.assertEqual(sentinel.read_text(), "keep")
        self.assertFalse((self.models / "sejong").exists())

    def test_unsafe_archive_path_is_rejected(self):
        sha = archive(self.bundle, unsafe="models/../../escaped.txt")
        with self.assertRaisesRegex(ModelDownloadError, "unsafe"):
            download(source=self.bundle, models=self.models, sha256=sha)
        self.assertFalse((self.root / "escaped.txt").exists())
        self.assertFalse((self.models / "sejong").exists())

    def test_missing_model_file_is_rejected_before_installation(self):
        sha = archive(self.bundle, omit="models/penn/counts.json.gz")
        with self.assertRaisesRegex(ModelDownloadError, "missing required"):
            download(source=self.bundle, models=self.models, sha256=sha)
        self.assertFalse((self.models / "sejong").exists())

    def test_failed_install_rolls_back_other_corpus_directories(self):
        old = self.models / "penn/native.json.gz"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"custom model")
        with self.assertRaisesRegex(ModelDownloadError, "force=True"):
            download(source=self.bundle, models=self.models)
        self.assertFalse((self.models / "kaist").exists())
        self.assertEqual(old.read_bytes(), b"custom model")
        self.assertFalse((self.models / ".downloads/rules.json").exists())

    def test_changing_existing_models_requires_force(self):
        download(source=self.bundle, models=self.models)
        saved = (self.models / "sejong/native.json.gz").read_bytes()
        sha = archive(self.bundle, changed=True)
        with self.assertRaisesRegex(ModelDownloadError, "force=True"):
            download(source=self.bundle, models=self.models, sha256=sha)
        self.assertEqual((self.models / "sejong/native.json.gz").read_bytes(), saved)
        download(source=self.bundle, models=self.models, sha256=sha, force=True)
        self.assertNotEqual((self.models / "sejong/native.json.gz").read_bytes(), saved)

    def test_offline_mode_never_fetches_remote_models(self):
        with patch.dict(os.environ, {"K_NLP_OFFLINE": "1"}):
            with self.assertRaisesRegex(ModelDownloadError, "K_NLP_OFFLINE"):
                download(source="https://example.invalid/models.tar.gz", models=self.models)
            self.assertEqual(download(source=self.bundle, models=self.models), self.models)

    def test_public_url_missing_has_actionable_message(self):
        with self.assertRaisesRegex(ModelDownloadError, "Zenodo"):
            download(models=self.models)

    def test_cli_download_installs_models_and_reports_location(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["download", "--source", str(self.bundle), "--models", str(self.models), "--sha256", self.sha]), 0)
        self.assertEqual(json.loads(output.getvalue())["models"], str(self.models))

    def test_cached_adapter_download_recovers_missing_symbolic_files(self):
        import shutil
        rules_payload = self.bundle.read_bytes()
        download(source=self.bundle, models=self.models)
        sha = archive(self.bundle, backend="kanana")
        self.catalog["kanana"]["sha256"] = sha
        download(backend="kanana", source=self.bundle, models=self.models, sha256=sha, backbone=False)
        shutil.rmtree(self.models / "sejong")
        with server(rules_payload) as (url, calls), patch("k_nlp.downloads._backbone") as backbone:
            self.catalog["rules"]["url"] = url
            output = io.StringIO()
            with redirect_stderr(output):
                download(backend="kanana", models=self.models, progress=False)
            self.assertEqual(output.getvalue(), "")
            self.assertTrue((self.models / "sejong/native.json.gz").is_file())
            self.assertEqual(calls, ["/models.tar.gz"])
            backbone.assert_called_once_with(self.models)

    def test_adapter_download_restores_missing_sejong_without_replacing_other_models(self):
        import shutil
        download(source=self.bundle, models=self.models)
        sha = archive(self.bundle, backend="kanana")
        download(backend="kanana", source=self.bundle, models=self.models, sha256=sha, backbone=False)
        shutil.rmtree(self.models / "kanana/sejong")
        note = self.models / "kanana/penn/user-note.txt"
        note.write_text("keep")
        download(backend="kanana", source=self.bundle, models=self.models, sha256=sha, backbone=False)
        self.assertTrue((self.models / "kanana/sejong/adapter.pt").is_file())
        self.assertEqual(note.read_text(), "keep")

    def test_adapter_install_preserves_symbolic_resources(self):
        download(source=self.bundle, models=self.models)
        original = (self.models / "sejong/native.json.gz").read_bytes()
        sha = archive(self.bundle, backend="kanana")
        download(backend="kanana", source=self.bundle, models=self.models, sha256=sha, backbone=False)
        self.assertEqual((self.models / "sejong/native.json.gz").read_bytes(), original)
        self.assertTrue((self.models / "kanana/penn/adapter.pt").exists())


if __name__ == "__main__":
    unittest.main()
