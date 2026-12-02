"""Download and install versioned K-NLP model resources."""

from __future__ import annotations

from contextlib import closing
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import ssl
import tarfile
import tempfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ._model_paths import models_root
from ._version import __version__

_MAX_BYTES = 8 * 1024 ** 3


class ModelDownloadError(ValueError):
    """A model release could not be obtained, verified, or installed."""


def _catalog():
    return json.loads(files("k_nlp").joinpath("_model_releases.json").read_text(encoding="utf-8"))


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ModelDownloadError(f"unsafe model archive path: {name!r}")
    if not path.parts or path.parts[0] != "models":
        raise ModelDownloadError("model archive entries must be inside models/")
    return Path(*path.parts[1:])


def _required(backend):
    if backend == "rules":
        return [f"{pos}/{name}.json.gz" for pos in ("sejong", "kaist", "penn")
                for name in ("native", "counts", "upos")]
    return [f"kanana/{pos}/{name}" for pos in ("sejong", "kaist", "penn")
            for name in ("config.json", "calibration.json", "adapter.pt")]


def _cached(root, backend, checksum):
    marker = root / ".downloads" / (backend + ".json")
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        return (record["sha256"] == checksum
                and all((root / p).is_file() for p in _required(backend))
                and all(_digest(root / _relative(item["path"])) == item["sha256"]
                        for item in record["manifest"]["files"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _source(release, source):
    if source is not None:
        return source
    if release.get("url"):
        return release["url"]
    for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
        candidate = base / release["local_path"]
        if candidate.is_file():
            return candidate
    raise ModelDownloadError(
        "The public model URL is not configured yet. Once the Zenodo record "
        "is published its file URL must be added to _model_releases.json. "
        "For a local release use k_nlp.download(source='/path/to/model.tar.gz')."
    )


def _obtain(source, target, *, progress=True, label=None):
    value = str(source)
    scheme = urlparse(value).scheme.lower()
    if scheme in {"http", "https"}:
        if os.getenv("K_NLP_OFFLINE", "0") == "1":
            raise ModelDownloadError("K_NLP_OFFLINE=1 prevents model downloads; use a local archive or cached models")
        import certifi
        from tqdm.auto import tqdm
        context = ssl.create_default_context(cafile=certifi.where())
        request = Request(value, headers={"User-Agent": f"k_nlp/{__version__} (+https://github.com/jungyeul/k-nlp)"})
        with closing(urlopen(request, timeout=60, context=context)) as stream, target.open("wb") as out:
            header = stream.headers.get("Content-Length")
            length = int(header) if header else None
            if length is not None and length > _MAX_BYTES:
                raise ModelDownloadError("model archive exceeds the supported download size")
            name = label or Path(urlparse(value).path).name or "model archive"
            with tqdm(total=length, desc=f"Downloading {name}", unit="B",
                      unit_scale=True, unit_divisor=1024, dynamic_ncols=True,
                      mininterval=0.2, miniters=1, disable=not progress) as bar:
                size = 0
                for chunk in iter(lambda: stream.read(64 * 1024), b""):
                    size += len(chunk)
                    if size > _MAX_BYTES:
                        raise ModelDownloadError("model archive exceeds the supported download size")
                    out.write(chunk)
                    bar.update(len(chunk))
    elif scheme and not Path(value).is_file():
        raise ModelDownloadError("source must be a local archive or an HTTP(S) download URL")
    else:
        shutil.copyfile(Path(source).expanduser(), target)


def _unpack(archive, staging, backend):
    size, seen = 0, set()
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            relative = _relative(member.name)
            if member.name in seen:
                raise ModelDownloadError("model archive contains duplicate paths")
            seen.add(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise ModelDownloadError("model archives cannot contain links or special files")
            size += member.size
            if size > _MAX_BYTES:
                raise ModelDownloadError("expanded model archive exceeds the supported size")
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with closing(source.extractfile(member)) as stream, target.open("wb") as out:
                shutil.copyfileobj(stream, out)
    try:
        manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
        entries = manifest["files"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("empty file manifest")
        allowed = {"sejong", "kaist", "penn", "realization"} if backend == "rules" else {"kanana"}
        for item in entries:
            relative = _relative(item["path"])
            if not relative.parts or relative.parts[0] not in allowed:
                raise ValueError("unexpected model directory")
            path = staging / relative
            if not path.is_file() or path.stat().st_size != item["size"] or _digest(path) != item["sha256"]:
                raise ValueError(f"model file checksum mismatch: {relative}")
        expected = {_relative(item["path"]).as_posix() for item in entries}
        if len(expected) != len(entries):
            raise ValueError("duplicate file in model manifest")
        actual = {p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()}
        if actual - expected - {"manifest.json", "README.txt"}:
            raise ValueError("model archive contains files outside its manifest")
        for name in _required(backend):
            if not (staging / name).is_file():
                raise ValueError(f"missing required model file: {name}")
        if any(p.is_dir() and p.name not in allowed for p in staging.iterdir()):
            raise ValueError("unexpected model directory")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ModelDownloadError(f"invalid model release: {error}") from error
    return manifest


def _install(payload, root, manifest, backend, checksum, force):
    root.mkdir(parents=True, exist_ok=True)
    backups, installed = [], []
    try:
        sources = (payload / "kanana").iterdir() if backend == "kanana" else payload.iterdir()
        for source in sorted(sources):
            if not source.is_dir():
                continue
            relative = source.relative_to(payload)
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            entries = [item for item in manifest["files"]
                       if _relative(item["path"]).parts[:len(relative.parts)] == relative.parts]
            if target.exists() and not force:
                if all((root / _relative(item["path"])).is_file()
                       and _digest(root / _relative(item["path"])) == item["sha256"] for item in entries):
                    continue
                raise ModelDownloadError(f"existing models differ at {target}; use force=True to replace them")
            if target.exists():
                backup = payload.parent / (source.name + ".backup")
                target.replace(backup)
                backups.append((backup, target))
            source.replace(target)
            installed.append(target)
        marker = root / ".downloads" / (backend + ".json")
        marker.parent.mkdir(exist_ok=True)
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps({"sha256": checksum, "manifest": manifest}, indent=2), encoding="utf-8")
        temporary.replace(marker)
    except Exception:
        for target in reversed(installed):
            shutil.rmtree(target)
        for backup, target in reversed(backups):
            backup.replace(target)
        raise


def _backbone(root):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ImportError("Kanana needs optional dependencies: python3 -m pip install 'korean_nlp[kanana]'") from error
    manifest = json.loads((root / ".downloads/kanana.json").read_text())["manifest"]
    for info in manifest["backbones"]:
        snapshot_download(info["model"], revision=info["revision"],
                          local_files_only=os.getenv("K_NLP_OFFLINE", "0") == "1")


def download(*, backend="rules", models=None, source=None, sha256=None, force=False, backbone=True, progress=True):
    """Install models once; inference finds the cache automatically.

    download() installs the Sejong, KAIST, and Penn symbolic resources for
    analysis and generation. backend='kanana' additionally installs the
    Sejong/KAIST/Penn adapters and obtains their pinned base from Hugging
    Face (install korean_nlp[kanana] first). backbone=False skips that base download.

    source can override the release URL with a local archive or HTTP(S) URL.
    A pinned SHA-256 and per-file manifest are checked before installation.
    Existing different model directories require force=True. models overrides
    the normal user cache location; pass the same root to inference.

    progress=False hides archive transfer bars. The optional Hugging Face
    base download uses its own progress settings (HF_HUB_DISABLE_PROGRESS_BARS).
    Returns the installed model root. Repeated calls reuse verified files
    without displaying a transfer bar.
    """
    catalog = _catalog()
    if backend not in {"rules", "kanana"}:
        raise ValueError("backend must be 'rules' or 'kanana'")
    release = catalog[backend]
    checksum = (sha256 or release["sha256"]).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("sha256 must contain 64 hexadecimal characters")
    root = models_root(models)
    if not force and _cached(root, backend, checksum):
        if backend == "kanana":
            if not all((root / path).is_file() for path in _required("rules")):
                download(models=root, progress=progress)
            if backbone:
                _backbone(root)
        return root
    selected = _source(release, source)
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".k-nlp-download-", dir=root.parent) as directory:
            work = Path(directory)
            archive = work / "release.tar.gz"
            _obtain(selected, archive, progress=progress, label=release.get("filename"))
            if _digest(archive) != checksum:
                raise ModelDownloadError("model archive SHA-256 mismatch; no models were installed")
            payload = work / "payload"
            payload.mkdir()
            manifest = _unpack(archive, payload, backend)
            _install(payload, root, manifest, backend, checksum, force)
    except ModelDownloadError:
        raise
    except (OSError, tarfile.TarError) as error:
        raise ModelDownloadError(f"model installation failed: {error}") from error
    from ._runtime import clear_cache
    clear_cache()
    if backend == "kanana":
        if not all((root / path).is_file() for path in _required("rules")):
            download(models=root, progress=progress)
        if backbone:
            _backbone(root)
    return root
