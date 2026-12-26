"""Local model catalog and resumable downloader.

Downloads happen only when the user asks. Files land in ``<data>/models``;
models already present in the standard Hugging Face cache are reused as-is.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import httpx

from . import __version__

CAPTION_MODELS = [
    {"id": "Qwen/Qwen3-VL-4B-Instruct", "label": "Qwen3-VL 4B", "size_gb": 8.9,
     "vram": "≈10 GB bf16 · ≈4 GB 4-bit", "recommended": True,
     "notes": "Start here for a mix of whole-object views and detail shots."},
    {"id": "Qwen/Qwen3-VL-8B-Instruct", "label": "Qwen3-VL 8B", "size_gb": 17.5,
     "vram": "≈18 GB bf16 · ≈7 GB 4-bit", "recommended": False,
     "notes": "Try this larger model if smaller models miss details. Auto quantization depends on free VRAM."},
    {"id": "Qwen/Qwen3-VL-2B-Instruct", "label": "Qwen3-VL 2B", "size_gb": 4.3,
     "vram": "≈5 GB bf16 · ≈2 GB 4-bit", "recommended": False,
     "notes": "Smallest download and lowest estimated VRAM requirement."},
]

SUBJECT_MODEL = {"id": "facebook/dinov2-small", "size_mb": 88}
SUBJECT_DETECTOR = {"id": "IDEA-Research/grounding-dino-tiny", "size_mb": 690}
SUBJECT_MODELS = (SUBJECT_MODEL, SUBJECT_DETECTOR)
SUBJECT_EMBEDDING = f"{SUBJECT_MODEL['id']}:cls:{SUBJECT_DETECTOR['id']}:visible-box-v1"


def subject_query(class_word: str) -> str:
    """Grounding DINO prompt: a lower-case phrase ending in a period."""
    return " ".join(str(class_word or "").lower().split()).strip(" .") + "."


def subject_embedding(class_word: str) -> str:
    return f"{SUBJECT_EMBEDDING}:{subject_query(class_word)}"


# Only root-level data files used by the built-in Transformers loaders.
# A filename from a remote tree or shard index is never a local path.
MODEL_FILE = re.compile(r"[\w-][\w.+-]*\.(?:json|safetensors|model|txt|jinja|tiktoken)", re.I)
HF = "https://huggingface.co"


def slug(repo_id: str) -> str:
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo_id):
        raise ValueError("Model id must look like 'organization/name'.")
    return repo_id.replace("/", "__")


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return home / "hub"


def hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    path = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token"
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def _complete_model_dir(path: Path, *, installing=False) -> bool:
    """Reject interrupted installs, missing shards and empty weight files."""
    def usable(file):
        return file.is_file() and file.stat().st_size > 0

    try:
        if not installing and (path / ".incomplete").exists():
            return False
        if not (path / "config.json").is_file() or not isinstance(json.loads((path / "config.json").read_text()), dict):
            return False
        index = path / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_text())["weight_map"]
            if not isinstance(mapping, dict) or not mapping:
                return False
            return all(isinstance(name, str) and MODEL_FILE.fullmatch(name) and name.endswith(".safetensors")
                       and usable(path / name) for name in set(mapping.values()))
        return any(usable(file) and not re.search(r"-\d+-of-\d+\.safetensors$", file.name)
                   for file in path.glob("*.safetensors"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def find_local_model(data_dir: Path, repo_id: str, kind: str = "caption") -> Path | None:
    own = data_dir / "models" / kind / slug(repo_id)
    if _complete_model_dir(own):
        return own
    cache = hf_cache_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if cache.is_dir():
        for snapshot in sorted(cache.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if _complete_model_dir(snapshot):
                return snapshot
    return None


def resolve_caption_model(data_dir: Path, settings: dict) -> Path:
    explicit = (settings.get("caption_model_path") or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if not _complete_model_dir(path):
            raise ValueError(f"No complete model (config.json + safetensors) found at {path}.")
        return path
    repo = settings.get("caption_model") or CAPTION_MODELS[0]["id"]
    path = find_local_model(data_dir, repo)
    if path is None:
        raise ValueError(f"The caption model {repo} is not downloaded yet. Open Settings & models to download it, "
                         "or switch to an OpenAI-compatible local server.")
    return path


def subject_models_installed(data_dir: Path) -> bool:
    return all(find_local_model(data_dir, m["id"], "subject") is not None for m in SUBJECT_MODELS)


def resolve_subject_model(data_dir: Path) -> tuple[Path, Path]:
    """(embedder, detector) folders."""
    paths = [find_local_model(data_dir, m["id"], "subject") for m in SUBJECT_MODELS]
    if None in paths:
        size = sum(m["size_mb"] for m, p in zip(SUBJECT_MODELS, paths) if p is None)
        raise ValueError(f"The object matching models ({' + '.join(m['id'] for m in SUBJECT_MODELS)}; {size} MB to go) are "
                         "not downloaded yet. Download them in Settings & models → Object matching.")
    return paths[0], paths[1]


def download_subject_models(data_dir: Path, ctx) -> dict:
    """Both subject models in one task; complete files are skipped, partial ones resume."""
    pending = [m["id"] for m in SUBJECT_MODELS if find_local_model(data_dir, m["id"], "subject") is None]
    return _download_models(data_dir, pending, ctx, "subject")


class DownloadState:
    """Progress shared with the API while a download task runs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active: dict[str, dict] = {}

    def set(self, key, **values):
        with self.lock:
            self.active.setdefault(key, {}).update(values)

    def clear(self, key):
        with self.lock:
            self.active.pop(key, None)

    def get(self, key):
        with self.lock:
            return dict(self.active.get(key, {}))


downloads = DownloadState()


def catalog(data_dir: Path, settings: dict) -> dict:
    models = []
    entries = list(CAPTION_MODELS)
    custom = settings.get("caption_model")
    if custom and not any(m["id"] == custom for m in entries):
        entries.append({"id": custom, "label": custom.split("/")[-1], "size_gb": None, "vram": "",
                        "notes": "Custom model.", "recommended": False})
    for entry in entries:
        path = find_local_model(data_dir, entry["id"])
        local = data_dir / "models" / "caption" / slug(entry["id"])
        models.append({**entry, "installed": path is not None, "path": str(path) if path else None,
                       "managed": path == local and not local.is_symlink(),
                       "partial": local.is_dir() and path is None,
                       "selected": settings.get("caption_model") == entry["id"],
                       "download": downloads.get(entry["id"]) or None})
    return {"caption": models,
            "subject": {"id": " + ".join(m["id"] for m in SUBJECT_MODELS),
                        "size_mb": sum(m["size_mb"] for m in SUBJECT_MODELS),
                        "installed": subject_models_installed(data_dir),
                        "download": next((downloads.get(m["id"]) for m in SUBJECT_MODELS if downloads.get(m["id"])),
                                         None)}}


def _client(token: str | None) -> httpx.Client:
    headers = {"User-Agent": f"AutoLoRA-Studio/{__version__}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    # httpx drops Authorization when a redirect leaves the original host (CDN).
    return httpx.Client(headers=headers, follow_redirects=True, timeout=httpx.Timeout(30, read=120))


def list_repo_files(repo_id: str, token: str | None = None, client: httpx.Client | None = None) -> list[dict]:
    slug(repo_id)  # validate even when called outside the downloader
    own = client is None
    client = client or _client(token)
    try:
        response = client.get(f"{HF}/api/models/{repo_id}/tree/main")
        if response.status_code in (401, 403):
            raise ValueError(f"{repo_id} is gated. Accept its license on huggingface.co and log in with "
                             "`hf auth login` (or set HF_TOKEN), then retry.")
        if response.status_code == 404:
            raise ValueError(f"{repo_id} was not found on Hugging Face.")
        response.raise_for_status()
        entries = response.json()
        if not isinstance(entries, list):
            raise ValueError("Unexpected response from the model repository.")
    finally:
        if own:
            client.close()
    files = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        name = entry.get("path")
        if not isinstance(name, str) or not MODEL_FILE.fullmatch(name):
            continue
        if name.casefold().startswith(("readme", "license")):
            continue
        if name.casefold() in seen:
            raise ValueError(f"Duplicate model filename: {name}.")
        seen.add(name.casefold())
        lfs = entry.get("lfs") or {}
        if not isinstance(lfs, dict):
            raise ValueError(f"Invalid file metadata for {name}.")
        size = lfs.get("size", entry.get("size", 0))
        checksum = lfs.get("oid")
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"Invalid file size for {name}.")
        if checksum is not None and (not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum)):
            raise ValueError(f"Invalid file metadata for {name}.")
        files.append({"path": name, "size": size, "sha256": checksum})
    if not any(f["path"].endswith(".safetensors") for f in files):
        raise ValueError(f"{repo_id} has no safetensors weights at its root; it is not a supported transformers model.")
    if "config.json" not in seen:
        raise ValueError(f"{repo_id} has no config.json at its root.")
    return files


def _download_file(client, url, destination: Path, expected_size: int, progress, cancelled,
                   sha256=None, cached_progress=None):
    """Resume only a matching byte range. Publish files after size and digest checks."""
    partial = destination.with_name(destination.name + ".part")
    if destination.is_symlink() or partial.is_symlink():
        raise ValueError(f"Cannot install over a symlink: {destination.name}.")
    cached_progress = cached_progress or progress

    def check():
        if cancelled():
            raise InterruptedError("Download cancelled. Retry to resume.")

    def digest_of(path):
        digest = hashlib.sha256()
        if sha256 and path.is_file():
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 << 20), b""):
                    check()
                    digest.update(chunk)
        return digest

    check()
    # Config files without a published digest can change without changing size.
    # Fetch those small files again, and verify any cached weight shards.
    if sha256 and expected_size and destination.is_file() and destination.stat().st_size == expected_size:
        if digest_of(destination).hexdigest() == sha256.lower():
            cached_progress(expected_size)
            return

    offset = partial.stat().st_size if partial.is_file() else 0
    if offset and expected_size and offset >= expected_size:
        if offset == expected_size and sha256 and digest_of(partial).hexdigest() == sha256.lower():
            partial.replace(destination)
            cached_progress(offset)
            return
        partial.unlink()
        offset = 0
    digest = digest_of(partial)
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with client.stream("GET", url, headers=headers) as response:
        if response.status_code in (401, 403):
            raise ValueError("Access denied. The model may be gated. Accept its terms on huggingface.co and log in.")
        if response.status_code == 416:
            # A range rejection alone cannot prove a partial file is complete.
            partial.unlink(missing_ok=True)
            raise ValueError(f"Invalid saved range for {destination.name}. Retry for a fresh download.")
        # Errors from a redirected CDN can include signed URLs. Keep them out
        # of persisted task messages.
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("content-range", ""))
            if not match:
                raise ValueError(f"Missing or invalid Content-Range for {destination.name}.")
            start, end, total = map(int, match.groups())
            if start != offset or end < start or end != total - 1 or (expected_size and total != expected_size):
                raise ValueError(f"Mismatched download range for {destination.name}.")
            expected_size = total
            cached_progress(offset)
        elif response.status_code == 200:
            # A server can ignore Range and send the entire file.
            offset = 0
            digest = hashlib.sha256()
        else:
            raise ValueError(f"Unexpected HTTP {response.status_code} downloading {destination.name}.")
        with partial.open("ab" if offset else "wb") as stream:
            for chunk in response.iter_bytes(1 << 20):
                check()
                if expected_size and stream.tell() + len(chunk) > expected_size:
                    raise ValueError(f"Response exceeds the expected size of {destination.name}.")
                stream.write(chunk)
                if sha256:
                    digest.update(chunk)
                progress(len(chunk))
    check()
    if expected_size and partial.stat().st_size != expected_size:
        raise ValueError(f"Incomplete download of {destination.name}. Retry to resume.")
    if sha256 and digest.hexdigest() != sha256.lower():
        partial.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {destination.name}. The corrupt file was removed.")
    partial.replace(destination)


def download_caption_model(data_dir: Path, repo_id: str, ctx, kind: str = "caption") -> dict:
    return _download_models(data_dir, [repo_id], ctx, kind)[repo_id]


def _download_models(data_dir: Path, repos: list[str], ctx, kind: str) -> dict:
    """Keep one byte count and rate for the entire task, including both subject models."""
    if not repos:
        return {}
    token = hf_token()
    done = transferred = 0
    lock = threading.Lock()
    results = {}
    with _client(token) as client:
        manifests = {}
        # Make pause available even while waiting for a slow file listing.
        downloads.set(repos[0], done=0, total=0, rate=0, task_id=ctx.id)
        try:
            for repo_id in repos:
                ctx.check()
                ctx.update(message=f"Checking {repo_id}")
                manifests[repo_id] = list_repo_files(repo_id, token, client)
        finally:
            downloads.clear(repos[0])
        total = sum(file["size"] for files in manifests.values() for file in files)
        started = time.monotonic()

        def progress(amount, *, cached=False):
            nonlocal done, transferred
            with lock:
                done += amount
                if not cached:
                    transferred += amount
                elapsed = max(0.5, time.monotonic() - started)
                downloads.set(repo_id, done=done, total=total, rate=transferred / elapsed, task_id=ctx.id)
                ctx.update(progress=done, total=total, message=f"{done / 1e9:.2f} / {total / 1e9:.2f} GB")

        for repo_id, files in manifests.items():
            ctx.check()
            try:
                progress(0)
                results[repo_id] = _install_model(client, data_dir, repo_id, kind, files, ctx, progress)
            finally:
                downloads.clear(repo_id)
    return results


def _install_model(client, data_dir, repo_id, kind, files, ctx, progress):
    target = data_dir / "models" / kind / slug(repo_id)
    if target.is_symlink():
        raise ValueError("Cannot download into a symlinked model folder.")
    marker = target / ".incomplete"
    metadata = target / ".autolora.json"
    if marker.is_symlink() or metadata.is_symlink():
        raise ValueError("Cannot overwrite symlinked model metadata.")
    target.mkdir(parents=True, exist_ok=True)
    marker.touch()
    stopped = threading.Event()

    def download(file):
        _download_file(client, f"{HF}/{repo_id}/resolve/main/{quote(file['path'])}", target / file["path"],
                       file["size"], progress, lambda: ctx.cancelled or stopped.is_set(), file["sha256"],
                       lambda amount: progress(amount, cached=True))

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(download, f) for f in sorted(files, key=lambda f: -f["size"])]
        try:
            for future in as_completed(futures):
                future.result()
        except InterruptedError:
            ctx.check()
            raise
        finally:
            stopped.set()
    ctx.check()
    if not _complete_model_dir(target, installing=True):
        raise ValueError("Incomplete model. Check the configuration and all weight shards before retrying.")
    total = sum(f["size"] for f in files)
    metadata.write_text(json.dumps({"repo": repo_id, "files": len(files), "bytes": total,
                                    "downloaded_at": time.time()}))
    marker.unlink(missing_ok=True)
    return {"path": str(target), "bytes": total}


def delete_caption_model(data_dir: Path, repo_id: str) -> bool:
    target = data_dir / "models" / "caption" / slug(repo_id)
    if downloads.get(repo_id):
        raise ValueError("Stop the active download before deleting this model.")
    if target.is_dir() and not target.is_symlink() and target.resolve().parent == (data_dir / "models" / "caption").resolve():
        shutil.rmtree(target)
        return True
    return False
