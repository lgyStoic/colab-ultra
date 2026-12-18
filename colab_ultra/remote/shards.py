"""Drive-backed shard manifests, transfers and local run inspection."""
from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from uuid import uuid4

STAGES = ("embed", "dit", "vae")
STAGE_DIRS = {"embed": "embeds", "dit": "latents"}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
DRIVE_TOKEN_FILE = Path("/content/.cu_drive_token")
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
MULTIPART_UPLOAD_LIMIT_BYTES = 5 * 1024 * 1024


def safe_name(value: str) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and value != "." and ".." not in value
            and not any(c in "/\\" or unicodedata.category(c) == "Cc" for c in value))


def _parts(name):
    parts = name.split("/")
    if any(not safe_name(p) or PureWindowsPath(p).drive for p in parts):
        raise ValueError(f"Unsafe relative path: {name!r}")
    return tuple(parts)


def shard_id_for(index: int, total_shards: int) -> str:
    if not 0 <= index < total_shards:
        raise ValueError("Shard index outside manifest")
    return f"shard_{index:0{max(2, len(str(total_shards - 1)))}d}"


def build_manifest(prompts: list[dict], *, run_name: str, shard_size: int = 100,
                   stages: tuple[str, ...] = STAGES, output_format: str = "png") -> dict:
    if not safe_name(run_name):
        raise ValueError("Unsafe run_name")
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be a positive integer")
    if not stages or any(s not in STAGES for s in stages) or len(stages) != len(set(stages)):
        raise ValueError("Invalid manifest stages")
    output_format = output_format.lower().lstrip(".")
    if "." + output_format not in IMAGE_EXTENSIONS:
        raise ValueError("Unsupported output_format")
    if not isinstance(prompts, list):
        raise ValueError("Expected a list of prompts")
    seen = set()
    for task in prompts:
        slug = task.get("slug") if isinstance(task, dict) else None
        if not safe_name(slug) or slug in seen:
            raise ValueError(f"Unsafe or duplicate prompt slug: {slug!r}")
        seen.add(slug)
    total = (len(prompts) + shard_size - 1) // shard_size
    shards = []
    for index in range(total):
        chunk = prompts[index * shard_size:(index + 1) * shard_size]
        sid = shard_id_for(index, total)
        shards.append(dict(index=index, id=sid, filename=sid + ".tar", count=len(chunk),
                           slugs=[p["slug"] for p in chunk], tasks=chunk))
    return dict(version=1, run_name=run_name, shard_size=shard_size, stages=list(stages),
                output_format=output_format, total_tasks=len(prompts), total_shards=total,
                created_at=datetime.now(timezone.utc).isoformat(), shards=shards)


@contextmanager
def atomic_output(dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    os.close(fd)
    path = Path(name)
    try:
        yield path
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)


def _write_json(path, data):
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_manifest(run_dir: Path, manifest: dict) -> Path:
    return _write_json(run_dir / "manifest.json", manifest)


def read_manifest(run_dir: Path) -> dict:
    path = run_dir / "manifest.json"
    if path.is_symlink():
        raise ValueError("Unsafe manifest path")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = build_manifest([t for s in data["shards"] for t in s["tasks"]], run_name=data["run_name"],
                              shard_size=data["shard_size"], stages=data["stages"], output_format=data["output_format"])
    if any(data.get(k) != v for k, v in expected.items() if k != "created_at"):
        raise ValueError("Inconsistent shard manifest")
    return data


def load_or_build_manifest(code_dir: Path, run_dir: Path, *, run_name: str, shard_size: int = 100,
                           stages: tuple[str, ...] = STAGES, output_format: str = "png") -> dict:
    if (run_dir / "manifest.json").exists():
        return read_manifest(run_dir)
    source = json.loads((code_dir / "prompts.json").read_text(encoding="utf-8"))
    manifest = build_manifest(source["prompts"] if isinstance(source, dict) else source, run_name=run_name,
                              shard_size=shard_size, stages=stages, output_format=output_format)
    write_manifest(run_dir, manifest)
    return manifest


def parse_shard_range(spec: str | None) -> tuple[int, int] | None:
    if spec is None:
        return None
    match = re.fullmatch(r"([0-9]+)(?:[-:]([0-9]+))?", str(spec).strip())
    if not match:
        raise ValueError("shard_range must be N, START-END or START:END")
    start, end = int(match[1]), int(match[2] or match[1])
    if start > end:
        raise ValueError("shard_range start exceeds end")
    return start, end


def select_shards(shards: list[dict], *, order: str = "forward", worker_index: int | None = None,
                  worker_count: int | None = None, shard_range: tuple[int, int] | None = None) -> list[dict]:
    if order not in ("forward", "reverse"):
        raise ValueError("Invalid shard_order")
    if worker_count is not None or worker_index is not None:
        if type(worker_index) is not int or type(worker_count) is not int or not 0 <= worker_index < worker_count:
            raise ValueError("Require 0 <= worker_index < worker_count")
    if shard_range and not 0 <= shard_range[0] <= shard_range[1]:
        raise ValueError("Invalid shard_range")
    selected = [s for s in shards if (not shard_range or shard_range[0] <= s["index"] <= shard_range[1])
                and (worker_count is None or s["index"] % worker_count == worker_index)]
    return sorted(selected, key=lambda s: s["index"], reverse=order == "reverse")


def is_valid_file(path: Path, min_bytes: int = 1) -> bool:
    try:
        return not path.is_symlink() and path.is_file() and path.stat().st_size >= min_bytes
    except FileNotFoundError:
        return False


def pack_shard_tar(tar_path: Path, files: list[tuple[Path, str]]) -> Path:
    seen = set()
    with atomic_output(tar_path) as tmp, tarfile.open(tmp, "w", dereference=True) as archive:
        for path, name in files:
            _parts(name)
            if name in seen or path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid shard file: {name!r}")
            seen.add(name)
            archive.add(path, arcname=name, recursive=False)
    return tar_path


def unpack_shard_tar(tar_path: Path, dest_dir: Path) -> list[Path]:
    root = dest_dir.resolve()
    outputs = []
    with tarfile.open(tar_path, "r:") as archive:
        entries = {}
        for member in archive.getmembers():
            path = root.joinpath(*_parts(member.name))
            if path.resolve() != path or not (member.isfile() or member.isdir()) or path in entries:
                raise ValueError(f"Unsafe tar member: {member.name!r}")
            entries[path] = member
        for path in entries:
            if any(p in entries and not entries[p].isdir() for p in path.parents):
                raise ValueError("Tar member has a non-directory parent")
        for path, member in entries.items():
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                with archive.extractfile(member) as source, atomic_output(path) as tmp, tmp.open("wb") as out:
                    shutil.copyfileobj(source, out)
                outputs.append(path)
    return outputs


def drive_token() -> str | None:
    return read_drive_token(DRIVE_TOKEN_FILE)


def read_drive_token(token_file):
    try:
        token = token_file.read_text(encoding="utf-8").strip()
        if token:
            return token
    except OSError:
        pass
    return os.getenv("COLAB_ULTRA_DRIVE_TOKEN") or os.getenv("DRIVE_ACCESS_TOKEN")


def uses_drive_api() -> bool:
    return os.getenv("COLAB_ULTRA_KAGGLE") == "1" or (bool(drive_token()) and not os.path.ismount("/content/drive"))


class DriveClient:
    def __init__(self, token: str | None = None):
        import requests

        self.http = requests
        self._fallback_token = token
        self._sessions = threading.local()
        self._folder_cache = {}
        self._folder_lock = threading.Lock()

    def _read_token(self):
        return drive_token()

    def request(self, method, url=DRIVE_FILES_URL, *, headers=None, auth=True, deadline=None, timeout=15, **kwargs):
        session = getattr(self._sessions, "http", None)
        if session is None:
            self._sessions.http = session = self.http.Session()
        merged = dict(headers or {})
        for attempt in range(2):
            if auth:
                token = self._read_token() or self._fallback_token
                if not token:
                    raise RuntimeError("Drive access token required")
                merged["Authorization"] = f"Bearer {token}"
            if deadline is not None:
                timeout = min(timeout, deadline - time.monotonic())
                if timeout <= 0:
                    raise TimeoutError("Drive deadline expired")
            response = session.request(method, url, headers=merged.copy(), timeout=timeout, **kwargs)
            if auth and attempt == 0 and response.status_code == 401:
                if kwargs.get("stream"):
                    response.close()
                continue
            response.raise_for_status()
            return response

    def list_folder(self, folder_id: str) -> list[dict]:
        params = {"q": f"'{folder_id}' in parents and trashed = false", "pageSize": 1000,
                  "supportsAllDrives": "true", "includeItemsFromAllDrives": "true",
                  "fields": "nextPageToken,files(id,name,size,mimeType,modifiedTime)"}
        entries = []
        while True:
            page = self.request("GET", params=params.copy()).json()
            entries.extend(page.get("files", []))
            if not page.get("nextPageToken"):
                return entries
            params["pageToken"] = page["nextPageToken"]

    def find(self, parent, name, *, folder=False, deadline=None):
        name = name.replace("\\", "\\\\").replace("'", "\\'")
        operator = "=" if folder else "!="
        query = f"'{parent}' in parents and name = '{name}' and mimeType {operator} '{DRIVE_FOLDER_MIME}' and trashed = false"
        params = {"q": query, "fields": "files(id,size)", "orderBy": "modifiedTime desc", "pageSize": 1}
        entries = self.request("GET", params=params, deadline=deadline).json().get("files", [])
        return entries[0] if entries else None

    def folder(self, parts, *, create=False, deadline=None):
        parts = tuple(parts)
        parent = "root"
        # Serialize resolution of uncached folders so upload threads cannot create duplicate siblings.
        with self._folder_lock:
            resolved = 0
            for length in range(len(parts), 0, -1):
                if (cached := self._folder_cache.get(parts[:length])) is not None:
                    parent, resolved = cached, length
                    break
            for length in range(resolved + 1, len(parts) + 1):
                name = parts[length - 1]
                entry = self.find(parent, name, folder=True, deadline=deadline)
                if entry is None:
                    if not create:
                        return None
                    entry = self.request("POST", params={"fields": "id"}, json={
                        "name": name, "mimeType": DRIVE_FOLDER_MIME, "parents": [parent],
                    }, deadline=deadline).json()
                parent = entry["id"]
                self._folder_cache[parts[:length]] = parent
        return parent

    def download(self, entry: dict, dest: Path, *, deadline=None):
        with atomic_output(dest) as tmp:
            with self.request("GET", f"{DRIVE_FILES_URL}/{entry['id']}", params={"alt": "media"},
                              stream=True, deadline=deadline) as response, tmp.open("wb") as out:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Drive download deadline expired")
                    out.write(chunk)
            if tmp.stat().st_size != int(entry["size"]):
                raise OSError("Incomplete Drive download")

    def download_python_tree(self, parent, dest):
        dest.mkdir()
        for entry in self.list_folder(parent):
            name = entry["name"]
            if not safe_name(name) or name.startswith((".", "__pycache__")):
                continue
            if entry["mimeType"] == DRIVE_FOLDER_MIME:
                self.download_python_tree(entry["id"], dest / name)
            elif name.endswith(".py"):
                self.download(entry, dest / name)

    def upload(self, local_path: Path, parts: tuple[str, ...]):
        path = local_path
        parent = self.folder(parts[:-1], create=True)
        name = parts[-1]
        previous = self.find(parent, name)
        url = "https://www.googleapis.com/upload/drive/v3/files"
        size = path.stat().st_size
        if previous:
            method, url, metadata = "PATCH", f"{url}/{previous['id']}", {"name": name}
        else:
            method, metadata = "POST", {"name": name, "parents": [parent]}
        if size <= MULTIPART_UPLOAD_LIMIT_BYTES:
            boundary = uuid4().hex
            data = b"".join((
                f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode(),
                json.dumps(metadata).encode(),
                f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
                path.read_bytes(),
                f"\r\n--{boundary}--\r\n".encode(),
            ))
            self.request(method, url, auth=True, params={"uploadType": "multipart"}, data=data, timeout=120,
                         headers={"Content-Type": f"multipart/related; boundary={boundary}"})
            return
        session = self.request(method, url, auth=True, params={"uploadType": "resumable"}, json=metadata,
                               headers={"X-Upload-Content-Length": str(size)})
        with path.open("rb") as handle:
            self.request("PUT", session.headers["Location"], data=handle, auth=False,
                         headers={"Content-Length": str(size)}, timeout=120)


_client = None
_client_lock = threading.Lock()


def drive_client():
    global _client
    with _client_lock:
        if _client is None:
            _client = DriveClient()
        return _client


def ensure_local(local_path: Path, drive_parts: tuple[str, ...], *, timeout_sec: float = 0.0,
                 poll_sec: float = 1.0) -> Path:
    deadline = time.monotonic() + timeout_sec
    while True:
        try:
            os.listdir(local_path.parent)
        except OSError:
            pass
        if is_valid_file(local_path):
            return local_path
        if uses_drive_api():
            client = drive_client()
            limit = deadline if timeout_sec > 0 else None
            try:
                parent = client.folder(drive_parts[:-1], deadline=limit)
                entry = client.find(parent, drive_parts[-1], deadline=limit) if parent else None
                if entry and int(entry.get("size", 0)) > 0:
                    client.download(entry, local_path, deadline=limit)
                    return local_path
            except OSError:
                if time.monotonic() >= deadline:
                    raise
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FileNotFoundError(local_path)
        time.sleep(min(poll_sec, remaining))


def publish_file(local_path: Path, project_root: Path, relative_path: str) -> Path:
    parts = _parts(relative_path)
    dest = project_root.joinpath(*parts)
    if dest.resolve() != project_root.resolve().joinpath(*parts):
        raise ValueError("Artifact path contains a symlink")
    if uses_drive_api():
        drive_client().upload(local_path, ("ColabUltra", project_root.name, *parts))
    if local_path.resolve() != dest.resolve():
        with atomic_output(dest) as tmp:
            shutil.copyfile(local_path, tmp)
    return dest


def _record(run_dir, directory, role, name, data, project_root):
    if role not in STAGES or not safe_name(name):
        raise ValueError("Invalid stage record name")
    dest = run_dir / directory / f"{role}__{name}.json"
    if dest.parent.is_symlink():
        raise ValueError("Unsafe record directory")
    _write_json(dest, {**data, "role": role, "updated_at": time.time()})
    if project_root is not None:
        publish_file(dest, project_root, dest.relative_to(project_root).as_posix())
    return dest


def write_worker_heartbeat(run_dir, role, worker_id, *, status, shard_id="", last_slug="", step="",
                           completed=0, total=0, project_root=None):
    return _record(run_dir, "workers", role, worker_id, dict(worker_id=worker_id, status=status, shard_id=shard_id,
                   last_slug=last_slug, step=step, completed=completed, total=total), project_root)


def record_task_failure(run_dir, role, slug, worker_id, error, *, project_root=None):
    return _record(run_dir, "failures", role, slug, dict(slug=slug, worker_id=worker_id, error=str(error)), project_root)


def stage_artifacts(run_dir, stage, *, include_outputs=False):
    if stage not in STAGES or run_dir.is_symlink():
        raise ValueError("Invalid stage or run directory")
    patterns = [("workers", f"{stage}__*.json"), ("failures", f"{stage}__*.json"),
                ("workers", f".{stage}__*.tmp"), ("failures", f".{stage}__*.tmp")]
    if stage in STAGE_DIRS:
        patterns.extend((STAGE_DIRS[stage], pattern) for pattern in ("*.tar", "*.tmp"))
    else:
        patterns.append(("", "*.tmp"))
        if include_outputs:
            patterns.extend(("", "*" + ext) for ext in IMAGE_EXTENSIONS)
    for directory, pattern in patterns:
        folder = run_dir / directory
        if not folder.is_symlink():
            yield from (p for p in folder.glob(pattern) if p.is_file() or p.is_symlink())


def clear_stage_artifacts(run_dir: Path, stage: str, *, include_outputs: bool = False) -> dict:
    files = list(stage_artifacts(run_dir, stage, include_outputs=include_outputs))
    for path in files:
        path.unlink(missing_ok=True)
    return {"stage": stage, "removed": len(files)}


def _records(run_dir, directory, stage):
    records = {}
    folder = run_dir / directory
    if not folder.is_symlink():
        for path in folder.glob(f"{stage}__*.json"):
            if path.is_symlink():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    records[path.stem.split("__", 1)[1]] = data
            except (ValueError, OSError):
                continue
    return records


def inspect_run_status(run_dir: Path, *, stages: tuple[str, ...] | None = None,
                       stale_worker_sec: float = 600.0) -> dict:
    exists = (run_dir / "manifest.json").is_file()
    manifest = read_manifest(run_dir) if exists else {}
    result = dict(run_name=run_dir.name, manifest_exists=exists, total_tasks=manifest.get("total_tasks", 0),
                  total_shards=manifest.get("total_shards", 0), shard_size=manifest.get("shard_size", 0), stages={})
    images = {}
    if run_dir.is_dir():
        for p in run_dir.iterdir():
            if p.suffix.lower() in IMAGE_EXTENSIONS and is_valid_file(p):
                images[p.stem] = p.stat().st_size
    for stage in stages or manifest.get("stages", STAGES):
        workers = _records(run_dir, "workers", stage)
        for worker in workers.values():
            worker["stale"] = time.time() - worker.get("updated_at", 0) > stale_worker_sec
        active = {w.get("shard_id") for w in workers.values() if not w["stale"] and w.get("status") == "running"}
        failures = _records(run_dir, "failures", stage)
        counts = dict(queued=0, running=0, done=0, failed=0)
        rows = []
        for shard in manifest.get("shards", []):
            slugs = shard["slugs"]
            done = set(slugs).intersection(images) if stage in ("vae", "dit") else set()
            size = sum(images[s] for s in done)
            if stage in STAGE_DIRS:
                path = run_dir / STAGE_DIRS[stage] / shard["filename"]
                if not path.parent.is_symlink() and is_valid_file(path):
                    done, size = set(slugs), path.stat().st_size
                elif stage == "dit" and len(done) < len(slugs):
                    done, size = set(), 0
            missing = set(slugs) - done
            failed = missing.intersection(failures)
            pending = len(missing) - len(failed)
            running = shard["id"] in active
            counts["done"] += len(done)
            counts["failed"] += len(failed)
            counts["running" if running else "queued"] += pending
            status = "done" if not missing else "running" if running else "failed" if failed else "queued"
            rows.append({k: shard[k] for k in ("id", "filename", "index", "count")} | dict(status=status, bytes=size))
        n_done = sum(r["status"] == "done" for r in rows)
        result["stages"][stage] = dict(total_shards=len(rows), done_shards=n_done, all_done=exists and n_done == len(rows),
                                       counts=counts, workers=workers, shards=rows, failures=failures)
    return result
