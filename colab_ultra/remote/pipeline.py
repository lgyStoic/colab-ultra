"""Bounded CPU I/O around main-thread compute, for individual items and Drive shards."""
from __future__ import annotations

import gc
import json
import shutil
import sys
import tempfile
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

from . import shards


@dataclass
class PipelineConfig:
    prefetch_workers: int = 2
    prefetch_buffer: int = 4
    save_workers: int = 2
    save_buffer: int = 4
    shard_prefetch: int = 1
    shard_publish_workers: int = 1
    batch_size: int = 1

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            minimum = int(field.name in ("prefetch_buffer", "save_buffer", "batch_size"))
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field.name} must be an integer >= {minimum}")


@dataclass
class PipelineStats:
    items_ok: int = 0
    items_failed: int = 0
    wait_load_sec: float = 0.0
    compute_sec: float = 0.0
    wait_save_sec: float = 0.0
    shard_wait_in_sec: float = 0.0
    shard_wait_out_sec: float = 0.0

    @property
    def gpu_duty_cycle(self) -> float:
        total = (self.wait_load_sec + self.compute_sec + self.wait_save_sec
                 + self.shard_wait_in_sec + self.shard_wait_out_sec)
        return self.compute_sec / total if total else 0.0

    def summary(self, label: str = "") -> str:
        return (f"{label} ok={self.items_ok} fail={self.items_failed} gpu={self.gpu_duty_cycle:.1%} "
                f"compute={self.compute_sec:.3f}s wait_load={self.wait_load_sec:.3f}s "
                f"wait_save={self.wait_save_sec:.3f}s shard_in={self.shard_wait_in_sec:.3f}s "
                f"shard_out={self.shard_wait_out_sec:.3f}s").lstrip()


class StageHandler:
    """load and save run on CPU workers. Return host data before leaving compute."""
    def load(self, task: dict) -> Any:
        return task

    def compute(self, task: dict, loaded: Any, progress) -> Any:
        raise NotImplementedError

    def compute_batch(self, items: list[tuple[dict, Any]], progress) -> list[Any]:
        """Return one result or Exception per item. Batch progress takes (slug, step)."""
        results = []
        for task, loaded in items:
            try:
                result = self.compute(task, loaded, partial(progress, task.get("slug")))
            except Exception as exc:
                result = exc
            results.append(result)
        return results

    def save(self, task: dict, result: Any) -> Any:
        return result

    def close(self) -> None:
        pass


class FunctionStage(StageHandler):
    def __init__(self, *, load=None, compute=None, compute_batch=None, save=None, close=None):
        for name, fn in (("load", load), ("compute", compute), ("compute_batch", compute_batch),
                         ("save", save), ("close", close)):
            if fn is not None:
                setattr(self, name, fn)


def _handler(handler):
    if isinstance(handler, StageHandler):
        return handler
    return FunctionStage(compute=lambda task, loaded, progress: handler(task, progress))


def _pool(stack, workers, name):
    if workers:
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
        stack.callback(pool.shutdown, wait=True, cancel_futures=True)
        return pool


@contextmanager
def _timed(stats, field):
    start = time.perf_counter()
    try:
        yield
    finally:
        setattr(stats, field, getattr(stats, field) + (time.perf_counter() - start))


def _compute_error(exc):
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is not None and cuda.is_available():
        traceback.clear_frames(exc.__traceback__)
        gc.collect()
        cuda.empty_cache()


def run_item_pipeline(tasks, handler_or_fn, *, config: PipelineConfig | None = None,
                      progress=None, on_complete=None, on_error=None) -> PipelineStats:
    """Callbacks run on the caller: progress(slug, step), on_complete(task, saved), on_error(task, exc)."""
    handler = _handler(handler_or_fn)
    try:
        return _run_items(tasks, handler, config or PipelineConfig(), progress, on_complete, on_error)
    finally:
        handler.close()


def _run_items(tasks, handler, config, progress, on_complete, on_error, inputs_done=None):
    stats = PipelineStats()
    progress = progress or (lambda slug, step: None)
    pending = deque()

    def reject(task, exc):
        stats.items_failed += 1
        if on_error:
            on_error(task, exc)

    def finish(task, get_result):
        try:
            with _timed(stats, "wait_save_sec"):
                saved = get_result()
            if on_complete:
                on_complete(task, saved)
        except Exception as exc:
            reject(task, exc)
        else:
            stats.items_ok += 1

    def drain_one():
        task, future = pending.popleft()
        finish(task, future.result)

    with ExitStack() as stack:
        writers = _pool(stack, config.save_workers, "cu-save")
        loaders = _pool(stack, config.prefetch_workers, "cu-load")
        source = iter(tasks)
        queue = deque()

        def release_inputs():
            nonlocal inputs_done
            if inputs_done and not queue:
                inputs_done()
                inputs_done = None

        def loaded_items():

            def submit(count):
                for task in islice(source, count):
                    fetch = loaders.submit(handler.load, task).result if loaders else partial(handler.load, task)
                    queue.append((task, fetch))

            submit(config.prefetch_buffer if loaders else 1)
            while queue:
                task, fetch = queue.popleft()
                try:
                    with _timed(stats, "wait_load_sec"):
                        loaded = fetch()
                except Exception as exc:
                    reject(task, exc)
                    submit(1)
                    continue
                del fetch
                submit(1)
                yield task, loaded
                del loaded

        def process_batch(batch):
            try:
                with _timed(stats, "compute_sec"):
                    if config.batch_size == 1 and getattr(handler.compute, "__func__", None) is not StageHandler.compute:
                        task, loaded = batch[0]
                        results = [handler.compute(task, loaded, partial(progress, task.get("slug")))]
                    else:
                        results = handler.compute_batch(batch, progress)
                        if len(results) != len(batch):
                            raise ValueError("compute_batch must return one result per item")
            except Exception as exc:
                _compute_error(exc)
                for task, _ in batch:
                    reject(task, exc)
                return
            finally:
                # The last GPU result is on the host. A saturated writer may block below.
                release_inputs()
            for (task, _), result in zip(batch, results):
                if isinstance(result, Exception):
                    _compute_error(result)
                    reject(task, result)
                elif writers:
                    if len(pending) >= config.save_buffer:
                        drain_one()
                    pending.append((task, writers.submit(handler.save, task, result)))
                else:
                    finish(task, partial(handler.save, task, result))

        source_items = loaded_items()
        while batch := list(islice(source_items, config.batch_size)):
            process_batch(batch)
            del batch
        release_inputs()
        while pending:
            drain_one()
    return stats


def _available(folder, drive_parts):
    if shards.uses_drive_api():
        client = shards.drive_client()
        parent = client.folder(drive_parts)
        return {e["name"] for e in client.list_folder(parent) if int(e.get("size", 0)) > 0} if parent else set()
    try:
        return {p.name for p in folder.iterdir() if shards.is_valid_file(p)}
    except FileNotFoundError:
        return set()


def _has_archive(folder, drive_parts, name):
    if shards.uses_drive_api():
        client = shards.drive_client()
        parent = client.folder(drive_parts)
        entry = client.find(parent, name) if parent else None
        return bool(entry and int(entry.get("size", 0)) > 0)
    return shards.is_valid_file(folder / name)


def _manifest(code, run, root, parts, shard_size, output_format):
    path = run / "manifest.json"
    remote = shards.uses_drive_api()
    existing = path.is_file()
    if remote:
        client = shards.drive_client()
        folder = client.folder(parts)
        entry = client.find(folder, path.name) if folder else None
        existing = entry is not None
        if existing:
            client.download(entry, path)
        elif not path.is_file():
            shards.ensure_local(code / "prompts.json", (*parts[:2], "code", "prompts.json"))
    manifest = shards.load_or_build_manifest(code, run, run_name=run.name, shard_size=shard_size,
                                             output_format=output_format)
    if remote and not existing:
        shards.publish_file(path, root, path.relative_to(root).as_posix())
    if manifest["run_name"] != run.name:
        raise ValueError("Manifest run_name does not match selected run")
    return manifest


class ShardPipeline:
    """Run an embed, dit or vae stage. Intermediate saves return (member_path, metadata)."""

    def __init__(self, role, worker_id, run_dir, project_root, handler, *, config=None, manifest=None,
                 code_dir=None, order="forward", shard_range=None, worker_index=None, worker_count=None,
                 wait_for_upstream=True, poll_interval_sec=2.0, drive_wait_sec=90.0,
                 shard_size=100, output_format="png"):
        self.role = role
        self.worker_id = worker_id
        self.run_dir = Path(run_dir)
        self.root = Path(project_root)
        relative = self.run_dir.relative_to(self.root)
        if any(not shards.safe_name(part) for part in relative.parts):
            raise ValueError("Unsafe run directory")
        self.parts = ("ColabUltra", self.root.name, *relative.parts)
        self.handler = _handler(handler)
        self.config = config or PipelineConfig()
        self.manifest = manifest
        self.code = Path(code_dir) if code_dir else self.root / "code"
        self.shard_size = shard_size
        self.output_format = output_format
        self.selection = dict(order=order, shard_range=shards.parse_shard_range(shard_range)
                              if isinstance(shard_range, str) else shard_range,
                              worker_index=worker_index, worker_count=worker_count)
        self.upstream = {"embed": None, "dit": "embeds", "vae": "latents"}[role]
        self.wait_for_upstream = wait_for_upstream
        self.poll_interval_sec = poll_interval_sec
        self.drive_wait_sec = drive_wait_sec
        self.completed = self.total = 0
        self.failed = False
        self.last_beat = float("-inf")
        self.pending_publish = None

    def _beat(self, status, sid="", slug="", step="", *, force=False):
        if force or time.monotonic() - self.last_beat >= 10:
            shards.write_worker_heartbeat(self.run_dir, self.role, self.worker_id, status=status,
                                          shard_id=sid, last_slug=slug, step=step, completed=self.completed,
                                          total=self.total, project_root=self.root)
            self.last_beat = time.monotonic()

    def _failure(self, slug, exc, detail=""):
        self.failed = True
        message = f"{type(exc).__name__}: {exc}{detail}"
        shards.record_task_failure(self.run_dir, self.role, slug, self.worker_id, message, project_root=self.root)
        print(f"[{self.role}] {slug}: {message}", flush=True)

    def _prepare(self, shard):
        incoming = Path(tempfile.mkdtemp(prefix=f"cu_in_{shard['id']}_"))
        try:
            if self.upstream:
                name = shard["filename"]
                src = self.run_dir / self.upstream / name
                if shards.uses_drive_api():
                    src = shards.ensure_local(incoming / "upstream.tar", (*self.parts, self.upstream, name),
                                              timeout_sec=self.drive_wait_sec)
                shards.unpack_shard_tar(src, incoming)
                if src.parent == incoming:
                    src.unlink()
            return incoming
        except BaseException:
            shutil.rmtree(incoming, ignore_errors=True)
            raise

    def _tasks(self, shard, incoming, out, finished):
        for prompt in shard["tasks"]:
            slug = prompt["slug"]
            if self.role == "vae" and slug in finished:
                self.completed += 1
                continue
            yield {**prompt, "output_format": prompt.get("output_format", self.manifest["output_format"]),
                   f"{self.role}_worker": self.worker_id, "_input": incoming / (slug + ".pt"), "_output_dir": out}

    def _load(self, task):
        metadata = task["_input"].with_suffix(".json")
        if metadata.is_file():
            for key, value in json.loads(metadata.read_text()).items():
                task.setdefault(key, value)
        return self.handler.load(task)

    def _publish(self, shard, out, members):
        name = shard["filename"]
        tar = shards.pack_shard_tar(out / name, members)
        relative = self.run_dir.relative_to(self.root) / shards.STAGE_DIRS[self.role] / name
        shards.publish_file(tar, self.root, relative.as_posix())
        shutil.rmtree(out)

    def _log(self, shard, stats):
        print(stats.summary(f"[{self.role} {shard['id']}]"), flush=True)

    def _finish_publish(self):
        if self.pending_publish is None:
            return
        shard, out, stats, finish = self.pending_publish
        try:
            with _timed(stats, "shard_wait_out_sec"):
                finish()
        except Exception as exc:
            self.pending_publish = None
            for slug in shard["slugs"]:
                self._failure(slug, exc, f" (output retained at {out})")
        else:
            self.pending_publish = None
            self.completed += shard["count"]
            self._beat("running", shard["id"], step="published", force=True)
        finally:
            self._log(shard, stats)

    def _process(self, shard, incoming, finished, publishers, wait_in):
        sid = shard["id"]
        out = Path(tempfile.mkdtemp(prefix=f"cu_out_{sid}_"))
        members = []

        def collect(task, saved):
            if self.role == "vae":
                self.completed += 1
                return
            path, fields = saved
            slug = task["slug"]
            meta = out / (slug + ".json")
            inherited = {k: task[k] for k in ("embed_sec", "embed_worker", "embed_cache_hit") if k in task}
            meta.write_text(json.dumps({**inherited, **fields, f"{self.role}_worker": self.worker_id}))
            members.extend([(Path(path), slug + ".pt"), (meta, meta.name)])

        try:
            self._beat("running", sid, step="preparing", force=True)
            stage = FunctionStage(load=self._load, compute=self.handler.compute,
                                  compute_batch=self.handler.compute_batch, save=self.handler.save)
            stats = _run_items(self._tasks(shard, incoming, out, finished), stage, self.config,
                               partial(self._beat, "running", sid), collect,
                               lambda t, exc: self._failure(t["slug"], exc),
                               partial(shutil.rmtree, incoming, ignore_errors=True))
            stats.shard_wait_in_sec = wait_in
            if self.role == "vae" or stats.items_ok != shard["count"]:
                self._log(shard, stats)
                return
            self._finish_publish()
            publish = partial(self._publish, shard, out, members)
            finish = publishers.submit(publish).result if publishers else publish
            self.pending_publish = (shard, out, stats, finish)
            out = None  # The publisher now owns this directory, including recovery after a failed upload.
            if not publishers:
                self._finish_publish()
        finally:
            if out is not None:
                shutil.rmtree(out, ignore_errors=True)

    def _finished_images(self):
        if self.role == "embed":
            return set()
        return {Path(n).stem for n in _available(self.run_dir, self.parts)
                if Path(n).suffix.lower() in shards.IMAGE_EXTENSIONS}

    def _done(self, shard, finished):
        folder = shards.STAGE_DIRS.get(self.role)
        return (all(s in finished for s in shard["slugs"]) or
                (folder and _has_archive(self.run_dir / folder, (*self.parts, folder), shard["filename"])))

    def _ready_pass(self, selected, prefetch, publishers):
        ready = (_available(self.run_dir / self.upstream, (*self.parts, self.upstream))
                 if self.upstream else set())
        finished = self._finished_images()
        deferred = []
        queue = deque()
        source = iter(selected)

        def fill():
            for shard in source:
                try:
                    done = self._done(shard, finished)
                except Exception as exc:
                    for slug in shard["slugs"]:
                        self._failure(slug, exc)
                    continue
                if done:
                    self.completed += shard["count"]
                elif self.upstream and shard["filename"] not in ready:
                    deferred.append(shard)
                else:
                    future = prefetch.submit(self._prepare, shard) if prefetch else None
                    queue.append((shard, future))
                    if len(queue) >= max(1, self.config.shard_prefetch):
                        break

        try:
            fill()
            while queue:
                shard, future = queue[0]
                incoming = None
                try:
                    start = time.perf_counter()
                    try:
                        incoming = future.result() if future else self._prepare(shard)
                    except Exception:
                        queue.popleft()  # _prepare cleaned up a failed download.
                        raise
                    queue.popleft()
                    wait_in = time.perf_counter() - start
                    fill()
                    if self._done(shard, finished):
                        self.completed += shard["count"]
                    else:
                        self._process(shard, incoming, finished, publishers, wait_in)
                except Exception as exc:
                    for slug in shard["slugs"]:
                        self._failure(slug, exc)
                    self._log(shard, PipelineStats(items_failed=shard["count"]))
                finally:
                    if incoming and incoming.exists():
                        shutil.rmtree(incoming, ignore_errors=True)
                if self.upstream and len(selected) > 1:
                    finished = self._finished_images()
                if not queue:
                    fill()
        finally:
            def discard(future):
                if not future.cancelled() and future.exception() is None:
                    shutil.rmtree(future.result(), ignore_errors=True)

            for _, future in queue:
                if future and not future.cancel():
                    future.add_done_callback(discard)
        return deferred

    def run(self) -> int:
        try:
            if self.manifest is None:
                self.manifest = _manifest(self.code, self.run_dir, self.root, self.parts,
                                          self.shard_size, self.output_format)
            if self.role not in self.manifest["stages"]:
                return 0
            selected = shards.select_shards(self.manifest["shards"], **self.selection)
            for shard in selected:
                names = (shard["id"], shard["filename"], *(task["slug"] for task in shard["tasks"]))
                if not all(shards.safe_name(name) for name in names):
                    raise ValueError("Unsafe shard or task name in manifest")
            self.total = sum(s["count"] for s in selected)
            with ExitStack() as stack:
                prefetch = _pool(stack, int(bool(self.config.shard_prefetch and self.upstream)), "cu-unpack")
                publishers = _pool(stack, int(bool(self.config.shard_publish_workers)), "cu-publish")
                try:
                    while selected:
                        selected = self._ready_pass(selected, prefetch, publishers)
                        if not selected or not self.wait_for_upstream:
                            break
                        self._finish_publish()
                        self._beat("waiting", selected[0]["id"], step="waiting_for_upstream")
                        time.sleep(self.poll_interval_sec)
                finally:
                    self._finish_publish()
        except BaseException:
            self._beat("failed", force=True)
            raise
        finally:
            self.handler.close()
        self._beat("failed" if self.failed else "stopped", force=True)
        return int(self.failed)
