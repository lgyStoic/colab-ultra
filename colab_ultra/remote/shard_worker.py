"""Configuration and shard-stage adapters shared by the inference recipes."""
import argparse
import os
import time
from concurrent.futures import Future
from threading import Lock

from . import pipeline, shards

CONFIG_KEYS = ("prefetch_workers", "prefetch_buffer", "save_workers", "save_buffer",
               "shard_prefetch", "shard_publish_workers")
DEFAULTS = dict(shard_size=100, shard_order="forward", shard_range=None, worker_index=None,
                worker_count=None, wait_for_upstream=True)
DEFAULTS.update({key: getattr(pipeline.PipelineConfig(), key) for key in CONFIG_KEYS})


def add_arguments(parser):
    parser.add_argument("--order", dest="shard_order", choices=("forward", "reverse"))
    parser.add_argument("--shard-range")
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--worker-count", type=int)
    parser.add_argument("--shard-size", type=int)
    parser.add_argument("--wait-for-upstream", action=argparse.BooleanOptionalAction, default=None)
    for key in CONFIG_KEYS:
        parser.add_argument("--" + key.replace("_", "-"), type=int)


def _config(settings, role, batch=False):
    values = {key: settings.get(key, DEFAULTS[key]) for key in CONFIG_KEYS}
    if settings.get("save_workers") is None:
        values["save_workers"] = settings.get("vae_upload_workers", 2) if role == "vae" else 2
    return pipeline.PipelineConfig(**values, batch_size=settings["dit_batch_size"] if batch else 1)


def configure(settings, args, role=None):
    for key in DEFAULTS:
        value = getattr(args, key, None)
        if value is None and key in ("shard_order", "shard_range", "worker_index", "worker_count", *CONFIG_KEYS):
            value = os.getenv("COLAB_ULTRA_" + key.upper())
            if value is not None and key not in ("shard_order", "shard_range"):
                value = int(value)
        if value is not None:
            settings[key] = value
    if type(settings["shard_size"]) is not int or settings["shard_size"] < 1:
        raise ValueError("shard_size must be a positive integer")
    if type(settings["wait_for_upstream"]) is not bool:
        raise ValueError("wait_for_upstream must be a boolean")
    shards.select_shards([], order=settings["shard_order"], worker_index=settings["worker_index"],
                         worker_count=settings["worker_count"], shard_range=shards.parse_shard_range(settings["shard_range"]))
    role = role or getattr(args, "role", None)
    config = _config(settings, role)
    if role in shards.STAGES:
        settings["save_workers"] = config.save_workers


def child_arguments(settings):
    args = ["--shard-size", str(settings["shard_size"]),
            "--wait-for-upstream" if settings["wait_for_upstream"] else "--no-wait-for-upstream"]
    for key in ("shard_range", "worker_index", "worker_count", *CONFIG_KEYS):
        if settings.get(key) is not None:
            args.extend(["--" + key.replace("_", "-"), str(settings[key])])
    return args


def run_stage(role, worker_id, settings, code, process, *, batch=False):
    return pipeline.ShardPipeline(
        role, worker_id, code.parent / "runs" / settings["run_name"], code.parent, process,
        config=_config(settings, role, batch), code_dir=code, order=settings["shard_order"],
        shard_size=settings["shard_size"], output_format=settings["output_format"],
        shard_range=settings["shard_range"], worker_index=settings["worker_index"], worker_count=settings["worker_count"],
        wait_for_upstream=settings["wait_for_upstream"], poll_interval_sec=settings.get("poll_interval_sec", 2),
        drive_wait_sec=settings.get("drive_wait_sec", 90),
    ).run()


class EmbeddingStage(pipeline.StageHandler):
    """Share a pending content-addressed embedding across duplicate prompts in one shard."""
    def __init__(self, load, encode, write):
        self.load = load
        self.encode = encode
        self.write = write
        self.lock = Lock()
        self.writes = {}

    def compute(self, task, loaded, progress):
        dest, inputs = loaded
        start = time.perf_counter()
        with self.lock:
            future = self.writes.get(dest)
        payload = None
        hit = future is not None or shards.is_valid_file(dest)
        if not hit:
            progress("encoding_prompt")
            payload = self.encode(*inputs)
            with self.lock:
                future = self.writes[dest] = Future()
        return dest, payload, future, {"embed_sec": time.perf_counter() - start, "embed_cache_hit": hit}

    def save(self, task, result):
        dest, payload, future, fields = result
        if payload is not None:
            try:
                self.write(dest, payload)
            except BaseException as exc:
                future.set_exception(exc)
                raise
            else:
                future.set_result(None)
            finally:
                with self.lock:
                    del self.writes[dest]
        elif future is not None:
            future.result()
        return dest, fields
