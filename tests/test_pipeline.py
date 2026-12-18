import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, current_thread, main_thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from colab_ultra.remote import pipeline, shards
from colab_ultra.remote.pipeline import FunctionStage, PipelineConfig, PipelineStats, ShardPipeline, run_item_pipeline


@pytest.mark.parametrize("batch_size", [1, 2])
def test_reader_and_writer_overlap_compute(batch_size):
    reader = Barrier(2, timeout=3)
    writer = Barrier(2, timeout=3)
    batches = []
    saved = []

    def load(task):
        assert current_thread() is not main_thread()
        if task["id"] == batch_size:
            reader.wait()
        return task["id"]

    def calculate(ids):
        assert current_thread() is main_thread()
        batches.append(ids)
        (reader if ids[0] == 0 else writer).wait()
        return [i * 2 for i in ids]

    def save(task, value):
        assert current_thread() is not main_thread()
        if task["id"] == 0:
            writer.wait()
        return value

    stage = FunctionStage(load=load, save=save, compute=lambda t, i, p: calculate([i])[0],
                          compute_batch=lambda items, p: calculate([i for _, i in items]))
    config = PipelineConfig(prefetch_buffer=1, save_buffer=batch_size, batch_size=batch_size)
    stats = run_item_pipeline([dict(id=i) for i in range(2 * batch_size)], stage, config=config,
                              on_complete=lambda t, v: saved.append(v))
    assert batches == [list(range(batch_size)), list(range(batch_size, 2 * batch_size))]
    assert saved == list(range(0, 4 * batch_size, 2))
    assert (stats.items_ok, stats.items_failed) == (2 * batch_size, 0)


def test_submitted_futures_are_bounded(monkeypatch):
    # Count actual submissions until their result is consumed, including queued and finished futures.
    counts = {"cu-load": 0, "cu-save": 0}
    peaks = dict(counts)
    gates = {name: Event() for name in counts}

    class Pool(ThreadPoolExecutor):
        def submit(self, fn, task, *args):
            name = self._thread_name_prefix

            def work():
                assert gates[name].wait(3)
                return fn(task, *args)

            future = super().submit(work)
            counts[name] += 1
            peaks[name] = max(peaks[name], counts[name])
            get = future.result

            def consume():
                if task["id"] == 0:
                    assert counts[name] == {"cu-load": 3, "cu-save": 2}[name]
                    gates[name].set()
                value = get()
                counts[name] -= 1
                return value

            future.result = consume
            return future

    monkeypatch.setattr(pipeline, "ThreadPoolExecutor", Pool)
    stats = run_item_pipeline((dict(id=i) for i in range(12)), lambda t, p: t,
                              config=PipelineConfig(prefetch_buffer=3, save_buffer=2))
    assert stats.items_ok == 12
    assert counts == {"cu-load": 0, "cu-save": 0}
    assert peaks == {"cu-load": 3, "cu-save": 2}


@pytest.mark.parametrize("field", list(PipelineConfig.__dataclass_fields__))
def test_invalid_config(field):
    minimum = int(field in ("batch_size", "save_buffer", "prefetch_buffer"))
    with pytest.raises(ValueError, match=field):
        PipelineConfig(**{field: minimum - 1})


def test_stats_synchronous_and_legacy(monkeypatch):
    clock = 0
    monkeypatch.setattr(pipeline.time, "perf_counter", lambda: clock)
    calls = []

    def stage(seconds, result):
        nonlocal clock
        assert current_thread() is main_thread()
        clock += seconds
        return result

    def compute(task, loaded, progress):
        progress("step")
        return stage(3, loaded * 2)

    handler = FunctionStage(load=lambda t: stage(2, t["n"]), compute=compute, save=lambda t, r: stage(1, r),
                            close=lambda: calls.append("closed"))
    config = PipelineConfig(prefetch_workers=0, save_workers=0)
    stats = run_item_pipeline([dict(slug="a", n=3)], handler, config=config,
                              progress=lambda *v: calls.append(v), on_complete=lambda t, v: calls.append(v))
    assert calls == [("a", "step"), 6, "closed"]
    assert (stats.wait_load_sec, stats.compute_sec, stats.wait_save_sec) == (2, 3, 1)
    assert stats.gpu_duty_cycle == 0.5 and PipelineStats().gpu_duty_cycle == 0
    assert stats.summary("test").startswith("test ok=1 fail=0 gpu=50.0% compute=3.000s wait_load=2.000s wait_save=1.000s")
    stats.shard_wait_in_sec, stats.shard_wait_out_sec = 2, 4
    assert stats.gpu_duty_cycle == 0.25
    assert run_item_pipeline([{}], lambda t, p: stage(1, None)).items_ok == 1


@pytest.fixture
def shard_run(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(pipeline.tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(shards, "uses_drive_api", lambda: False)
    run = tmp_path / "runs/test"

    def create(slugs, *, size=1, handler, config=None):
        tasks = [dict(slug=slug) for slug in slugs]
        manifest = shards.build_manifest(tasks, run_name="test", shard_size=size)
        seed = tmp_path / "seed"
        seed.write_bytes(b"1")
        for shard in manifest["shards"]:
            shards.pack_shard_tar(run / "embeds" / shard["filename"], [(seed, s + ".pt") for s in shard["slugs"]])
        return ShardPipeline("dit", "worker", run, tmp_path, handler, config=config, manifest=manifest)

    return create, run, scratch


def save_member(task, data):
    path = task["_output_dir"] / (task["slug"] + ".pt")
    path.write_bytes(data)
    return path, {}


def test_outer_double_buffer_and_prompt_cleanup(shard_run, monkeypatch, capsys):
    create, run, scratch = shard_run
    unpacking, publishing = Barrier(2, timeout=3), Barrier(2, timeout=3)
    input_deleted = Event()
    directories = {}
    unpack, publish, remove = shards.unpack_shard_tar, shards.publish_file, pipeline.shutil.rmtree

    def tracked_unpack(src, dest):
        assert current_thread() is not main_thread()
        if src.name == "shard_01.tar":
            unpacking.wait()
        return unpack(src, dest)

    def tracked_publish(src, root, relative):
        if relative.endswith("latents/shard_00.tar"):
            assert current_thread() is not main_thread()
            publishing.wait()
        return publish(src, root, relative)

    def tracked_remove(path, **kwargs):
        remove(path, **kwargs)
        if path == directories.get("input_a"):
            input_deleted.set()

    def compute(task, loaded, progress):
        slug = task["slug"]
        directories["input_" + slug] = task["_input"].parent
        directories["output_" + slug] = task["_output_dir"]
        assert current_thread() is main_thread()
        if slug == "a":
            unpacking.wait()
        elif slug == "b":
            assert not directories["input_a"].exists()
            assert directories["output_a"].is_dir()
            publishing.wait()
        else:
            assert not directories["output_a"].exists()
        return loaded

    def save(task, result):
        if task["slug"] == "a":
            assert input_deleted.wait(3)
        return save_member(task, result)

    worker = create("abc", handler=FunctionStage(load=lambda t: t["_input"].read_bytes(), compute=compute, save=save))
    monkeypatch.setattr(shards, "unpack_shard_tar", tracked_unpack)
    monkeypatch.setattr(shards, "publish_file", tracked_publish)
    monkeypatch.setattr(pipeline.shutil, "rmtree", tracked_remove)
    assert worker.run() == 0
    assert len(list((run / "latents").glob("*.tar"))) == 3
    assert json.loads((run / "workers/dit__worker.json").read_text())["completed"] == 3
    assert capsys.readouterr().out.count("ok=1 fail=0 gpu=") == 3
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("batch_size", [1, 2])
def test_stage_errors_are_isolated(shard_run, monkeypatch, batch_size):
    create, run, scratch = shard_run
    cleanup = Mock(side_effect=lambda: current_thread() is main_thread() or pytest.fail("CUDA on worker"))
    cuda = SimpleNamespace(is_available=lambda: True, empty_cache=cleanup)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    saved = []

    def load(t):
        if t["slug"] == "a":
            raise OSError("reader")
        return t["_input"].read_bytes()

    def compute(t, data, progress):
        if t["slug"] == "b":
            raise ValueError("compute")
        return data

    def save(t, data):
        if t["slug"] == "c":
            raise OSError("writer")
        saved.append(t["slug"])
        return save_member(t, data)

    worker = create("abcde", size=4, handler=FunctionStage(load=load, compute=compute, save=save),
                    config=PipelineConfig(batch_size=batch_size))
    assert worker.run() == 1
    assert sorted(saved) == ["d", "e"]
    assert sorted(p.stem for p in (run / "failures").iterdir()) == ["dit__a", "dit__b", "dit__c"]
    assert [p.name for p in (run / "latents").iterdir()] == ["shard_01.tar"]
    assert not list(scratch.iterdir())
    cleanup.assert_called_once_with()


def test_batch_failure_and_short_result_do_not_abort_later_batches():
    failures, completed = [], []
    def compute(items, progress):
        first = items[0][0]["n"]
        if first == 0:
            raise ValueError("bad batch")
        return [] if first == 2 else [i for _, i in items]
    stats = run_item_pipeline([dict(n=i) for i in range(5)], FunctionStage(compute_batch=compute),
                              config=PipelineConfig(batch_size=2),
                              on_complete=lambda t, v: completed.append(t["n"]),
                              on_error=lambda t, exc: failures.append(t["n"]))
    assert failures == [0, 1, 2, 3] and completed == [4]
    assert stats.items_failed == 4 and stats.items_ok == 1


def test_interrupt_removes_unused_inputs_and_drains_publish(shard_run, monkeypatch):
    create, run, scratch = shard_run
    prepared = Event()
    unpack = shards.unpack_shard_tar

    def track(src, dest):
        result = unpack(src, dest)
        if src.name == "shard_02.tar":
            prepared.set()
        return result

    def compute(task, data, progress):
        if task["slug"] == "b":
            assert prepared.wait(3)
            raise KeyboardInterrupt
        return data

    close = Mock()
    worker = create("abcd", handler=FunctionStage(load=lambda t: b"x", compute=compute, save=save_member, close=close),
                    config=PipelineConfig(shard_prefetch=2))
    monkeypatch.setattr(shards, "unpack_shard_tar", track)
    with pytest.raises(KeyboardInterrupt):
        worker.run()
    assert (run / "latents/shard_00.tar").is_file()
    assert not list(scratch.iterdir())
    close.assert_called_once_with()


@pytest.mark.parametrize("workers", [0, 3])
def test_publish_failure_retains_only_recoverable_output(shard_run, monkeypatch, workers):
    create, run, scratch = shard_run
    publish = shards.publish_file

    def fail(src, root, relative):
        if relative.endswith(".tar"):
            assert (current_thread() is main_thread()) == (workers == 0)
            raise OSError("upload failed")
        return publish(src, root, relative)

    monkeypatch.setattr(shards, "publish_file", fail)
    worker = create("a", handler=FunctionStage(compute=lambda *args: b"x", save=save_member),
                    config=PipelineConfig(shard_prefetch=0, shard_publish_workers=workers))
    assert worker.run() == 1
    retained, = scratch.iterdir()
    assert (retained / "shard_00.tar").is_file()
    assert str(retained) in (run / "failures/dit__a.json").read_text()
    assert worker.completed == 0


@pytest.mark.parametrize("env_mode", [False, True])
def test_shard_template_dry_run(tmp_path, env_mode):
    script = Path(__file__).resolve().parents[1] / "recipes/shard_pipeline_template.py"
    result = subprocess.run([sys.executable, "-S", str(script), *([] if env_mode else ["--dry-run"])],
                            cwd=tmp_path, env={**os.environ, "CU_DRY_RUN": str(int(env_mode))},
                            capture_output=True, text=True, check=True)
    assert "Dry run: role=embed" in result.stdout
    assert not list(tmp_path.iterdir())


def test_template_writes_a_complete_archive(tmp_path, monkeypatch):
    from recipes import shard_pipeline_template

    code = tmp_path / "code"
    code.mkdir()
    (code / "prompts.json").write_text('[{"slug":"example","prompt":"  morning   fog  "}]')
    monkeypatch.setattr(shards, "uses_drive_api", lambda: False)
    monkeypatch.delenv("CU_DRY_RUN", raising=False)
    monkeypatch.chdir(code)
    assert shard_pipeline_template.main(["--run-name", "demo"]) == 0
    out = tmp_path / "unpacked"
    shards.unpack_shard_tar(tmp_path / "runs/demo/embeds/shard_00.tar", out)
    assert (out / "example.pt").read_bytes() == b"morning fog"
    assert json.loads((out / "example.json").read_text())["bytes"] == 11


def test_last_compute_releases_input_before_writer_backpressure(shard_run, monkeypatch):
    create, _, scratch = shard_run
    removed = Event()
    last_compute = Event()
    remove = pipeline.shutil.rmtree

    def observe(path, **kwargs):
        remove(path, **kwargs)
        if Path(path).name.startswith("cu_in_"):
            assert last_compute.is_set()
            removed.set()

    def compute(task, data, progress):
        if task["slug"] == "b":
            last_compute.set()
        return data

    def save(task, data):
        assert removed.wait(3)
        return save_member(task, data)

    worker = create("ab", size=2, config=PipelineConfig(save_workers=1, save_buffer=1),
                    handler=FunctionStage(load=lambda t: t["_input"].read_bytes(), compute=compute, save=save))
    monkeypatch.setattr(pipeline.shutil, "rmtree", observe)
    assert worker.run() == 0
    assert not list(scratch.iterdir())
