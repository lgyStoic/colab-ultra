import argparse
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest

from colab_ultra import cli, shard_cli, staging
from colab_ultra.remote import shard_worker, shards


@pytest.mark.parametrize("name", ["", ".", "..", "a..b", "/x", "a/b", "a\\b", "\x00", "\x85", None])
def test_unsafe_name(name):
    assert not shards.safe_name(name)
    with pytest.raises(ValueError):
        shards.build_manifest([{"slug": name}], run_name="run")


def test_manifest_selection(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    tasks = [{"slug": f"task_{i}", "prompt": "morning fog", "seed": i} for i in range(205)]
    (code / "prompts.json").write_text(json.dumps({"prompts": tasks}))
    run = tmp_path / "run"
    manifest = shards.load_or_build_manifest(code, run, run_name="run", shard_size=2)
    entries = manifest["shards"]
    assert entries[0] == dict(index=0, id="shard_000", filename="shard_000.tar", count=2,
                              slugs=["task_0", "task_1"], tasks=tasks[:2])
    assert manifest["total_tasks"] == 205 and entries[-1]["count"] == 1
    assert shards.shard_id_for(99, 100) == "shard_99"
    (code / "prompts.json").unlink()
    assert shards.load_or_build_manifest(code, run, run_name="run") == manifest
    assert shards.parse_shard_range("5") == (5, 5)
    assert shards.parse_shard_range("2:8") == shards.parse_shard_range("2-8") == (2, 8)
    subset = shards.select_shards(entries[::-1], order="reverse", worker_index=1, worker_count=3, shard_range=(2, 8))
    assert [s["index"] for s in subset] == [7, 4]
    for invalid in ("2-", "3:0", "-1", "1.5", "x"):
        with pytest.raises(ValueError):
            shards.parse_shard_range(invalid)
    for kwargs in (dict(worker_index=1), dict(worker_count=1, worker_index=1), dict(order="random")):
        with pytest.raises(ValueError):
            shards.select_shards(entries, **kwargs)
    with pytest.raises(ValueError):
        shards.build_manifest([tasks[0]] * 2, run_name="run")
    with pytest.raises(ValueError):
        shards.build_manifest(tasks, run_name="../escape")
    with pytest.raises(ValueError):
        shards.build_manifest(tasks, run_name="run", shard_size=0)


@pytest.mark.parametrize("name,kind", [("../escape", tarfile.REGTYPE), ("/escape", tarfile.REGTYPE),
                                       ("link", tarfile.SYMTYPE), ("link", tarfile.LNKTYPE),
                                       ("C:/escape", tarfile.REGTYPE)])
def test_validate_entire_tar_before_extracting(tmp_path, name, kind):
    path = tmp_path / "shard.tar"
    with tarfile.open(path, "w") as tar:
        member = tarfile.TarInfo("first.pt")
        member.size = 1
        tar.addfile(member, io.BytesIO(b"x"))
        member = tarfile.TarInfo(name)
        member.type = kind
        member.linkname = "../escape"
        tar.addfile(member)
    with pytest.raises(ValueError):
        shards.unpack_shard_tar(path, tmp_path / "out")
    assert not (tmp_path / "out/first.pt").exists()


def test_atomic_pack_and_unpack(tmp_path):
    source = tmp_path / "input.pt"
    source.write_bytes(b"payload")
    tar = shards.pack_shard_tar(tmp_path / "a.tar", [(source, "dir/a.pt")])
    previous = tar.read_bytes()
    with pytest.raises(ValueError):
        shards.pack_shard_tar(tar, [(source, "../x")])
    assert tar.read_bytes() == previous
    out = tmp_path / "out"
    assert shards.unpack_shard_tar(tar, out) == [out / "dir/a.pt"]
    assert (out / "dir/a.pt").read_bytes() == b"payload"
    (out / "dir/a.pt").unlink()
    (out / "dir/a.pt").symlink_to(source)
    with pytest.raises(ValueError):
        shards.unpack_shard_tar(tar, out)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("size,mode", [(5 * 1024**2, "multipart"), (5 * 1024**2 + 1, "resumable")])
def test_upload_rereads_token_with_custom_headers_and_retries_once(tmp_path, monkeypatch, size, mode):
    token = tmp_path / "token"
    monkeypatch.setattr(shards, "DRIVE_TOKEN_FILE", token)
    monkeypatch.setenv("DRIVE_ACCESS_TOKEN", "env")
    client = shards.DriveClient("initial")
    assert shards.drive_token() == "env"
    token.write_text("fresh")
    src = tmp_path / "payload"
    src.write_bytes(b"x" * size)
    monkeypatch.setattr(client, "folder", Mock(return_value="parent"))
    monkeypatch.setattr(client, "find", Mock(return_value=None))
    attempts = []

    def request(method, url, *, headers, **kwargs):
        attempts.append((method, headers))
        response = Mock(status_code=200, headers={"Location": "https://upload.example/session"})
        if method == "PUT":
            assert url == response.headers["Location"] and "Authorization" not in headers
            assert kwargs["data"].read() == src.read_bytes()
        else:
            assert kwargs["params"]["uploadType"] == mode
            if mode == "multipart":
                assert "multipart/related" in headers["Content-Type"] and src.read_bytes() in kwargs["data"]
            else:
                assert headers["X-Upload-Content-Length"] == str(size)
            if len(attempts) == 1:
                token.write_text("rotated")
                response.status_code = 401
        return response

    monkeypatch.setattr(client.http, "Session", lambda: Mock(request=request))
    client.upload(src, ("p", "artifact"))
    assert [h.get("Authorization") for _, h in attempts] == (
        ["Bearer fresh", "Bearer rotated"] + ([None] if mode == "resumable" else []))


def test_drive_listing_and_incomplete_download(tmp_path, monkeypatch):
    client = shards.DriveClient("fallback")
    request = Mock(side_effect=[Mock(**{"json.return_value": {"files": [{"id": "a"}], "nextPageToken": "2"}}),
                                Mock(**{"json.return_value": {"files": [{"id": "b"}]}})])
    monkeypatch.setattr(client, "request", request)
    assert client.list_folder("root") == [{"id": "a"}, {"id": "b"}]
    first, second = [c.kwargs["params"] for c in request.call_args_list]
    assert first["pageSize"] == 1000 and first["supportsAllDrives"] == first["includeItemsFromAllDrives"] == "true"
    assert second == dict(first, pageToken="2")
    from unittest.mock import MagicMock
    response = MagicMock()
    response.__enter__.return_value.iter_content.return_value = [b"a"]
    monkeypatch.setattr(client, "request", Mock(return_value=response))
    dest = tmp_path / "download"
    dest.write_bytes(b"old")
    with pytest.raises(OSError, match="Incomplete"):
        client.download(dict(id="remote", size=2), dest)
    assert dest.read_bytes() == b"old"


def test_per_thread_sessions_and_shared_folder_cache(monkeypatch):
    client = shards.DriveClient("test")
    factory = Mock(side_effect=lambda: Mock())
    monkeypatch.setattr(client.http, "Session", factory)
    barrier = Barrier(2)

    def request_twice():
        barrier.wait(timeout=5)
        return client.request("GET"), client.request("GET")

    with ThreadPoolExecutor(max_workers=2) as pool:
        pairs = [future.result() for future in [pool.submit(request_twice) for _ in range(2)]]
    assert factory.call_count == 2 and all(a is b for a, b in pairs)
    assert pairs[0][0] is not pairs[1][0]
    monkeypatch.setattr(client, "find", Mock(side_effect=[{"id": "p"}, {"id": "child"}]))
    assert client.folder(("p", "child")) == "child" and client.folder(("p",)) == "p"
    assert client.find.call_count == 2


def test_cli_plan_status_clean(tmp_path, capsys):
    args = ["-p", "project", "--hub", str(tmp_path)]
    cli.main(["shard", "plan", *args, "--run-name", "demo", "--demo", "3", "--shard-size", "2", "--json"])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["total_shards"] == 2
    run = shard_cli.resolve_run_dir(tmp_path, "project")
    assert run.name == "demo"
    tar = run / "embeds/shard_00.tar"
    tar.parent.mkdir()
    tar.write_bytes(b"data")
    cli.main(["shard", "status", *args, "--json"])
    status = json.loads(capsys.readouterr().out)
    assert status["stages"]["embed"]["counts"] == dict(queued=1, running=0, done=2, failed=0)
    cli.main(["shard", "clean", *args, "--stage", "embed"])
    assert "shard_00.tar" in capsys.readouterr().out and tar.exists()
    cli.main(["shard", "clean", *args, "--stage", "embed", "--yes"])
    assert not tar.exists() and (run / "manifest.json").exists()


def test_status_stale_failures_final_images_and_cleanup(tmp_path):
    run = tmp_path / "run"
    shards.write_manifest(run, shards.build_manifest([dict(slug=s) for s in "abc"], run_name="run", shard_size=2))
    for slug in "ab":
        (run / f"{slug}.webp").write_bytes(b"image")
    shards.write_worker_heartbeat(run, "vae", "w", status="running", shard_id="shard_01", last_slug="c")
    shards.record_task_failure(run, "embed", "c", "w", "bad input")
    states = shards.inspect_run_status(run)["stages"]
    assert states["dit"]["done_shards"] == 1 and states["dit"]["shards"][0]["bytes"] == 10
    assert states["vae"]["counts"] == dict(done=2, running=1, queued=0, failed=0)
    assert states["embed"]["failures"]["c"]["error"] == "bad input"
    assert states["embed"]["counts"]["failed"] == 1
    stale = shards.inspect_run_status(run, stale_worker_sec=0)["stages"]["vae"]
    assert stale["workers"]["w"]["stale"] and stale["counts"]["queued"] == 1
    shards.clear_stage_artifacts(run, "vae")
    assert (run / "a.webp").exists() and not (run / "workers/vae__w.json").exists()
    assert (run / "failures/embed__c.json").exists()
    shards.clear_stage_artifacts(run, "vae", include_outputs=True)
    assert not (run / "a.webp").exists()


def test_sync_prunes_obsolete_runtime_in_fixture(tmp_path):
    target = tmp_path / "scripts/cu_remote"
    target.mkdir(parents=True)
    stale = target / "queue.py"
    stale.write_text("obsolete")
    staging.sync_remote(tmp_path)
    assert not stale.exists()
    for module in (shards, shard_worker, shard_worker.pipeline):
        source = Path(module.__file__)
        assert (target / source.name).read_bytes() == source.read_bytes()


def test_selection_options_and_incomplete_shard_retry(tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    (code / "prompts.json").write_text(json.dumps([dict(slug=s) for s in "abc"]))
    monkeypatch.setattr(shards, "uses_drive_api", lambda: False)
    parser = argparse.ArgumentParser()
    shard_worker.add_arguments(parser)
    monkeypatch.setenv("COLAB_ULTRA_SHARD_ORDER", "reverse")
    settings = dict(shard_worker.DEFAULTS, run_name="test", output_format="png", poll_interval_sec=0.001,
                    drive_wait_sec=0)
    shard_worker.configure(settings, parser.parse_args(["--shard-size", "2", "--no-wait-for-upstream"]))
    seen = []

    def process(task, progress):
        slug = task["slug"]
        seen.append(slug)
        if slug == "a" and seen.count("a") == 1:
            raise ValueError("bad prompt")
        p = task["_output_dir"] / (slug + ".pt")
        p.write_bytes(b"data")
        return p, {}

    assert shard_worker.run_stage("embed", "w", settings, code, process) == 1
    run = tmp_path / "runs/test"
    assert seen == ["c", "a", "b"] and not (run / "embeds/shard_00.tar").exists()
    assert shard_worker.run_stage("embed", "w", settings, code, process) == 0
    assert seen == ["c", "a", "b", "a", "b"]
    assert shards.inspect_run_status(run)["stages"]["embed"]["all_done"]


def test_concurrent_worker_finishes_next_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(shards, "uses_drive_api", lambda: False)
    code = tmp_path / "code"
    code.mkdir()
    (code / "prompts.json").write_text('[{"slug":"a"},{"slug":"b"}]')
    run = tmp_path / "runs/run"
    seen = []
    settings = dict(shard_worker.DEFAULTS, shard_size=1, run_name="run", output_format="png")

    def process(task, progress):
        seen.append(task["slug"])
        path = task["_output_dir"] / "result.pt"
        path.write_bytes(b"tensor")
        shards.pack_shard_tar(run / "embeds/shard_01.tar", [(path, "b.pt")])
        return path, {}

    assert shard_worker.run_stage("embed", "w", settings, code, process) == 0
    assert seen == ["a"]
    assert shards.inspect_run_status(run)["stages"]["embed"]["done_shards"] == 2


def test_wait_for_upstream_and_no_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(shards, "uses_drive_api", lambda: False)
    code = tmp_path / "code"
    code.mkdir()
    (code / "prompts.json").write_text('[{"slug":"a"}]')
    run = tmp_path / "runs/run"
    settings = dict(shard_worker.DEFAULTS, run_name="run", output_format="png", wait_for_upstream=False,
                    drive_wait_sec=1, poll_interval_sec=0.1)
    seed = tmp_path / "seed.pt"
    seed.write_bytes(b"tensor")

    def process(task, progress):
        assert task["_input"].read_bytes() == seed.read_bytes()
        return seed, {}

    processor = Mock(side_effect=process)
    assert shard_worker.run_stage("dit", "worker", settings, code, processor) == 0
    processor.assert_not_called()
    settings["wait_for_upstream"] = True
    def upstream(_delay):
        shards.pack_shard_tar(run / "embeds/shard_00.tar", [(seed, "a.pt")])

    monkeypatch.setattr(shard_worker.pipeline.time, "sleep", upstream)
    assert shard_worker.run_stage("dit", "worker", settings, code, processor) == 0
    processor.assert_called_once()
    assert shards.inspect_run_status(run)["stages"]["dit"]["all_done"]
