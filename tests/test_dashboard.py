import base64
import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from colab_ultra import cli, dashboard


_SOCKET_CONNECT = socket.socket.connect
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNwCDrwHwAEegJSrNYUngAAAABJRU5ErkJggg=="
)


@pytest.fixture
def mocks(monkeypatch):
    ccu = object()
    vms = [{"endpoint": "kaggle-1", "telemetry": {"gpu": {"name": "NVIDIA Tesla T4"}}}]
    inspect = Mock(return_value=(ccu, vms))
    payload = Mock(return_value={
        "ok": True, "paid_balance": 14.25, "burn_rate_hourly": 0.5,
        "kaggle_free_gpu_hours_left": 12.5, "active_vms_count": 1,
        "vms": [{"endpoint": "kaggle-1", "accelerator": "T4x2", "provider": "kaggle"}],
    })
    monkeypatch.setattr(dashboard, "inspect_all_vms", inspect)
    monkeypatch.setattr(dashboard, "build_agent_status_payload", payload)
    return SimpleNamespace(inspect=inspect, payload=payload, ccu=ccu, vms=vms)


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "demo" / "runs"
    new_run = root / "new run"
    old_run = root / "old run"
    for run in (new_run, old_run, root / "empty"):
        run.mkdir(parents=True)
    images = {new_run / "scene #2.PNG": 30, new_run / "scene 1.png": 20, old_run / "scene 0.png": 40}
    for path, mtime in images.items():
        path.write_bytes(PNG)
        os.utime(path, (mtime, mtime))
    stats = {
        "vae_sec": 0.2, "embed_sec": 2.3, "dit_sec": 5.6,
        "embed_worker": "embed-1", "dit_worker": "dit-1", "vae_worker": "vae-1",
        "active_attention_backend": "flash_attention", "output_size": [512, 768],
        "peak_vram_bytes": 12345, "seed": 0,
    }
    (new_run / "scene #2.json").write_text(json.dumps({**stats, "other": "ignore me"}), encoding="utf-8")
    (new_run / "scene 1.json").write_text("{malformed", encoding="utf-8")
    (new_run / "notes.txt").write_text("not an image", encoding="utf-8")
    for run, mtime in ((new_run, 15), (old_run, 10)):
        os.utime(run, (mtime, mtime))
    return SimpleNamespace(root=root, stats=stats, new_run=new_run)


def test_build_snapshot(mocks, runs, tmp_path):
    snapshot = dashboard.build_snapshot("demo", drive_hub=tmp_path, telemetry_cache=dashboard._TelemetryCache())
    assert snapshot["storage_mode"] == "drive-shards"
    assert not snapshot["manifest_exists"]
    assert set(snapshot["stages"]) == {"embed", "dit", "vae"}
    assert snapshot["telemetry"]["vms"][0]["gpu_name"] == "NVIDIA Tesla T4"
    mocks.payload.assert_called_once_with(mocks.ccu, mocks.vms)

    assert [run["run_name"] for run in snapshot["gallery"]] == ["new run", "old run"]
    first, second = snapshot["gallery"][0]["items"]
    assert first == {
        "slug": "scene #2", "file_name": "scene #2.PNG", "mtime": 30,
        "url": "/api/image/new%20run/scene%20%232.PNG", "stats": runs.stats,
    }
    assert second["slug"] == "scene 1"
    assert second["stats"] == {}


def test_telemetry_cache_ttl_and_error_fallback(mocks, monkeypatch):
    now = 10.0
    monkeypatch.setattr(dashboard, "time", SimpleNamespace(monotonic=lambda: now))
    cache = dashboard._TelemetryCache()

    def snapshot():
        return dashboard.build_snapshot("demo", drive_hub="", telemetry_cache=cache)["telemetry"]

    first = snapshot()
    now = 19.99
    assert snapshot() == first
    mocks.inspect.assert_called_once_with()
    mocks.payload.assert_called_once_with(mocks.ccu, mocks.vms)

    mocks.inspect.side_effect = TimeoutError("telemetry offline")
    now = 20.0
    failure = {"ok": False, "loading": False, "error": "TimeoutError: telemetry offline", "vms": []}
    assert snapshot() == failure
    now = 23.0
    assert snapshot() == failure
    assert mocks.inspect.call_count == 2
    assert mocks.payload.call_count == 1

    mocks.inspect.side_effect = None
    now = 30.0
    assert snapshot() == first
    assert mocks.inspect.call_count == 3
    assert mocks.payload.call_count == 2


@pytest.fixture
def running_server(mocks, runs, tmp_path, monkeypatch):
    @contextmanager
    def serve():
        with dashboard.create_dashboard_server("127.0.0.1", 0, project="demo", drive_hub=tmp_path) as httpd:
            assert isinstance(httpd, ThreadingHTTPServer)
            reject_offline = socket.socket.connect

            def connect(sock, address):
                if address == httpd.server_address:
                    return _SOCKET_CONNECT(sock, address)
                return reject_offline(sock, address)

            with monkeypatch.context() as patch:
                patch.setattr(socket.socket, "connect", connect)
                thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
                thread.start()
                try:
                    yield httpd
                finally:
                    httpd.shutdown()
                    thread.join(timeout=5)

    return serve


@pytest.fixture
def server(running_server):
    with running_server() as httpd:
        yield httpd


def _request(server, method, path, headers=None, *, timeout=5):
    conn = HTTPConnection(*server.server_address, timeout=timeout)
    try:
        conn.request(method, path, headers=headers or {})
        response = conn.getresponse()
        body = response.read()
        return response.status, response.getheader("Content-Type"), body
    finally:
        conn.close()


def _live_snapshot(server, *, timeout=5):
    status, content_type, body = _request(server, "GET", "/api/snapshot", timeout=timeout)
    assert (status, content_type) == (200, "application/json; charset=utf-8")
    return json.loads(body)


def _wait_for_telemetry(server, *, ok):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        snapshot = _live_snapshot(server)
        telemetry = snapshot["telemetry"]
        if not telemetry.get("loading") and telemetry["ok"] is ok:
            return snapshot
        time.sleep(0.01)
    pytest.fail(f"Telemetry did not settle with ok={ok}")


def test_live_dashboard_and_snapshot(server):
    status, content_type, body = _request(server, "GET", "/")
    assert (status, content_type) == (200, "text/html; charset=utf-8")
    assert b"snapshot.stages" in body and b"/api/stage/" in body
    assert _live_snapshot(server)["storage_mode"] == "drive-shards"


def test_live_snapshot_does_not_block_on_slow_telemetry(running_server, mocks):
    started = threading.Event()
    release = threading.Event()

    def inspect():
        started.set()
        release.wait()
        return mocks.ccu, mocks.vms

    mocks.inspect.side_effect = inspect
    with running_server() as server:
        try:
            assert started.wait(timeout=2), "Server did not start warming telemetry before the first request"
            before = time.monotonic()
            snapshot = _live_snapshot(server, timeout=0.75)
            assert time.monotonic() - before < 1
            assert snapshot["telemetry"] == {"ok": False, "loading": True, "error": None, "vms": []}
            assert _live_snapshot(server, timeout=0.75)["telemetry"] == snapshot["telemetry"]
            mocks.inspect.assert_called_once_with()
            mocks.payload.assert_not_called()
        finally:
            release.set()

        telemetry = _wait_for_telemetry(server, ok=True)["telemetry"]
        assert telemetry["active_vms_count"] == len(telemetry["vms"]) == 1
        assert telemetry["vms"][0]["gpu_name"] == "NVIDIA Tesla T4"
        mocks.payload.assert_called_once_with(mocks.ccu, mocks.vms)


def test_live_snapshot_serves_stale_telemetry_during_refresh(running_server, mocks, monkeypatch):
    now = 10.0
    monkeypatch.setattr(dashboard, "time", SimpleNamespace(monotonic=lambda: now))
    started = threading.Event()
    release = threading.Event()

    def inspect():
        started.set()
        release.wait()
        raise TimeoutError("refresh failed")

    with running_server() as server:
        first = _wait_for_telemetry(server, ok=True)["telemetry"]
        mocks.inspect.side_effect = inspect
        try:
            now = 19.99
            assert _live_snapshot(server)["telemetry"] == first
            mocks.inspect.assert_called_once_with()

            now = 20.0
            assert _live_snapshot(server, timeout=0.75)["telemetry"] == first
            assert started.wait(timeout=2)
            assert _live_snapshot(server, timeout=0.75)["telemetry"] == first
            assert mocks.inspect.call_count == 2
        finally:
            release.set()

        failed = _wait_for_telemetry(server, ok=False)["telemetry"]
        assert failed == {"ok": False, "loading": False, "error": "TimeoutError: refresh failed", "vms": []}
        assert _live_snapshot(server)["telemetry"] == failed
        assert mocks.inspect.call_count == 2


def test_live_image_and_containment(server, runs, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.png").write_bytes(PNG)
    (runs.root / "linked-run").symlink_to(outside, target_is_directory=True)
    (runs.new_run / "linked-file.png").symlink_to(outside / "private.png")
    (runs.new_run / "renamed-text.png").symlink_to(runs.new_run / "notes.txt")
    (outside / "private.json").write_text('{"seed": -1}', encoding="utf-8")
    (runs.new_run / "scene 1.json").unlink()
    (runs.new_run / "scene 1.json").symlink_to(outside / "private.json")

    assert _request(server, "GET", "/api/image/new%20run/scene%20%232.PNG") == (200, "image/png", PNG)
    assert _request(server, "GET", "/api/image/new%20run/missing.png")[0] == 404
    for path in (
        "../outside/private.png", "new%20run/../old%20run/scene%200.png", "%2e%2e/private.png",
        "new%20run/%2e%2e%2fold%20run%2fscene%200.png", "linked-run/private.png", "new%20run/linked-file.png",
        "new%20run/notes.txt", "new%20run/renamed-text.png",
    ):
        assert _request(server, "GET", f"/api/image/{path}")[0] in (400, 404)

    snapshot = json.loads(_request(server, "GET", "/api/snapshot")[2])
    assert all(run["run_name"] != "linked-run" for run in snapshot["gallery"])
    new_run = next(run for run in snapshot["gallery"] if run["run_name"] == "new run")
    assert [item["slug"] for item in new_run["items"]] == ["scene #2", "scene 1"]
    assert new_run["items"][1]["stats"] == {}


def test_live_clear_requires_same_origin_and_safe_stage(server, runs):
    tar = runs.root / "pipe_demo/embeds/shard_00.tar"
    tar.parent.mkdir(parents=True)
    tar.write_bytes(b"shard")
    path = "/api/stage/embed/clear"
    assert _request(server, "POST", "/api/stage/other/clear")[0] == 400
    assert _request(server, "POST", path, {"Host": "attacker.test"})[0] == 400
    assert _request(server, "POST", path, {"Origin": "https://attacker.test"})[0] == 403
    assert tar.exists()
    assert _request(server, "POST", path)[0] == 200
    assert not tar.exists()


def test_dashboard_cli_parser_and_dispatch(monkeypatch):
    args = cli.build_parser().parse_args(["dashboard", "--port", "9999", "--no-open", "--project", "demo"])
    assert vars(args) == {
        "cmd": "dashboard", "host": "127.0.0.1", "port": 9999, "project": "demo",
        "no_open": True, "run_name": None,
    }
    command = Mock()
    monkeypatch.setattr(cli, "cmd_dashboard", command)
    cli.main(["dashboard", "--port", "9999", "--no-open", "--project", "demo"])
    command.assert_called_once_with(args)


def test_dynamic_project_selection(server, tmp_path):
    from colab_ultra.remote.shards import build_manifest, write_manifest

    run = tmp_path / "other" / "runs" / "selected"
    write_manifest(run, build_manifest([{"slug": "one"}], run_name="selected"))
    status, _, body = _request(server, "GET", "/api/snapshot?project=other")
    snapshot = json.loads(body)
    assert status == 200 and snapshot["run_name"] == "selected"
    assert snapshot["manifest_exists"] and snapshot["total_tasks"] == 1
    assert "other" in snapshot["projects"]
    assert _request(server, "GET", "/api/snapshot?project=../bad")[0] == 400
    config = tmp_path / "other/code/pipeline_worker.json"
    config.parent.mkdir()
    config.write_text('{"run_name": "configured"}')
    assert dashboard._resolve_run_dir(tmp_path, "other", None).name == "configured"
    assert dashboard._resolve_run_dir(tmp_path, "other", "override").name == "override"
