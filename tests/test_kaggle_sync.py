"""Tests for chunked and Drive-OAuth-aware Kaggle project sync."""

import io
import tarfile
from pathlib import Path

from colab_ultra.backends import kaggle


def _make_project(tmp_path: Path, code_files: dict[str, bytes], data_files: dict[str, bytes]) -> Path:
    proj = tmp_path / "demo_proj"
    (proj / "code").mkdir(parents=True)
    (proj / "data").mkdir(parents=True)
    for name, content in code_files.items():
        (proj / "code" / name).write_bytes(content)
    for name, content in data_files.items():
        (proj / "data" / name).write_bytes(content)
    return tmp_path


def test_sync_skips_data_tar_when_drive_oauth_active(tmp_path: Path, monkeypatch):
    _make_project(
        tmp_path,
        code_files={"run.py": b"print('ok')\n"},
        data_files={"img1.png": b"x" * 1024, "img2.png": b"y" * 1024},
    )
    puts: list[tuple[str, bytes]] = []
    execs: list[str] = []

    monkeypatch.setattr(kaggle, "get_short_lived_drive_token", lambda: "tok-123")
    monkeypatch.setattr(kaggle, "jupyter_get_bytes", lambda *a, **kw: None)
    monkeypatch.setattr(kaggle, "jupyter_put_bytes", lambda _u, _t, path, data, **_kw: puts.append((path, data)))
    monkeypatch.setattr(kaggle, "jupyter_exec_ws", lambda _u, code, **_kw: execs.append(code))
    monkeypatch.delenv("COLAB_ULTRA_LAZY_DATA", raising=False)

    kaggle.sync_project_to_kaggle("https://kaggle.example", "demo_proj", str(tmp_path))

    assert len(puts) == 1
    assert puts[0][0] == "/content/_cu_sync_in_0.tar.gz"
    with tarfile.open(fileobj=io.BytesIO(puts[0][1]), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "code/run.py" in names
    assert "_cu_in_manifest.json" in names
    assert not any(n.startswith("data/") for n in names)
    assert "('models', 'data')" in execs[0]


def test_sync_chunks_large_inline_uploads(tmp_path: Path, monkeypatch):
    _make_project(
        tmp_path,
        code_files={
            "a.bin": b"a" * 600_000,
            "b.bin": b"b" * 600_000,
            "c.bin": b"c" * 600_000,
        },
        data_files={},
    )
    puts: list[tuple[str, bytes]] = []
    execs: list[str] = []

    monkeypatch.setattr(kaggle, "get_short_lived_drive_token", lambda: None)
    monkeypatch.setattr(kaggle, "jupyter_get_bytes", lambda *a, **kw: None)
    monkeypatch.setattr(kaggle, "jupyter_put_bytes", lambda _u, _t, path, data, **_kw: puts.append((path, data)))
    monkeypatch.setattr(kaggle, "jupyter_exec_ws", lambda _u, code, **_kw: execs.append(code))

    # 1.0 MiB chunk budget -> each 600 KB file forces a split (2 or 3 chunks)
    kaggle.sync_project_to_kaggle("https://kaggle.example", "demo_proj", str(tmp_path), max_chunk_mb=1.0)

    assert [p for p, _ in puts] == [
        "/content/_cu_sync_in_0.tar.gz",
        "/content/_cu_sync_in_1.tar.gz",
        "/content/_cu_sync_in_2.tar.gz",
    ]
    all_members: list[str] = []
    for _, raw in puts:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            all_members.extend(tf.getnames())
    assert {"code/a.bin", "code/b.bin", "code/c.bin", "_cu_in_manifest.json"} <= set(all_members)
    assert "/content/_cu_sync_in_2.tar.gz" in execs[0]


def test_sync_lazy_data_env_skips_drive_data_pull(tmp_path: Path, monkeypatch):
    _make_project(tmp_path, code_files={"run.py": b"pass\n"}, data_files={"d.bin": b"123"})
    execs: list[str] = []

    monkeypatch.setattr(kaggle, "get_short_lived_drive_token", lambda: "tok-123")
    monkeypatch.setattr(kaggle, "jupyter_get_bytes", lambda *a, **kw: None)
    monkeypatch.setattr(kaggle, "jupyter_put_bytes", lambda *a, **kw: None)
    monkeypatch.setattr(kaggle, "jupyter_exec_ws", lambda _u, code, **_kw: execs.append(code))
    monkeypatch.setenv("COLAB_ULTRA_LAZY_DATA", "1")

    kaggle.sync_project_to_kaggle("https://kaggle.example", "demo_proj", str(tmp_path))

    assert "('models',)" in execs[0]
    assert "('models', 'data')" not in execs[0]


def test_qwen21_drive_token_reads_refresh_file_and_retries_401(tmp_path: Path, monkeypatch):
    import importlib.util

    worker_path = Path(__file__).resolve().parents[1] / "recipes" / "qwen21_pipeline_worker.py"
    spec = importlib.util.spec_from_file_location("qwen21_pipeline_worker_test", worker_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    tok_file = tmp_path / ".cu_drive_token"
    tok_file.write_text("tok-old\n", encoding="utf-8")
    monkeypatch.setattr(mod, "DRIVE_TOKEN_FILE", tok_file)
    monkeypatch.setenv("DRIVE_ACCESS_TOKEN", "env-tok")

    assert mod._drive_token() == "tok-old"

    seen_auth: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int):
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class FakeSession:
        def request(self, method, url, headers=None, timeout=15, **kwargs):
            seen_auth.append((headers or {}).get("Authorization", ""))
            if len(seen_auth) == 1:
                tok_file.write_text("tok-new\n", encoding="utf-8")
                return FakeResp(401)
            return FakeResp(200)

    drive = mod._Drive("tok-old")
    monkeypatch.setattr(drive.http, "Session", FakeSession)
    resp = drive.request("GET")
    assert resp.status_code == 200
    assert seen_auth == ["Bearer tok-old", "Bearer tok-new"]
