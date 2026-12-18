import json
import ssl
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import requests
from urllib3.exceptions import MaxRetryError, SSLError as Urllib3SSLError

from colab_ultra import cli, session
from colab_ultra.backends import kaggle


def response(status=200, data=None):
    result = requests.Response()
    result.status_code = status
    result.url = "https://api.kaggle.com/v1/test"
    result._content = json.dumps(data or {}).encode("utf-8")
    return result


def wrapped_tls_error(error):
    return requests.exceptions.SSLError(MaxRetryError(None, "/test", Urllib3SSLError(error)))


def http_error(status):
    return requests.HTTPError(response=response(status))


@pytest.fixture
def api(monkeypatch):
    post = Mock()
    sleep = Mock()
    monkeypatch.setattr(kaggle.requests, "post", post)
    monkeypatch.setattr(kaggle.time, "sleep", sleep)
    monkeypatch.setattr(kaggle, "load_kaggle_token", lambda: "test-token")
    return SimpleNamespace(post=post, sleep=sleep, headers=kaggle._kaggle_headers())


@pytest.mark.parametrize("failure", [
    requests.exceptions.ConnectTimeout("connect timeout"),
    requests.exceptions.ReadTimeout("read timeout"),
    requests.exceptions.ConnectionError("connection reset"),
    wrapped_tls_error(ssl.SSLEOFError(8, "TLS EOF")),
    requests.exceptions.SSLError("[SSL: UNEXPECTED_EOF_WHILE_READING]"),
    requests.exceptions.SSLError("EOF occurred in violation of protocol"),
    response(502), response(503), response(504),
])
def test_post_retries_transient_failures(api, failure):
    success = response()
    api.post.side_effect = [failure, failure, success]
    payload = {"name": "session"}
    assert kaggle._kaggle_post("/service/method", payload) is success
    assert api.post.call_args_list == [
        call(f"{kaggle.KAGGLE_API_BASE}/service/method", json=payload, headers=api.headers, timeout=15.0)
    ] * 3
    assert api.sleep.call_args_list == [call(1.0), call(2.0)]


def test_post_follows_exception_cause_and_context(api):
    error = requests.exceptions.SSLError("outer error")
    error.__cause__ = RuntimeError("wrapper")
    error.__cause__.__context__ = ssl.SSLEOFError(8, "TLS EOF")
    api.post.side_effect = [error, response()]
    assert kaggle._kaggle_post("service/method", {}).status_code == 200
    api.sleep.assert_called_once_with(1.0)


@pytest.mark.parametrize("error", [
    requests.exceptions.SSLError("generic TLS error"),
    requests.exceptions.SSLError("SSLEOFError"),
    wrapped_tls_error(ssl.SSLCertVerificationError(1, "invalid certificate")),
    wrapped_tls_error(ssl.SSLCertVerificationError(1, "UNEXPECTED_EOF_WHILE_READING")),
    requests.exceptions.SSLError("CERTIFICATE_VERIFY_FAILED: EOF occurred in violation of protocol"),
    requests.exceptions.InvalidURL("bad URL"),
])
def test_post_does_not_retry_permanent_exceptions(api, error):
    api.post.side_effect = error
    with pytest.raises(type(error)) as raised:
        kaggle._kaggle_post("service/method", {})
    assert raised.value is error
    api.post.assert_called_once()
    api.sleep.assert_not_called()


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 429, 500, 501])
def test_post_does_not_retry_other_http_statuses(api, status):
    failure = response(status)
    api.post.return_value = failure
    result = kaggle._kaggle_post("service/method", {})
    assert result is failure
    with pytest.raises(requests.HTTPError):
        result.raise_for_status()
    api.post.assert_called_once()
    api.sleep.assert_not_called()


@pytest.mark.parametrize("attempts", [1, 2, 3])
def test_post_transport_retry_limit(api, attempts):
    error = requests.exceptions.ReadTimeout("network timeout")
    api.post.side_effect = error
    url = "https://api.kaggle.com/v1/service/method"
    with pytest.raises(requests.exceptions.ReadTimeout) as raised:
        kaggle._kaggle_post(url, {}, headers={}, timeout=2.5, max_attempts=attempts)
    assert raised.value is error
    assert api.post.call_args_list == [call(url, headers={}, json={}, timeout=2.5)] * attempts
    assert api.sleep.call_args_list == [call(2.0 ** i) for i in range(attempts - 1)]


def test_post_gateway_retry_limit(api):
    failure = response(503)
    api.post.return_value = failure
    assert kaggle._kaggle_post("service/method", {}) is failure
    assert api.post.call_count == 3
    assert api.sleep.call_args_list == [call(1.0), call(2.0)]


def test_post_requires_positive_attempt_count(api):
    with pytest.raises(ValueError, match="max_attempts must be positive"):
        kaggle._kaggle_post("service/method", {}, max_attempts=0)
    api.post.assert_not_called()
    api.sleep.assert_not_called()


def test_quota_retries_once_and_uses_cache_on_failure(api, tmp_path):
    cache = tmp_path / "quota.json"
    cache.write_text('{"gpu_remaining_hours": 4}')
    api.post.side_effect = requests.exceptions.ReadTimeout("quota timeout")
    assert kaggle.get_kaggle_quota(cache_path=cache) == {
        "configured": True, "error": "quota timeout", "cache": {"gpu_remaining_hours": 4},
    }
    assert api.post.call_args_list == [call(
        f"{kaggle.KAGGLE_API_BASE}/kernels.KernelsApiService/GetAcceleratorQuotaStatistics",
        headers=api.headers, json={}, timeout=8.0,
    )] * 2
    api.sleep.assert_called_once_with(1.0)


def test_quota_recovers_from_gateway_error(api, tmp_path):
    cache = tmp_path / "quota.json"
    api.post.side_effect = [response(502), response(data={
        "gpuQuota": {"totalTimeAllowed": "108000s", "timeUsed": "3600s"},
    })]
    quota = kaggle.get_kaggle_quota(timeout=2.0, cache_path=cache)
    assert quota["gpu_remaining_hours"] == 29.0
    assert json.loads(cache.read_text())["gpu_remaining_hours"] == 29.0
    assert [item.kwargs["timeout"] for item in api.post.call_args_list] == [2.0, 2.0]
    api.sleep.assert_called_once_with(1.0)


def test_resolve_carrier_retries(api):
    api.post.side_effect = [requests.exceptions.ConnectionError(), response(data={
        "kernels": [{"ref": "owner/other"}, {"ref": "owner/colab-ultra"}],
    })]
    assert kaggle.resolve_carrier_slug({}) == "owner/colab-ultra"
    assert api.post.call_args_list == [call(
        f"{kaggle.KAGGLE_API_BASE}/kernels.KernelsApiService/ListKernels",
        headers=api.headers, json={"mine": True, "pageSize": 30}, timeout=15.0,
    )] * 2
    api.sleep.assert_called_once_with(1.0)


@pytest.fixture
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(kaggle, "KAGGLE_SESSIONS_PATH", tmp_path / "kaggle_sessions.json")
    return kaggle


@pytest.fixture
def provision(monkeypatch, api, registry):
    monkeypatch.setattr(kaggle, "jupyter_ensure_kernel_id", Mock(return_value="kernel"))
    monkeypatch.setattr(kaggle, "jupyter_exec_ws", Mock())
    return SimpleNamespace(
        cfg={"kaggle_carrier_slug": "owner/carrier"},
        pending=response(data={"name": "operations/123", "metadata": {"kernelSessionId": 123}}),
        done=response(data={"name": "operations/123", "done": True,
                            "response": {"jupyterUrl": "https://vm.invalid/"}}),
    )


@pytest.mark.parametrize("choice, shape, accelerator, label", [
    ("CPU", None, "CPU", "4vCPU-30GB (Free)"),
    ("none", None, "CPU", "4vCPU-30GB (Free)"),
    ("OFF", None, "CPU", "4vCPU-30GB (Free)"),
    ("Kaggle-CPU", None, "CPU", "4vCPU-30GB (Free)"),
    ("TPU", "TpuV5E8", "TPU-v5e8", "TPU-20h/wk (Free)"),
    ("v5e8", "TpuV5E8", "TPU-v5e8", "TPU-20h/wk (Free)"),
    ("v3-8", "TpuV5E8", "TPU-v5e8", "TPU-20h/wk (Free)"),
    ("P100", "NvidiaTeslaP100", "P100", "1xP100-16GB (Free)"),
    ("T4x2", "NvidiaTeslaT4", "T4x2", "2xT4-30GB (Free)"),
])
def test_create_machine_shape_and_poll_retries(api, provision, choice, shape, accelerator, label):
    api.post.side_effect = [wrapped_tls_error(ssl.SSLEOFError()), provision.pending,
                            response(504), provision.done]
    vm = kaggle.spin_up_kaggle_session("test", choice, provision.cfg, "")
    payload = {"slug": "owner/carrier", "language": "python", "kernelType": "notebook",
               "enableInternet": True}
    if shape:
        payload["machineShape"] = shape
    assert api.post.call_args_list == [call(
        f"{kaggle.KAGGLE_API_BASE}/kernels.KernelsApiService/CreateKernelSession",
        headers=api.headers, json=payload, timeout=25,
    )] * 2 + [call(
        f"{kaggle.KAGGLE_API_BASE}/common.OperationsService/GetOperation",
        headers=api.headers, json={"name": "operations/123"}, timeout=15.0,
    )] * 2
    assert api.sleep.call_args_list == [call(1.0), call(3.0), call(1.0)]
    assert vm["accelerator"] == accelerator
    assert vm["shape"] == label
    assert vm["proxy_url"] == "https://vm.invalid"
    assert vm["session_id"] == 123
    assert kaggle._load_kaggle_sessions() == {"test": vm}


@pytest.mark.parametrize("metadata", [None, {"state": "ALLOCATING", "message": "waiting for resources"}])
def test_creation_timeout_includes_latest_metadata_and_retries_cancel(api, provision, metadata):
    final_poll = {"name": "operations/123", "done": False}
    if metadata is not None:
        final_poll["metadata"] = metadata
    earlier_poll = dict(final_poll, metadata={"state": "QUEUED"}) if metadata else final_poll
    api.post.side_effect = [provision.pending] + [response(data=earlier_poll)] * 59 + [
        response(data=final_poll), requests.exceptions.ConnectionError(), response(),
    ]
    with pytest.raises(RuntimeError) as raised:
        kaggle.spin_up_kaggle_session("test", "CPU", provision.cfg, "")
    expected = "Kaggle 会话启动失败: Timed out waiting for CreateKernelSession"
    if metadata is not None:
        expected += f" (metadata={metadata})"
    assert str(raised.value) == expected
    assert api.post.call_count == 63
    assert api.post.call_args_list[-2:] == [call(
        f"{kaggle.KAGGLE_API_BASE}/kernels.KernelsApiService/CancelKernelSession",
        headers=api.headers, json={"kernelSessionId": 123}, timeout=10,
    )] * 2
    assert api.sleep.call_args_list == [call(3.0)] * 60 + [call(1.0)]
    assert kaggle._load_kaggle_sessions() == {}


@pytest.mark.parametrize("status", [200, 404])
def test_shutdown_retries_and_accepts_missing_session(api, status):
    api.post.side_effect = [response(503), response(status)]
    assert kaggle.shut_down_kaggle_session({"name": "test", "endpoint": "kaggle-123"}, flush_outputs=False)
    assert api.post.call_args_list == [call(
        f"{kaggle.KAGGLE_API_BASE}/kernels.KernelsApiService/CancelKernelSession",
        headers=api.headers, json={"kernelSessionId": 123}, timeout=15.0,
    )] * 2
    api.sleep.assert_called_once_with(1.0)


@pytest.mark.parametrize("status, active", [("RUNNING", True), ("COMPLETE", False)])
def test_status_without_proxy_retries(api, status, active):
    api.post.side_effect = [requests.exceptions.Timeout(), response(data={"status": status})]
    assert kaggle.kaggle_active({"name": "test", "slug": "owner/carrier"}) is active
    assert api.post.call_args_list == [call(
        f"{kaggle.KAGGLE_API_BASE}/kernels.KernelsApiService/GetKernelSessionStatus",
        headers=api.headers, json={"userName": "owner", "kernelSlug": "carrier"}, timeout=10,
    )] * 2
    api.sleep.assert_called_once_with(1.0)


@pytest.mark.parametrize("gpu", ["T4x2", "2xT4", "dual-t4", "Kaggle", "Kaggle T4", "P100", "Kaggle_CPU"])
def test_kaggle_gpu_spec_compatibility(gpu):
    assert kaggle.is_kaggle_gpu_spec(gpu)


@pytest.mark.parametrize("gpu", ["CPU", "NONE", "OFF", "L4", "T4", "v5e8"])
def test_other_gpu_specs_are_unchanged(gpu):
    assert not kaggle.is_kaggle_gpu_spec(gpu)
    assert kaggle.is_kaggle_gpu_spec(gpu, force_kaggle=True)


@pytest.mark.parametrize("proxy_visible", [True, False])
@pytest.mark.parametrize("flags, expected", [
    (["--kaggle", "--cpu"], "CPU"),
    (["--kaggle", "--gpu", "cpu"], "CPU"),
    (["--kaggle", "--gpu", "NONE"], "CPU"),
    (["--kaggle", "--gpu", "OFF"], "CPU"),
    (["--kaggle", "--tpu", "v5e8"], "v5e8"),
    (["--gpu", "KAGGLECPU"], "KAGGLECPU"),
    (["--kaggle"], "T4x2"),
    (["--gpu", "P100"], "P100"),
    (["--cpu"], None),
    (["--gpu", "CPU"], None),
    (["--gpu", "NONE"], None),
    (["--gpu", "OFF"], None),
    (["--tpu", "v5e8"], None),
    (["--gpu", "KAGGLECPU", "--colab"], None),
])
def test_cmd_up_routing_and_zero_kaggle_rate(monkeypatch, tmp_path, api, provision, flags, expected, proxy_visible):
    api.post.side_effect = [provision.pending, provision.done]
    start_kaggle = Mock(wraps=kaggle.spin_up_kaggle_session)
    start_colab = Mock()
    monkeypatch.setattr(session, "spin_up_kaggle_session", start_kaggle)
    monkeypatch.setattr(session, "_spin_up_single_session", start_colab)
    monkeypatch.setattr(session, "load_config", lambda: provision.cfg)
    monkeypatch.setattr(session, "resolve_colab_bin", lambda: "fake-colab")
    monkeypatch.setattr(session, "colab_state", Mock(sync_sessions=Mock(return_value=({}, []))))
    monkeypatch.setattr(session, "PROBE_LOCAL_PATH", "")
    monkeypatch.setattr(session, "render_dashboard", Mock())
    ccu = SimpleNamespace(paid_compute_units_balance=20, consumption_rate_hourly=1)
    monkeypatch.setattr(session, "inspect_all_vms", lambda: (
        ccu, list(kaggle._load_kaggle_sessions().values()) if proxy_visible else [],
    ))
    quota = Mock()
    monkeypatch.setattr(session, "get_kaggle_quota", quota)

    args = cli.build_parser().parse_args(["up", "-s", "test", *flags])
    session.cmd_up(args)
    quota.assert_not_called()
    if expected is None:
        start_colab.assert_called_once_with("fake-colab", "test", args)
        start_kaggle.assert_not_called()
        api.post.assert_not_called()
    else:
        start_colab.assert_not_called()
        start_kaggle.assert_called_once()
        assert start_kaggle.call_args.kwargs["gpu_choice"] == expected
        records = json.loads((tmp_path / ".config/colab-cli/session_tracker.json").read_text())
        assert records["test"]["provider"] == "kaggle"
        assert records["test"]["rate"] == 0


@pytest.fixture
def cached_vms(registry):
    expired = {"name": "expired", "session_id": 123, "proxy_url": "https://expired.invalid"}
    live = {"name": "live", "session_id": 456, "proxy_url": "https://live.invalid"}
    sessions = {"expired": expired, "live": live}
    registry._save_kaggle_sessions(sessions)
    return sessions


@pytest.mark.parametrize("failure, remove", [
    (http_error(404), True), (http_error(410), True),
    (http_error(401), False), (http_error(403), False), (http_error(429), False),
    (http_error(500), False), (http_error(502), False), (http_error(503), False), (http_error(504), False),
    (requests.HTTPError(), False),
    (requests.exceptions.Timeout(), False), (requests.exceptions.ConnectionError(), False),
    (requests.exceptions.SSLError(), False), (ValueError("invalid response"), False),
    (None, False),
])
def test_list_active_only_forgets_confirmed_gone_proxies(monkeypatch, cached_vms, failure, remove):
    kernels = Mock(side_effect=[failure, [{"execution_state": "busy", "last_activity": "now"}]])
    monkeypatch.setattr(kaggle, "jupyter_get_kernels", kernels)
    telemetry = Mock(return_value={"hello": "world"})
    monkeypatch.setattr(kaggle, "fetch_kaggle_telemetry", telemetry)
    vms = kaggle.list_active_kaggle_vms(auto_deploy=False)
    assert kernels.call_args_list == [
        call(cached_vms[name]["proxy_url"], "", timeout=8.0, strict=True) for name in ("expired", "live")
    ]
    assert [vm["name"] for vm in vms] == ["live"]
    assert vms[0]["kernel_state"] == "busy"
    assert vms[0]["last_activity"] == "now"
    assert vms[0]["telemetry"] == {"hello": "world"}
    telemetry.assert_called_once_with("https://live.invalid", probe_local_path="", auto_deploy=False)
    expected = {"live": cached_vms["live"]} if remove else cached_vms
    assert kaggle._load_kaggle_sessions() == expected


def test_list_active_keeps_replacement_with_same_name(monkeypatch, cached_vms):
    replacement = dict(cached_vms["expired"], session_id=789, proxy_url="https://replacement.invalid")

    def kernels(url, *args, **kwargs):
        if url == "https://expired.invalid":
            kaggle._save_kaggle_sessions({**cached_vms, "expired": replacement})
            raise http_error(404)
        return []

    monkeypatch.setattr(kaggle, "jupyter_get_kernels", kernels)
    monkeypatch.setattr(kaggle, "fetch_kaggle_telemetry", Mock(return_value={}))
    vms = kaggle.list_active_kaggle_vms()
    assert [vm["name"] for vm in vms] == ["live"]
    assert vms[0]["kernel_state"] == "idle"
    assert kaggle._load_kaggle_sessions() == {**cached_vms, "expired": replacement}


def test_list_active_preserves_session_without_proxy(monkeypatch, registry):
    pending = {"name": "pending", "session_id": 123, "proxy_url": ""}
    registry._save_kaggle_sessions({"pending": pending})
    kernels = Mock()
    monkeypatch.setattr(kaggle, "jupyter_get_kernels", kernels)
    assert kaggle.list_active_kaggle_vms() == []
    kernels.assert_not_called()
    assert registry._load_kaggle_sessions() == {"pending": pending}
