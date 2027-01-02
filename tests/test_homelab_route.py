"""Unit tests for Homelab OS `/mcp` (`homelab_models_route`) + `sa-gpu-lease` integration in Blurt."""
from __future__ import annotations

import contextlib
import http.server
import json
import os
import socket
import socketserver
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/blurt/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import homelab_route  # noqa: E402
import polish  # noqa: E402
import polish_cloud  # noqa: E402
import transcribe  # noqa: E402


class _MockMcpServer:
    """In-process HTTP server speaking Homelab OS `/mcp` JSON-RPC 2.0 (`homelab_models_route`)."""

    def __init__(self, handler_fn):
        self.calls: list[dict] = []
        self._handler_fn = handler_fn

        outer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n).decode("utf-8")
                req = json.loads(raw)
                outer.calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": req})
                resp_obj = outer._handler_fn(req)
                payload = {
                    "jsonrpc": "2.0",
                    "id": req.get("id", 1),
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(resp_obj, ensure_ascii=False)}],
                    },
                }
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        self.srv = socketserver.TCPServer(("127.0.0.1", 0), _H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/mcp"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        self.close()


@pytest.fixture(autouse=True)
def _reset_route_cache(monkeypatch):
    homelab_route.clear_cache()
    monkeypatch.delenv("BLURT_HOMELAB_ROUTE", raising=False)
    monkeypatch.delenv("HOMELAB_MCP_URL", raising=False)
    monkeypatch.delenv("HOMELAB_MCP_FALLBACK_URL", raising=False)
    monkeypatch.delenv("BLURT_HOMELAB_ROUTE_TIMEOUT_MS", raising=False)
    yield
    homelab_route.clear_cache()


def test_disabled_by_default_under_pytest():
    assert homelab_route.is_enabled() is False
    dec = homelab_route.route("omni_realtime")
    assert dec["source"] == "disabled"
    assert dec["decision"] == "local_direct"


def test_mcp_route_and_ttl_cache(monkeypatch):
    def responder(req):
        lane = req["params"]["arguments"]["lane"]
        return {
            "ok": True,
            "lane": lane,
            "decision": "local_direct",
            "selected": {
                "nodeId": "m5",
                "engineId": "llama-omni-19095",
                "model": "MiniCPM-o-5_5-Q4_K_M",
                "endpoint": "http://127.0.0.1:19095",
                "requireLease": False,
            },
            "reason": "m5 ok",
        }

    with _MockMcpServer(responder) as srv:
        monkeypatch.setenv("BLURT_HOMELAB_ROUTE", "1")
        monkeypatch.setenv("HOMELAB_MCP_URL", srv.url)
        monkeypatch.setenv("HOMELAB_MCP_FALLBACK_URL", srv.url)

        d1 = homelab_route.route("omni_realtime", caller="blurt")
        assert d1["ok"] is True
        assert d1["source"] == "mcp"
        assert d1["decision"] == "local_direct"
        assert d1["selected"]["endpoint"] == "http://127.0.0.1:19095"
        assert len(srv.calls) == 1
        assert srv.calls[0]["body"]["params"]["name"] == "homelab_models_route"

        # Second call hits in-process TTL cache (0 extra RPCs)
        d2 = homelab_route.route("omni_realtime", caller="blurt")
        assert d2["source"] == "cache"
        assert d2["decision"] == "local_direct"
        assert len(srv.calls) == 1


def test_mcp_timeout_falls_back_fast_without_blocking(monkeypatch):
    def slow(_req):
        time.sleep(0.35)
        return {"ok": True, "decision": "local_direct"}

    with _MockMcpServer(slow) as srv:
        monkeypatch.setenv("BLURT_HOMELAB_ROUTE", "1")
        monkeypatch.setenv("HOMELAB_MCP_URL", srv.url)
        monkeypatch.setenv("HOMELAB_MCP_FALLBACK_URL", srv.url)
        monkeypatch.setenv("BLURT_HOMELAB_ROUTE_TIMEOUT_MS", "100")

        t0 = time.perf_counter()
        dec = homelab_route.route("omni_realtime", caller="blurt")
        elapsed = time.perf_counter() - t0
        assert dec["source"] == "fallback_local"
        assert dec["decision"] == "local_direct"
        assert elapsed < 0.30


def test_omni_backend_respects_cloud_fallback_and_dynamic_endpoint(monkeypatch):
    import numpy as np

    args = mock.MagicMock(language="zh")
    backend = transcribe.MiniCpmOmni(args)

    # 1. local_direct with custom routed endpoint
    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "omni_realtime",
            "decision": "local_direct",
            "selected": {"nodeId": "m5", "engineId": "llama-omni-19095", "model": "MiniCPM-o-5_5", "endpoint": "http://127.0.0.1:19999"},
            "reason": "routed",
            "ms": 12,
        },
    ), mock.patch.object(
        backend._omni,
        "transcribe_turn",
        return_value={"text": "测试通过", "ms": 50},
    ) as m_turn:
        out = backend.transcribe(np.zeros(1600, dtype=np.float32))
        assert out[0][2] == "测试通过"
        assert m_turn.call_args.kwargs["base_url"] == "http://127.0.0.1:19999"
        assert backend.last_route["decision"] == "local_direct"

    # 2. cloud_fallback refuses to stress local M5
    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "omni_realtime",
            "decision": "cloud_fallback",
            "selected": {"nodeId": "cloud", "engineId": "dashscope", "model": "qwen3.6-flash"},
            "reason": "m5 memory pressure",
            "ms": 15,
        },
    ):
        with pytest.raises(transcribe.Fail) as ei:
            backend.transcribe(np.zeros(1600, dtype=np.float32))
        assert ei.value.code == "homelab_cloud_fallback"


def test_serve_cloud_second_skips_local_omni_when_m5_busy(monkeypatch, tmp_path):
    s1, s2 = socket.socketpair()
    req = {"wav": str(tmp_path / "dummy.wav"), "language": "zh"}
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "omni_realtime",
            "decision": "local_queued",
            "selected": None,
            "reason": "m5 thermal throttle",
            "ms": 10,
        },
    ):
        transcribe.serve_cloud_second(s1, req, "minicpm-o-omni")
    raw = s2.recv(65536).decode("utf-8")
    s2.close()
    resp = json.loads(raw)
    assert resp["ok"] is False
    assert resp["code"] == "homelab_local_queued"
    assert resp["homelab_route"]["decision"] == "local_queued"


def test_cloud_polish_local_heavy_downgrades_on_queued_and_uses_lease(monkeypatch):
    local_cfg = {"provider": "custom", "base_url": "http://127.0.0.1:11450/v1", "model": "Qwen4-35B-A3B", "key": "local"}

    # 1. local_queued -> immediate downgrade without calling complete()
    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "heavy_reasoning",
            "decision": "local_queued",
            "selected": {"nodeId": "m5", "engineId": "omlx-11450", "model": "Qwen4-35B-A3B", "requireLease": True},
            "reason": "heavy slot busy",
            "ms": 8,
        },
    ), mock.patch.object(polish_cloud, "complete") as m_comp:
        r = polish.cloud_polish("今天测试一下本地模型调度逻辑", [], None, None, local_cfg)
        assert r["fell_back"] is True
        assert r["reason"] == "homelab_local_queued"
        assert r["homelab_route"]["decision"] == "local_queued"
        m_comp.assert_not_called()

    # 2. local_direct + requireLease=True + lease busy -> immediate downgrade without blocking
    @contextlib.contextmanager
    def _busy_lease(**_kw):
        yield {"acquired": False, "busy": True, "id": None, "skipped": False, "reason": "slot_taken_by_orca"}

    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "heavy_reasoning",
            "decision": "local_direct",
            "selected": {"nodeId": "m5", "engineId": "omlx-11450", "model": "Qwen4-35B-A3B", "requireLease": True, "estimatedVramGb": 26},
            "reason": "m5 ready",
            "ms": 9,
        },
    ), mock.patch.object(homelab_route, "acquire_gpu_lease", _busy_lease), mock.patch.object(polish_cloud, "complete") as m_comp:
        r = polish.cloud_polish("今天测试一下本地模型调度逻辑", [], None, None, local_cfg)
        assert r["fell_back"] is True
        assert r["reason"] == "homelab_lease_busy"
        m_comp.assert_not_called()

    # 3. local_direct + requireLease=True + lease acquired -> executes complete() and releases lease
    events: list[str] = []

    @contextlib.contextmanager
    def _ok_lease(**_kw):
        events.append("acquire")
        try:
            yield {"acquired": True, "busy": False, "id": "lease-1", "skipped": False, "reason": None}
        finally:
            events.append("release")

    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "heavy_reasoning",
            "decision": "local_direct",
            "selected": {"nodeId": "m5", "engineId": "omlx-11450", "model": "Qwen4-35B-A3B", "requireLease": True, "estimatedVramGb": 26},
            "reason": "m5 ready",
            "ms": 9,
        },
    ), mock.patch.object(homelab_route, "acquire_gpu_lease", _ok_lease), mock.patch.object(
        polish_cloud,
        "complete",
        return_value={"text": "今天测试一下本地模型调度逻辑。", "usage": {}, "ms": 120},
    ):
        r = polish.cloud_polish("今天测试一下本地模型调度逻辑", [], None, None, local_cfg)
        assert r["fell_back"] is False
        assert r["text"] == "今天测试一下本地模型调度逻辑。"
        assert events == ["acquire", "release"]


def test_engine_polish_skips_local_mlx_hedge_when_voice_dictation_says_cloud_fallback():
    eng = polish.Engine()
    cloud_cfg = {"provider": "dashscope", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "deepseek-v4.1-flash", "key": "k"}

    with mock.patch.object(
        homelab_route,
        "route",
        return_value={
            "ok": True,
            "source": "mcp",
            "lane": "voice_dictation",
            "decision": "cloud_fallback",
            "selected": {"nodeId": "cloud", "engineId": "dashscope", "model": "qwen-audio-3.0-asr-flash"},
            "reason": "m5 thermal throttle",
            "ms": 11,
        },
    ), mock.patch.object(
        polish,
        "cloud_polish",
        return_value={"ok": True, "raw": "测试语音润色", "text": "测试语音润色。", "fell_back": False, "reason": None, "ms": 80},
    ) as m_cp, mock.patch.object(polish, "hedged") as m_hedged:
        r = eng.polish("测试语音润色", model_id="gemma4-e4b", cloud=cloud_cfg, local_fallback=True)
        assert r["text"] == "测试语音润色。"
        assert r["homelab_route"]["decision"] == "cloud_fallback"
        m_cp.assert_called_once()
        m_hedged.assert_not_called()


def test_pure_python_gpu_lease_compatible_with_arbiter(tmp_path):
    ldir = tmp_path / "gpu-leases"
    t0 = time.perf_counter()
    with homelab_route.acquire_gpu_lease(
        model="Qwen4-35B-A3B-oQ4e-mtp",
        estimated_vram_gb=26,
        owner="blurt",
        workload="interactive",
        wait_ms=0,
        lease_dir=ldir,
    ) as lease:
        acq_ms = (time.perf_counter() - t0) * 1000
        assert lease["acquired"] is True
        assert lease["busy"] is False
        assert lease["id"]
        assert acq_ms < 100.0
        # File exists and matches gpu-arbiter.mjs JSON schema
        f = ldir / f"lease-{lease['id']}.json"
        assert f.is_file()
        data = json.loads(f.read_text(encoding="utf-8"))
        assert data["owner"] == "blurt"
        assert data["heavy"] is True
        assert data["estimatedVramGb"] == 26.0
        assert data["pid"] == os.getpid()

        # Second concurrent heavy acquire must fail fast (busy) without blocking
        with homelab_route.acquire_gpu_lease(
            model="Other-30B",
            estimated_vram_gb=20,
            owner="orca",
            workload="interactive",
            wait_ms=0,
            lease_dir=ldir,
        ) as second:
            assert second["acquired"] is False
            assert second["busy"] is True
            assert second["reason"] == "heavy_slot_busy"

    # Lease file is removed on exit
    assert list(ldir.glob("lease-*.json")) == []


def test_engine_names_uses_decision_gate_for_fast_reject_and_offline_accept(monkeypatch):
    monkeypatch.setenv("BLURT_HOMELAB_ROUTE", "1")
    item_ordinary = {"heard": "可以在", "fixed": "可以再", "before": "这个", "after": "改改"}
    item_proper = {"heard": "浓神", "fixed": "Notion", "before": "记在", "after": "那个页面里"}

    # 1. High-confidence reject skips cloud LLM completely
    with mock.patch.object(
        homelab_route,
        "decide_systemone",
        return_value={"answers": {"is_name": {"choice": "not_a_name", "probabilities": {"proper_name": 0.04, "not_a_name": 0.96}}}},
    ), mock.patch.object(polish_cloud, "complete") as m_comp:
        out = polish.Engine.names([item_ordinary], cloud={"provider": "custom", "base_url": "http://127.0.0.1:11450/v1", "model": "m", "key": "k"})
        assert out["names"] == [None]
        m_comp.assert_not_called()

    # 2. Pure offline (cloud=None) accepts confident proper name
    with mock.patch.object(
        homelab_route,
        "decide_systemone",
        return_value={"answers": {"is_name": {"choice": "proper_name", "probabilities": {"proper_name": 0.92, "not_a_name": 0.08}}}},
    ):
        out = polish.Engine.names([item_proper], cloud=None)
        assert out["names"] == [{"heard": "浓神", "fixed": "Notion"}]


def test_semantic_endpoint_and_full_duplex_assistant():
    import omni_asr

    class _FakeDuplex:
        def __init__(self, script):
            self.script = list(script)
            self.calls = []
            self.closed = False

        def push_chunk(self, samples_1s, force_listen=False, image_b64=None):
            self.calls.append({"len": len(samples_1s), "force_listen": force_listen, "has_image": bool(image_b64)})
            return self.script.pop(0)

        def close(self):
            self.closed = True

    loud = [0.05] * 1600
    quiet = [0.0] * 1600

    # 1. SemanticEndpointSession holds during thinking pause (<|listen|>) and fires on speak
    fake_ep = _FakeDuplex([
        {"state": "listen", "text": "", "ms": 75},
        {"state": "listen", "text": "", "ms": 80},
        {"state": "speak", "text": "好的", "ms": 210},
    ])
    with omni_asr.SemanticEndpointSession(duplex=fake_ep) as ep:
        r1 = ep.push_slice(loud)
        assert r1["endpoint"] is False and fake_ep.calls[-1]["force_listen"] is True
        r2 = ep.push_slice(quiet)  # thinking pause: model still listens -> DO NOT cut!
        assert r2["endpoint"] is False
        r3 = ep.push_slice(quiet)  # semantically complete -> model starts speaking -> fire endpoint!
        assert r3["endpoint"] is True and r3["reason"] == "semantic_complete"
    assert fake_ep.closed is True

    # 2. FullDuplexAssistant attaches image once, tracks barge-in, exports takeaway
    fake_asst = _FakeDuplex([
        {"state": "speak", "text": "可以，语义向量能捕捉含义", "ms": 220},
        {"state": "listen", "text": "", "ms": 103},  # user barges in while speaking
        {"state": "speak", "text": "好，你把修改提个 PR 过去。", "ms": 197},
    ])
    with omni_asr.FullDuplexAssistant(duplex=fake_asst) as asst:
        asst.attach_image_bytes(b"\x89PNGfake")
        e1 = asst.push_slice(quiet)
        assert e1["state"] == "speak" and fake_asst.calls[0]["has_image"] is True
        e2 = asst.push_slice(loud)
        assert e2["barge_in"] is True and fake_asst.calls[1]["has_image"] is False
        e3 = asst.push_slice(quiet)
        assert e3["state"] == "speak"
        takeaway = asst.format_takeaway()
        assert "可以，语义向量能捕捉含义" in takeaway
        assert "好，你把修改提个 PR 过去。" in takeaway
        assert asst.turns[0]["interrupted"] is True


def test_cloud_polish_prefers_splash_11455_and_fails_over_to_omlx_11450(monkeypatch):
    monkeypatch.setenv("BLURT_HOMELAB_ROUTE", "1")
    seen_urls: list[str] = []

    route_doc = {
        "ok": True,
        "source": "mcp",
        "lane": "heavy_reasoning",
        "decision": "local_direct",
        "selected": {
            "nodeId": "m5",
            "engineId": "splash-11455",
            "model": "Qwen4-35B-A3B-oQ4e-mtp",
            "endpoint": "http://127.0.0.1:11455/v1",
            "requireLease": False,
            "estimatedVramGb": 20,
        },
        "candidates": [
            {"nodeId": "m5", "engineId": "splash-11455", "model": "Qwen4-35B-A3B-oQ4e-mtp", "endpoint": "http://127.0.0.1:11455/v1", "status": "selected"},
            {"nodeId": "m5", "engineId": "omlx-11450", "model": "Qwen4-35B-A3B-oQ4e-mtp", "endpoint": "http://127.0.0.1:11450/v1", "status": "fallback_ready"},
        ],
        "reason": "splash primary",
        "ms": 12,
    }
    # Even if config still holds :11450 for the same model, dynamic route aligns to :11455 first
    local_cfg = {"provider": "custom", "base_url": "http://127.0.0.1:11450/v1", "model": "Qwen4-35B-A3B-oQ4e-mtp", "key": "local"}

    # 1. Primary Splash :11455 healthy -> hits :11455 only, engine_failover=False
    def fake_ok(cfg, msgs, timeout, max_tokens=200, **_kw):
        seen_urls.append(cfg["base_url"])
        return {"text": "今天下午三点开会。", "usage": {"total_tokens": 20}, "ms": 130}

    with mock.patch.object(homelab_route, "route", return_value=route_doc), \
         mock.patch.object(polish_cloud, "complete", side_effect=fake_ok):
        r = polish.cloud_polish("今天下午三点开会", [], {}, None, local_cfg)
    assert not r["fell_back"]
    assert seen_urls == ["http://127.0.0.1:11455/v1"]
    assert r["homelab_route"]["engine"] == "splash-11455"
    assert r["homelab_route"]["engine_failover"] is False

    # 2. Primary Splash :11455 connection refused -> automatic failover to oMLX :11450, engine_failover=True
    seen_urls.clear()

    def fake_failover(cfg, msgs, timeout, max_tokens=200, **_kw):
        seen_urls.append(cfg["base_url"])
        if ":11455" in cfg["base_url"]:
            raise polish_cloud.CloudError("network: ConnectionRefusedError", "network")
        return {"text": "今天下午三点开会。", "usage": {"total_tokens": 20}, "ms": 210}

    with mock.patch.object(homelab_route, "route", return_value=route_doc), \
         mock.patch.object(polish_cloud, "complete", side_effect=fake_failover):
        r2 = polish.cloud_polish("今天下午三点开会", [], {}, None, local_cfg)
    assert not r2["fell_back"]
    assert seen_urls == ["http://127.0.0.1:11455/v1", "http://127.0.0.1:11450/v1"]
    assert r2["homelab_route"]["engine"] == "omlx-11450"
    assert r2["homelab_route"]["engine_failover"] is True


