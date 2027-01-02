"""Unit tests for HomeLab OS Waves 10-17 integrations:
  - P0: N100 L0_realtime telemetry scrubber + M4a silicon_pool health snapshot
  - P1: NucBox qwen2.5:0.5b proper-noun & item classification + N100 WorkQueue client
  - P2: Flash bge-reranker-v2-m3 async warm + hot-path RAM semantic cache
  - P3: M4a Forced Aligner (/v1/align) with silicon_pool budget check
"""
from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import homelab_offload as offload  # noqa: E402
import homelab_route as hr  # noqa: E402
import m4a_dual_asr as m4a  # noqa: E402


class _MockServer:
    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.seen: list[tuple[str, str, bytes]] = []

    def __enter__(self):
        outer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def _handle(self, method: str):
                ln = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(ln) if ln > 0 else b""
                outer.seen.append((method, self.path, body))
                status, resp_obj = outer.handler_fn(method, self.path, body)
                raw = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

            def log_message(self, *_args):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *_a):
        self.srv.shutdown()
        self.srv.server_close()


class HomelabWaves10To17Tests(unittest.TestCase):
    def setUp(self) -> None:
        offload._cb_reset()
        m4a.reset_cache()

    def test_p0_telemetry_scrubber_and_n100_workqueue_flow(self) -> None:
        clean = hr.sanitize_telemetry_payload({
            "stageExit": 1,
            "sim": 0.96,
            "raw": "这是绝对不能外发的口喷原文",
            "text": "sensitive",
            "key": "sk-1234567890abcdef12345",
            "note": "sk-1234567890abcdef12345",
            "ok_str": "m4a-dual",
        })
        self.assertEqual(clean, {"stageExit": 1, "sim": 0.96, "ok_str": "m4a-dual"})

        def n100_handler(method, path, body):
            if path == "/api/v2/workqueue/events":
                return 200, {"ok": True, "event": {"seq": 1}}
            if path == "/api/v2/workqueue/jobs/enqueue":
                return 200, {"ok": True, "deduplicated": False, "job": {"id": "j-1", "status": "queued"}}
            if path == "/api/v2/workqueue/jobs/claim":
                return 200, {"ok": True, "claimed": True, "job": {"id": "j-1", "fenceToken": 1}}
            if path == "/api/v2/workqueue/jobs/complete":
                return 200, {"ok": True}
            return 404, {"ok": False}

        with _MockServer(n100_handler) as srv, tempfile.TemporaryDirectory() as td:
            auth_file = Path(td) / "auth.hdr"
            auth_file.write_text("Authorization: Bearer test-token\n", encoding="utf-8")
            env = {
                "BLURT_HOMELAB_ROUTE": "1",
                "HOMELAB_MCP_URL": srv.url + "/mcp",
                "HOMELAB_MCP_FALLBACK_URL": srv.url + "/mcp",
                "HOMELAB_AUTH_FILE": str(auth_file),
            }
            with mock.patch.dict(os.environ, env):
                ev = hr.emit_workqueue_event(
                    kind="dictation.cascade",
                    node_id="m4a",
                    backend="m4a-asr-dual",
                    latency_ms=850.0,
                    ok=True,
                    summary="Stage1 早停命中",
                    payload={"stageExit": 1, "raw": "MUST_BE_STRIPPED"},
                )
                self.assertTrue(ev and ev.get("ok"))
                enq = hr.wq_enqueue(idempotency_key="blurt-nightly:2027-01-01", kind="blurt.memfw_nightly")
                self.assertTrue(enq and enq.get("ok"))
                cl = hr.wq_claim(worker_id="m5-test")
                self.assertTrue(cl and cl.get("claimed"))
                done = hr.wq_complete(job_id="j-1", fence_token=1, result={"ok": True}, latency_ms=1200.0)
                self.assertTrue(done and done.get("ok"))
            # Verify raw transcript was stripped before hitting wire
            ev_body = json.loads(srv.seen[0][2].decode("utf-8"))
            self.assertNotIn("MUST_BE_STRIPPED", ev_body["payloadJson"])

    def test_p1_nucbox_proper_noun_and_item_classification(self) -> None:
        def nb_handler(method, path, body):
            if path == "/health":
                return 200, {"ok": True, "llmOnline": True}
            req = json.loads(body.decode("utf-8"))
            msg = req["messages"][0]["content"]
            if "Classify the user dictation" in msg:
                return 200, {"choices": [{"message": {"content": '{"category":"bug","domain":"homelab","sensitive":false}'}}]}
            # Includes a hallucinated term "NotInInput" to verify verbatim filtering
            return 200, {"choices": [{"message": {"content": '{"keep": ["兰卡", "Typora", "NotInInput"]}'}}]}

        with _MockServer(nb_handler) as srv:
            with mock.patch.dict(os.environ, {"BLURT_NUCBOX_OFFLOAD": "1", "BLURT_NUCBOX_URL": srv.url}):
                kept = offload.nucbox_classify_proper_nouns(["兰卡", "今天", "Typora", "配置"])
                self.assertEqual(kept, ["兰卡", "Typora"])
                cls = offload.nucbox_classify_item("M4a 端口 18090 偶尔超时")
                self.assertEqual(cls, {"category": "bug", "domain": "homelab", "sensitive": False})
                # Secret input is blocked before leaving host
                self.assertIsNone(offload.nucbox_classify_item("我的 key 是 sk-1234567890abcdef12345"))

    def test_p1_nucbox_low_power_and_sleeping_fast_circuit_breaker(self) -> None:
        # 1. Cluster in low-power mode -> 0 ms short-circuit without any network call
        offload._cb_reset()
        with mock.patch.object(hr, "power_mode", return_value="low-power"), \
             mock.patch.object(offload._DIRECT_OPENER, "open") as m_open:
            with mock.patch.dict(os.environ, {"BLURT_NUCBOX_OFFLOAD": "1"}, clear=False):
                os.environ.pop("BLURT_NUCBOX_URL", None)
                t0 = time.perf_counter()
                self.assertIsNone(offload.nucbox_classify_item("测试低功耗跳过"))
                self.assertLess((time.perf_counter() - t0) * 1000, 50.0)
            m_open.assert_not_called()

        # 2. Sleeping unreachable node -> trips 60s CB on first failure, second call is 0 ms
        offload._cb_reset()
        with mock.patch.object(offload._DIRECT_OPENER, "open", side_effect=OSError("unreachable")) as m_open:
            with mock.patch.dict(os.environ, {"BLURT_NUCBOX_OFFLOAD": "1", "BLURT_NUCBOX_URL": "http://127.0.0.1:1"}):
                self.assertIsNone(offload.nucbox_classify_item("第一次探测"))
                t0 = time.perf_counter()
                self.assertIsNone(offload.nucbox_classify_item("第二次秒断"))
                self.assertLess((time.perf_counter() - t0) * 1000, 10.0)
            self.assertEqual(m_open.call_count, 1)

    def test_p2_flash_async_warm_and_hot_cache_hit_with_privacy_guard(self) -> None:
        store: dict[str, str] = {}

        def flash_handler(method, path, body):
            req = json.loads(body.decode("utf-8"))
            if path == "/v1/cache/get":
                k = f"{req['namespace']}:{req['prompt']}"
                if k in store:
                    return 200, {"ok": True, "hit": True, "value": store[k]}
                return 200, {"ok": True, "hit": False, "value": None}
            if path == "/v1/cache/put":
                k = f"{req['namespace']}:{req['prompt']}"
                store[k] = req["value"]
                return 200, {"ok": True}
            if path == "/v1/rerank":
                docs = req["documents"]
                # Rank "skills" first
                ranked = [{"index": i, "relevance_score": (10.0 if d == "skills" else 1.0), "document": d} for i, d in enumerate(docs)]
                ranked.sort(key=lambda x: -x["relevance_score"])
                return 200, {"ok": True, "results": ranked[: req["top_n"]]}
            return 404, {"ok": False}

        cands = ["Alpha", "Beta", "skills", "Gamma", "Delta", "Epsilon"]
        with _MockServer(flash_handler) as srv:
            with mock.patch.dict(os.environ, {"BLURT_FLASH_OFFLOAD": "1", "BLURT_FLASH_URL": srv.url}):
                # Private app MUST NOT call Flash at all
                self.assertIsNone(offload.ctx_terms_cached_or_warm("WeChat", "chat", cands, limit=3))
                self.assertEqual(len(srv.seen), 0)
                # First call in Antigravity: miss -> returns None immediately + warms asynchronously
                first = offload.ctx_terms_cached_or_warm("Antigravity", "可视化优化", cands, limit=3)
                self.assertIsNone(first)
                # Wait briefly for daemon warm thread to finish rerank + put
                for _ in range(40):
                    if store:
                        break
                    time.sleep(0.02)
                self.assertTrue(store, "Background Flash warm thread did not populate cache")
                # Second call: instant cache HIT with "skills" ranked #1
                second = offload.ctx_terms_cached_or_warm("Antigravity", "可视化优化", cands, limit=3)
                self.assertIsNotNone(second)
                assert second is not None
                self.assertEqual(second[0], "skills")
                self.assertEqual(len(second), 3)

    def test_p3_m4a_silicon_pool_health_and_align_budget_guard(self) -> None:
        budget_state = {"coldBudgetMb": 4840, "coldUsedMb": 0}

        def m4a_handler(method, path, body):
            if path == "/health":
                return 200, {
                    "ok": True,
                    "loaded": True,
                    "silicon_pool": dict(budget_state),
                    "ane_vision": {"available": True, "resident_mb": 0},
                    "rss_mb": 5100.0,
                }
            if path == "/v1/align":
                return 200, {"ok": True, "segments": [{"text": "测试", "start": 0.0, "end": 0.8}]}
            return 404, {"ok": False}

        with _MockServer(m4a_handler) as srv, tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "clip.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 64)
            with mock.patch.dict(os.environ, {"BLURT_M4A_ASR_URL": srv.url}):
                res_ok = offload.m4a_align_audio(wav, language="Chinese")
                self.assertTrue(res_ok and res_ok.get("ok"))
                self.assertEqual(m4a.health_snapshot()["silicon_pool"]["coldBudgetMb"], 4840)
                # Insufficient cold budget (< 1200 MB) refuses upload cleanly
                budget_state["coldUsedMb"] = 4000
                res_low = offload.m4a_align_audio(wav, language="Chinese")
                self.assertIsNotNone(res_low)
                assert res_low is not None
                self.assertFalse(res_low["ok"])
                self.assertEqual(res_low["error"], "m4a_silicon_pool_insufficient")


if __name__ == "__main__":
    unittest.main()
