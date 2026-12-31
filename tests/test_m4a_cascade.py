"""End-to-end tests for Blurt's 4-stage early-exit cascade with M4a Dual-Chinese ASR Hub."""
from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cloud_privacy_gate as gate  # noqa: E402
import m4a_dual_asr as m4a  # noqa: E402


class _MockM4aServer:
    def __init__(self, handler):
        self.handler = handler
        self.calls: list[dict] = []
        outer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"ok": True, "loaded": True}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(length)
                outer.calls.append({"path": self.path, "bytes": len(data)})
                payload = outer.handler(self.path, data)
                body = json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        self.srv = socketserver.TCPServer(("127.0.0.1", 0), _H)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_a):
        self.srv.shutdown()
        self.srv.server_close()


class TestM4aFourStageCascade(unittest.TestCase):
    def setUp(self) -> None:
        m4a.reset_cache()

    def test_stage1_consensus_skips_stage2_and_stage3_cloud(self) -> None:
        def handler(_path, _data):
            return {
                "ok": True, "node": "m4a", "audio_sec": 6.4,
                "track_a": {"model": "Qwen3-ASR-1.7B-4bit", "text": "今天下午三点开会确认发布计划", "latency_ms": 900},
                "track_b": {"model": "Fun-ASR-Nano-2512-int8", "text": "今天下午三点开会确认发布计划", "latency_ms": 1400},
                "similarity": 1.0, "consensus": True, "threshold": 0.92,
                "best_text": "今天下午三点开会确认发布计划", "total_ms": 1410,
            }

        with _MockM4aServer(handler) as srv, tempfile.TemporaryDirectory() as td:
            wav1 = Path(td) / "d-cons-w0.wav"
            wav1.write_bytes(b"RIFF" + b"\x00" * 64)
            wav2 = Path(td) / "d-cons-w0-second.wav"
            wav3 = Path(td) / "d-cons-w0-third.wav"

            with mock.patch.dict("os.environ", {"BLURT_M4A_ASR_URL": srv.url}):
                r1 = m4a.try_stage1(wav1, language="zh", vocab=[{"term": "Blurt"}], app="Antigravity")
            assert r1 is not None
            self.assertEqual(r1["model"], "m4a-dual-asr")
            self.assertTrue(r1["m4a_dual"]["consensus"])

            # Stage 2 sees Stage-1 consensus -> skips MiniCPM-o 5.5
            s1 = gate.get_stage1_dual(wav2)
            assert s1 is not None
            self.assertTrue(s1["consensus"])
            self.assertEqual(s1["track_b"], "今天下午三点开会确认发布计划")

            # Stage 3 cloud sees local_agreed -> 0 bytes sent to cloud
            d3 = gate.should_escalate_to_cloud(
                wav_path=wav3, app="Antigravity", has_local_second=True,
                settings={"enabled": True, "escalation": "on_divergence", "agree_similarity": 0.90, "wait_local_s": 0.5},
            )
            self.assertFalse(d3["allow"])
            self.assertEqual(d3["code"], "local_agreed")

    def test_stage1_divergence_then_stage2_local_3way_convergence_blocks_cloud(self) -> None:
        # #1879 real scenario: M4a Track A hears ATD D, Track B hears HDD -> diverges -> Stage 2 MiniCPM-o hears HDD -> local 2/3 converges -> 0 cloud bytes!
        def handler(_path, _data):
            return {
                "ok": True, "node": "m4a", "audio_sec": 11.8,
                "track_a": {"model": "Qwen3-ASR-1.7B-4bit", "text": "两块盘都插进去了，有一个 ATD D 的灯亮了", "latency_ms": 950},
                "track_b": {"model": "Fun-ASR-Nano-2512-int8", "text": "两块盘都插进去了，有一个 HDD 的灯亮了", "latency_ms": 1500},
                "similarity": 0.88, "consensus": False, "threshold": 0.92,
                "best_text": "两块盘都插进去了，有一个 ATD D 的灯亮了", "total_ms": 1510,
            }

        with _MockM4aServer(handler) as srv, tempfile.TemporaryDirectory() as td:
            wav1 = Path(td) / "d-3way-w0.wav"
            wav1.write_bytes(b"RIFF" + b"\x00" * 64)
            wav2 = Path(td) / "d-3way-w0-second.wav"
            wav3 = Path(td) / "d-3way-w0-third.wav"

            with mock.patch.dict("os.environ", {"BLURT_M4A_ASR_URL": srv.url}):
                r1 = m4a.try_stage1(wav1, language="zh", vocab=[{"term": "HDD"}], app="Antigravity")
            assert r1 is not None
            self.assertFalse(r1["m4a_dual"]["consensus"])

            # Stage 2 MiniCPM-o re-listens and agrees with Track B ("HDD") -> local 2/3 majority!
            s1 = gate.get_stage1_dual(wav2)
            conv = gate.evaluate_local_three_way(s1, "两块盘都插进去了，有一个 HDD 的灯亮了")
            assert conv is not None
            self.assertTrue(conv.get("local_three_way_converged"))
            gate.record_local_second_result(wav2, ok=True, primary=s1["track_a"], second="两块盘都插进去了，有一个 HDD 的灯亮了", dual=conv, model="minicpm-o-omni")

            # Stage 3 cloud now sees local 3-way convergence -> skips cloud!
            d3 = gate.should_escalate_to_cloud(
                wav_path=wav3, app="Antigravity", has_local_second=True,
                settings={"enabled": True, "escalation": "on_divergence", "agree_similarity": 0.90, "wait_local_s": 0.5},
            )
            self.assertFalse(d3["allow"])
            self.assertEqual(d3["code"], "local_agreed")

    def test_m4a_unreachable_trips_circuit_breaker_and_fails_open(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav1 = Path(td) / "d-down-w0.wav"
            wav1.write_bytes(b"RIFF" + b"\x00" * 64)
            with mock.patch.dict("os.environ", {"BLURT_M4A_ASR_URL": "http://127.0.0.1:1"}), \
                 mock.patch.object(m4a, "_candidate_bases", return_value=["http://127.0.0.1:1"]):
                r = m4a.try_stage1(wav1, language="zh", route_override={"decision": "local_direct", "selected": {"nodeId": "m4a"}})
            self.assertIsNone(r)


if __name__ == "__main__":
    unittest.main()
