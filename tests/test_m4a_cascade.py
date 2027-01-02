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

    def test_auto_language_and_adaptive_hotword_limit(self) -> None:
        self.assertEqual(m4a._LANG_MAP.get("auto"), "Chinese")
        with tempfile.TemporaryDirectory() as td:
            short_wav = Path(td) / "short.wav"
            short_wav.write_bytes(b"\x00" * (44 + 32000 * 10))   # 10 s
            mid_wav = Path(td) / "mid.wav"
            mid_wav.write_bytes(b"\x00" * (44 + 32000 * 20))     # 20 s
            long_wav = Path(td) / "long.wav"
            long_wav.write_bytes(b"\x00" * (44 + 32000 * 35))    # 35 s
            self.assertEqual(m4a._hotword_limit_for_wav(short_wav), 12)
            self.assertEqual(m4a._hotword_limit_for_wav(mid_wav), 12)
            self.assertEqual(m4a._hotword_limit_for_wav(long_wav), 8)

        def handler(_path, _data):
            return {
                "ok": True, "node": "m4a", "audio_sec": 35.0,
                "track_a": {"model": "Qwen3-ASR-1.7B-4bit", "text": "测试长音频", "latency_ms": 1800},
                "track_b": {"model": "Fun-ASR-Nano-2512-int8", "text": "测试长音频", "latency_ms": 2400},
                "similarity": 1.0, "consensus": True, "threshold": 0.92,
                "best_text": "测试长音频", "total_ms": 2410,
            }

        with _MockM4aServer(handler) as srv, tempfile.TemporaryDirectory() as td:
            long_wav = Path(td) / "d-long-w0.wav"
            long_wav.write_bytes(b"RIFF" + b"\x00" * (40 + 32000 * 30))
            with mock.patch.dict("os.environ", {"BLURT_M4A_ASR_URL": srv.url}):
                r = m4a.try_stage1(long_wav, language="auto", vocab=[{"term": f"Term{i}"} for i in range(25)])
            assert r is not None
            self.assertEqual(len(srv.calls), 1)
            self.assertIn("language=Chinese", srv.calls[0]["path"])
            self.assertIn("hotwords=", srv.calls[0]["path"])

    def test_spoken_ip_and_long_numbers_pass_guard_and_repair(self) -> None:
        import polish
        # 1. same_number recognises 幺=1 and normalised IP/port separators without allowing dropped decimal points
        self.assertTrue(polish.same_number("幺九二幺六八幺零幺点幺九幺点八零八零", "192.168.101.191:8080"))
        self.assertTrue(polish.same_number("八零八零", "8080"))
        self.assertFalse(polish.same_number("一点二", "12"))
        # 2. local repair() must NOT revert converted IP back to Chinese numerals
        raw = "直接 WiFi 上传吧，我现在跟它连在同一个 WiFi，然后，可以使用幺九二幺六八幺零幺点幺九幺点八零八零去实实现给它上传。"
        out = "直接 WiFi 上传吧，我现在跟它连在同一个 WiFi，然后可以使用 192.168.101.191:8080 去实现给它上传。"
        fixed, spans = polish.repair(raw, out)
        self.assertIn("192.168.101.191:8080", fixed)
        self.assertEqual(spans, [])
        # 3. cloud guard must NOT falsely reject spoken IP/long numbers as script_swap
        self.assertTrue(polish.guard(raw, out, cloud=True)["pass"])
        self.assertTrue(polish.guard("帮我连一下幺九二点幺六八点幺零幺点幺九幺端口八零八零", "帮我连一下 192.168.101.191 端口 8080", cloud=True)["pass"])
        self.assertTrue(polish.guard("幺九二点幺六八点幺零幺点幺九幺", "192.168.101.191", cloud=True)["pass"])
        # Z3 + Hypothesis CEGIS counterexample: spoken IP next to an existing Latin token ("WiFi") with 0 novel Latin words
        self.assertTrue(polish.guard("WiFi 幺九二幺六八幺零幺点幺九幺点八零八零", "WiFi 192.168.101.191:8080", cloud=True)["pass"])
        # 4. real translation MUST still be rejected as script_swap
        self.assertEqual(polish.guard("一二三", "one two three", cloud=True)["reason"], "script_swap")
        self.assertEqual(polish.guard("test 123", "测试 123", cloud=True)["reason"], "script_swap")
        self.assertEqual(polish.guard("帮我连一下 192.168.101.191", "Help me connect to 192.168.101.191", cloud=True)["reason"], "script_swap")

    def test_serve_loading_wraps_m4a_stage1_in_transcribe(self) -> None:
        src = (SCRIPTS / "transcribe.py").read_text(encoding="utf-8")
        idx = src.find("m4a_dual_asr.try_stage1(")
        self.assertGreater(idx, 0)
        window = src[max(0, idx - 400):idx + 900]
        self.assertIn("serve_loading(True)", window)
        self.assertIn("serve_loading(False)", window)

    def test_m4a_strips_sil_token_and_persists_track_b_bridge_for_polish(self) -> None:
        import os
        import polish_cloud
        # 1. /sil silence token stripped cleanly -> returns ok=True with empty text
        def sil_handler(_path, _data):
            return {
                "ok": True, "node": "m4a", "audio_sec": 0.98,
                "track_a": {"model": "Qwen3-ASR-1.7B-4bit", "text": "", "latency_ms": 0},
                "track_b": {"model": "Fun-ASR-Nano-2512-int8", "text": "/sil", "latency_ms": 0},
                "similarity": 1.0, "consensus": True, "threshold": 0.92,
                "best_text": "/sil", "total_ms": 10,
            }

        with _MockM4aServer(sil_handler) as srv, tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "d-sil-w0.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 64)
            with mock.patch.dict("os.environ", {"BLURT_M4A_ASR_URL": srv.url, "BLURT_HOME": td}):
                r = m4a.try_stage1(wav, language="zh")
            assert r is not None
            self.assertTrue(r["ok"])
            self.assertEqual(r["text"], "")

        # 2. Divergent Stage-1 Track B persists cross-process bridge and feeds polish_cloud.multi_check
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict("os.environ", {"BLURT_HOME": td}):
                gate.record_stage1_dual(
                    Path(td) / "d-bridge-w0.wav",
                    track_a="然后在 HomeLab 二 S 上全部更新一遍。",
                    track_b="然后在 HomeLab OS 上全部更新一遍。",
                    best_text="然后在 HomeLab 二 S 上全部更新一遍。",
                    similarity=0.88,
                    consensus=False,
                )
                sec, ter, dual = polish_cloud.multi_check(
                    "然后在 HomeLab 二 S 上全部更新一遍。",
                    ["HomeLab OS"],
                    {"second": "然后在后来把 os 上全部更新一遍。"},
                )
                self.assertIn("HomeLab OS", ter)
                assert dual is not None and dual.get("second_accepted") and dual.get("third_accepted")
                self.assertEqual(dual.get("third_source"), "local")
                msg = polish_cloud.user_message(
                    "然后在 HomeLab 二 S 上全部更新一遍。",
                    ["HomeLab OS"],
                    {"second": "然后在后来把 os 上全部更新一遍。"},
                    None,
                )
                self.assertIn("Also heard (local 3):", msg)
                self.assertNotIn("Cloud heard:", msg)
                self.assertIn('local3="', msg)
                self.assertNotIn('cloud="', msg)
        # 3. _has_latin_divergence catches Latin tokens in secondary ("secondary" key, not only "second")
        self.assertTrue(gate.has_latin_divergence({"diffs": [{"primary": "不乐", "secondary": "blurt"}]}))

    def test_long_sentence_local_burst_and_numeric_conflict_prevent_premature_early_exit(self) -> None:
        import dual_asr
        # 1. Real 12:23:17 WIN0: 208-char sentence with sim=0.9412 but localized 7-char garble ("你的方向你" vs "你才发现你")
        ta = "那很简单，其实最后底层逻辑变成什么东西，就变成一个点。当你所有的东西都变成一个问题的时候，其实人类的学科就可以通过AI不断的串通。你在使用AI的过程中，你还要不断的去学习，然后把你的知识面彻底扩大之后，你的方向，你这活是为了问题去学东西，而不是学的东西去解决问题。"
        tb = "那很简单，其实最后解一下逻辑变成什么东西，就变成一个点。当你所有的东西都变成一个问题的时候，其实人类的学科就可以通过AI不断的串通。你在使用AI的过程中，你还要不断的去学习，然后把你的知识面彻底扩大之后，你才发现你最后是为了问题去学东西，而不是学的东西去解决问题。"
        d = dual_asr.compare(ta, tb)
        self.assertTrue(m4a.has_local_burst(d))

        # 2. Real 12:23:17 WIN1: "二十" (20) vs "要24" (24) -> numeric conflict detected, while "三五八八" vs "3588" is NOT a conflict
        d_num = dual_asr.compare("这学法是不一样的。我二十年已经体验过这种心流了。", "这学法是不一样的，我要24年已经体验过这种心流了。")
        self.assertTrue(gate.has_numeric_divergence(d_num))
        d_same = dual_asr.compare("我家里那个三五八八跑软路由", "我家里那个3588跑软路由")
        self.assertFalse(gate.has_numeric_divergence(d_same))

        # 3. evaluate_local_three_way preserves Stage-1 numeric conflict instead of suppressing Stage-3 cloud escalation
        s1 = {"track_a": "我二十年已经体验过这种心流了。", "track_b": "我要24年已经体验过这种心流了。", "dual": d_num}
        three = gate.evaluate_local_three_way(s1, "我二十年已经体验过这种心流了。")
        assert three is not None
        self.assertNotIn("local_three_way_converged", three)
        self.assertTrue(gate.has_numeric_divergence(three))

    def test_voiceprint_gate_runs_before_m4a_and_preserves_unit_key(self) -> None:
        import numpy as np
        import wave
        import transcribe as T

        # Ensure cmd_serve no longer skips M4a when voiceprint=True
        src = (SCRIPTS / "transcribe.py").read_text(encoding="utf-8")
        self.assertNotIn('not req.get("voiceprint")', src)
        self.assertIn("gate_wav_for_m4a(", src)
        self.assertIn("unit_wav_path=orig_wav", src)

        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "d-vp-w0.wav"
            samples = (np.zeros(16000, dtype=np.int16)).tobytes()
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(samples)
            # 1. Partial drop -> writes cleaned temp WAV
            fake_clean = np.zeros(16000, dtype=np.float32)
            with mock.patch.object(T, "voiceprint_settings", return_value=(True, 0.28)), \
                 mock.patch.object(T.Voiceprint, "gate", return_value=({"match": True, "dropped": 1, "drop": [[1.0, 2.0]]}, fake_clean)):
                sp, send_wav, tmp_wav = T.gate_wav_for_m4a(wav, True)
                self.assertIsNotNone(sp)
                self.assertNotEqual(send_wav, wav)
                self.assertIsNotNone(tmp_wav)
                assert tmp_wav is not None and tmp_wav.is_file()
                tmp_wav.unlink(missing_ok=True)
            # 2. Full mismatch -> match=False, no temp WAV created
            with mock.patch.object(T, "voiceprint_settings", return_value=(True, 0.28)), \
                 mock.patch.object(T.Voiceprint, "gate", return_value=({"match": False, "dropped": 1, "drop": [[0.0, 1.0]]}, fake_clean)):
                sp2, send_wav2, tmp_wav2 = T.gate_wav_for_m4a(wav, True)
                assert sp2 is not None
                self.assertFalse(sp2["match"])
                self.assertIsNone(tmp_wav2)
                self.assertEqual(send_wav2, wav)


if __name__ == "__main__":
    unittest.main()
