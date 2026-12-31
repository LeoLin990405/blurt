"""Unit tests for cloud_privacy_gate.py (minimal cloud exposure + local-first divergence escalation)."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cloud_privacy_gate as gate  # noqa: E402
import dual_asr  # noqa: E402


class TestCloudPrivacyGate(unittest.TestCase):
    def test_hard_blocks_private_apps_and_sensitive_patterns(self) -> None:
        # WeChat, 1Password, Bank blocked with 0 cloud egress
        for app in ("WeChat", "微信", "1Password", "Keychain Access", "Messages", "Telegram"):
            d = gate.should_escalate_to_cloud(
                wav_path="/tmp/d-1-w0-third.wav",
                app=app,
                has_local_second=True,
                settings={"enabled": True, "escalation": "on_divergence"},
            )
            self.assertFalse(d["allow"], app)
            self.assertEqual(d["code"], "privacy_blocked_app")

        # Sensitive secret/OTP patterns blocked even in non-private apps
        d2 = gate.should_escalate_to_cloud(
            wav_path="/tmp/d-2-w0-third.wav",
            app="Antigravity",
            before="验证码是 482910",
            has_local_second=True,
            settings={"enabled": True, "escalation": "on_divergence"},
        )
        self.assertFalse(d2["allow"])
        self.assertEqual(d2["code"], "privacy_blocked_secret")

    def test_local_agreed_early_exits_with_zero_cloud_calls(self) -> None:
        wav_sec = "/tmp/d-agree-w0-second.wav"
        wav_thd = "/tmp/d-agree-w0-third.wav"
        pri = "今天下午三点我们开个会，把新版本的发布计划确认一下。"
        sec = "今天下午三点我们开个会，把新版本的发布计划确认一下。"
        dual = dual_asr.compare(pri, sec)

        def publish():
            time.sleep(0.05)
            gate.record_local_second_result(wav_sec, ok=True, primary=pri, second=sec, dual=dual, model="minicpm-o-omni")

        t = threading.Thread(target=publish)
        t.start()
        d = gate.should_escalate_to_cloud(
            wav_path=wav_thd,
            app="Antigravity",
            has_local_second=True,
            settings={"enabled": True, "escalation": "on_divergence", "agree_similarity": 0.90, "wait_local_s": 2.0},
        )
        t.join()
        self.assertFalse(d["allow"], d)
        self.assertEqual(d["code"], "local_agreed")
        self.assertGreaterEqual(d["local_similarity"], 0.90)

    def test_local_divergence_or_latin_diff_escalates_to_cloud(self) -> None:
        # #1879 real case: ATD D vs HDD (Latin divergence -> MUST escalate!)
        wav_sec = "/tmp/d-div-w0-second.wav"
        wav_thd = "/tmp/d-div-w0-third.wav"
        pri = "两块盘都插进去了，有一个 ATD D 的灯亮了，有一个灯没亮。"
        sec = "两块盘都插进去了，有一个 HDD 的灯亮了，有一个灯没亮。"
        dual = dual_asr.compare(pri, sec)

        gate.record_local_second_result(wav_sec, ok=True, primary=pri, second=sec, dual=dual, model="minicpm-o-omni")
        d = gate.should_escalate_to_cloud(
            wav_path=wav_thd,
            app="Antigravity",
            has_local_second=True,
            settings={"enabled": True, "escalation": "on_divergence", "agree_similarity": 0.90, "wait_local_s": 1.0},
        )
        self.assertTrue(d["allow"], d)
        self.assertEqual(d["code"], "escalate_divergence")

    def test_secret_in_local_transcript_still_blocks_cloud_escalation(self) -> None:
        wav_sec = "/tmp/d-sec-w0-second.wav"
        wav_thd = "/tmp/d-sec-w0-third.wav"
        pri = "我的银行卡密码是 123456"
        sec = "我的银行卡号是 123456"
        dual = dual_asr.compare(pri, sec)

        gate.record_local_second_result(wav_sec, ok=True, primary=pri, second=sec, dual=dual, model="minicpm-o-omni")
        d = gate.should_escalate_to_cloud(
            wav_path=wav_thd,
            app="Antigravity",
            has_local_second=True,
            settings={"enabled": True, "escalation": "on_divergence", "wait_local_s": 1.0},
        )
        self.assertFalse(d["allow"])
        self.assertEqual(d["code"], "privacy_blocked_secret")

    def test_sanitize_cloud_inputs_strips_cursor_title_app_and_caps_vocab(self) -> None:
        big_vocab = [{"term": f"Term{i}", "sounds_like": ["secret"]} for i in range(40)]
        big_vocab[0] = {"term": "sk-1234567890abcdef", "sounds_like": []}
        v, hint, app, before = gate.sanitize_cloud_inputs(
            vocab=big_vocab,
            hint="Secret Project Title",
            app="Antigravity",
            before="private cursor paragraph before",
            settings={"enabled": True, "strip_context": True, "max_cloud_terms": 8},
        )
        self.assertEqual(hint, "")
        self.assertEqual(app, "")
        self.assertEqual(before, "")
        self.assertIsInstance(v, list)
        self.assertLessEqual(len(v), 8)
        self.assertTrue(all("sk-" not in item["term"] for item in v))
        self.assertTrue(all(item["sounds_like"] == [] for item in v))


if __name__ == "__main__":
    unittest.main()
