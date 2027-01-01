"""Unit tests for Blurt's categorized proper-noun gazetteer & privacy-gated online entity grounding."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import entity_gazetteer as eg  # noqa: E402
import polish_cloud  # noqa: E402


class TestEntityGazetteer(unittest.TestCase):
    def test_phonetic_matching_hits_brands_universities_people_and_tech(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = eg.ensure_gazetteer(Path(td) / "entity_gazetteer.json")
            cases = [
                ("我们可以把这个东西提到 Es 给上游看一下", "Issue"),
                ("我之前在蓝卡斯特大学念语料库语言学", "兰卡斯特大学"),
                ("昨天听了杨植林和梁文峰关于大模型的访谈", "杨植麟"),
                ("昨天听了杨植林和梁文峰关于大模型的访谈", "梁文锋"),
                ("我最近在看项彪的人类学书", "项飙"),
                ("那个导演叫克林特医生特伍德", "克林特·伊斯特伍德"),
                ("手机上的 Shell Rocket 配置要优化一下", "Shadowrocket"),
                ("安索匹克刚发布了新模型", "Anthropic"),
            ]
            for sentence, want in cases:
                hits = [e["term"] for e in eg.match_for_dictation(sentence, path=gp)]
                self.assertIn(want, hits, f"Expected {want!r} in {hits} for {sentence!r}")

    def test_unrelated_ordinary_sentence_gets_zero_bloat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = eg.ensure_gazetteer(Path(td) / "entity_gazetteer.json")
            hits = eg.match_for_dictation("今天晚上吃什么好呢，要不早点休息吧", path=gp)
            self.assertEqual(hits, [])

    def test_polish_cloud_user_message_dynamically_injects_matched_entity(self) -> None:
        msg = polish_cloud.user_message("我们可以把这个东西提到 Es 给上游看一下", ["Blurt"], {"app": "Antigravity"}, None)
        self.assertIn("Words: ", msg)
        first_line = msg.splitlines()[0]
        self.assertIn("Blurt", first_line)
        self.assertIn("Issue", first_line)

    def test_online_lookup_respects_privacy_gate_and_caches_locally(self) -> None:
        with mock.patch("urllib.request.urlopen") as m_open:
            # Private app and secret text MUST make 0 outbound calls
            self.assertEqual(eg.lookup_online_entity("Anthropic", app="1Password"), [])
            self.assertEqual(eg.lookup_online_entity("sk-1234567890abcdef12345"), [])
            m_open.assert_not_called()

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "entity_gazetteer.json"
            eg.ensure_gazetteer(gp)
            fake_payload = json.dumps({
                "search": [
                    {"id": "Q1", "label": "京都大学", "description": "日本国立大学", "aliases": ["京大", "Kyoto University"]}
                ]
            }).encode("utf-8")

            class _Resp:
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def read(self):
                    return fake_payload

            with mock.patch("urllib.request.urlopen", return_value=_Resp()):
                res = eg.enrich_queries_online(["京大"], category="university", path=gp)
            self.assertTrue(res["ok"])
            self.assertIn("京都大学", res["added"])
            hits = [e["term"] for e in eg.match_for_dictation("我打算去京大做访问学者", path=gp)]
            self.assertIn("京都大学", hits)


if __name__ == "__main__":
    unittest.main()
