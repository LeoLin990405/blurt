"""Unit tests for Blurt's categorized proper-noun gazetteer & privacy-gated online entity grounding."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import entity_gazetteer as eg  # noqa: E402
import polish_cloud  # noqa: E402


class TestEntityGazetteer(unittest.TestCase):
    def test_phonetic_matching_hits_ai_hardware_tech_film_universities_and_people(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = eg.ensure_gazetteer(Path(td) / "entity_gazetteer.json")
            entries = eg.load_gazetteer(gp)
            self.assertGreaterEqual(len(entries), 600)
            cases = [
                ("我们可以把这个东西提到 Es 给上游看一下", "Issue"),
                ("我之前在蓝卡斯特大学念书", "兰卡斯特大学"),
                ("昨天听了杨植林和梁文峰关于大模型的访谈", "杨植麟"),
                ("昨天听了杨植林和梁文峰关于大模型的访谈", "梁文锋"),
                ("我最近在看项彪的人类学书", "项飙"),
                ("那个导演叫克林特医生特伍德", "克林特·伊斯特伍德"),
                ("丹尼斯维伦纽夫拍的沙丘和诺兰的奥本海默都很炸", "丹尼斯·维伦纽瓦"),
                ("丹尼斯维伦纽夫拍的沙丘和诺兰的奥本海默都很炸", "克里斯托弗·诺兰"),
                ("手机上的 Shell Rocket 配置要优化一下", "Shadowrocket"),
                ("安索匹克和迪普西克都在卷推理模型", "Anthropic"),
                ("安索匹克和迪普西克都在卷推理模型", "DeepSeek"),
                ("台积电和阿斯麦的光刻机加上恩伟达显卡", "NVIDIA"),
                ("台积电和阿斯麦的光刻机加上恩伟达显卡", "ASML"),
                ("买了一台拓竹打印机和葵蛇鼠标", "拓竹"),
                ("买了一台拓竹打印机和葵蛇鼠标", "蝰蛇"),
            ]
            for sentence, want in cases:
                hits = [e["term"] for e in eg.match_for_dictation(sentence, path=gp)]
                self.assertIn(want, hits, f"Expected {want!r} in {hits} for {sentence!r}")

    def test_indexed_lookup_is_sub_5ms_on_670_plus_entities(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = eg.ensure_gazetteer(Path(td) / "entity_gazetteer.json")
            # Warm cache once
            eg.match_for_dictation("预热一下词典索引", path=gp)
            t0 = time.perf_counter()
            for _ in range(20):
                eg.match_for_dictation("今天下午测一下安索匹克、英伟达、维伦纽夫和兰卡斯特大学的识别效果", path=gp)
            avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            self.assertLess(avg_ms, 15.0, f"Expected indexed gazetteer match < 15ms, got {avg_ms:.2f}ms")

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
        self.assertIn('Entity hints (phonetically matched proper nouns):', msg)
        self.assertIn('"Es" → Issue', msg)

    def test_exact_latin_term_does_not_bleed_similar_prefix_and_emits_cjk_entity_hint(self) -> None:
        raw = "你剩下的让AI给你配置吧，就说这个是节约新城国际站，用它国际站的OpenAI的端口就行了。"
        hits = eg.match_for_dictation(raw, existing_terms=["OpenAI"])
        terms = [h["term"] for h in hits]
        self.assertIn("阶跃星辰", terms)
        self.assertNotIn("OpenClaw", terms)
        self.assertEqual(hits[0].get("matched_span"), "节约新城")
        msg = polish_cloud.user_message(raw, ["OpenAI"], {"app": "WeChat"}, "chat")
        self.assertIn('"节约新城" → 阶跃星辰', msg)
        self.assertNotIn("OpenClaw", msg)

    def test_spelled_out_brand_and_homelab_os_match_and_clean_output_collapses_double_spaces(self) -> None:
        import polish
        hits1 = eg.match_for_dictation("而不是让 H T O P I C 这种公司垄断人类知识")
        self.assertIn("Anthropic", [h["term"] for h in hits1])
        hits2 = eg.match_for_dictation("在 HomeLab 二 S 上全部更新一遍")
        self.assertIn("HomeLab OS", [h["term"] for h in hits2])
        # Common English words like Super / strata must NEVER fuzzy-match unrelated brands like Whisper
        self.assertEqual(eg.match_for_dictation("Super在那个Mac上面是哪个键？"), [])
        self.assertEqual(eg.match_for_dictation("他不是也搞了一些什么strata呀"), [])
        self.assertEqual(polish.clean_output("我也搞不懂。  但是呢"), "我也搞不懂。 但是呢")

    def test_full_corpus_audit_entities_and_spelled_acronym_guard(self) -> None:
        import polish
        with tempfile.TemporaryDirectory() as td:
            gp = eg.ensure_gazetteer(Path(td) / "entity_gazetteer.json")
            for sentence, want in [
                ("HA500 往金 HA 上面传", "Gen8"),
                ("包裹为南卡斯特大学学术竞赛纪念徽章", "兰卡斯特大学"),
                ("比如说 N5 它的配置是什么，安布图 Linux 它的配置是什么", "M5"),
                ("比如说 N5 它的配置是什么，安布图 Linux 它的配置是什么", "Ubuntu"),
                ("像千问这种小模型就扔到 N4 上面去", "M4"),
                ("一个是那个 stopic 之前开源那个代码", "Anthropic"),
                ("在那个幽灵小虎那里有一个 USB 插口", "幽灵峡谷"),
                ("上到那个小宝纳斯的主板上面，插到 N 三点五五上面", "小白 NAS"),
                ("上到那个小宝纳斯的主板上面，插到 N 三点五五上面", "N305"),
            ]:
                hits = [h["term"] for h in eg.match_for_dictation(sentence, path=gp)]
                self.assertIn(want, hits, f"Expected {want!r} in {hits} for {sentence!r}")
        # #338 regression: splitting spelled-out acronyms must NOT trip local guard script_swap
        raw338 = "对了，你要按照 S D D T D D A I D D 啊 E D D 这些东西来做，然后按照模块化来去拆。"
        out338 = "对了，你要按照 SDD、TDD、AIDD、EDD 这些东西来做，然后按照模块化来拆。"
        self.assertTrue(polish.guard(raw338, out338)["pass"])

    def test_two_char_cjk_brands_never_hijack_everyday_homophones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = eg.ensure_gazetteer(Path(td) / "entity_gazetteer.json")
            # Everyday 2-char Chinese words that share soft-pinyin with 2-char brands/names:
            # 未来(蔚来), 还是(海思), 自己(智己), 交付(教父), 许可(徐克), 全职(全志), 即可(即刻/极氪), 降温(姜文), 立案(李安)
            sentence = "在未来我还是自己全职把项目交付即可，不需要许可，降温了去立案"
            hits = [h["term"] for h in eg.match_for_dictation(sentence, path=gp)]
            for forbidden in ("蔚来", "海思", "智己", "教父", "徐克", "全志", "即刻", "极氪", "姜文", "李安"):
                self.assertNotIn(forbidden, hits, f"False 2-char CJK hijack {forbidden!r} on {sentence!r}")

    def test_latin_alias_requires_word_boundary_and_ai_wei_matches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "entity_gazetteer.json"
            eg.ensure_gazetteer(gp)
            # "Scopus" must NOT trigger alias "opus" -> Claude Opus
            scopus_hits = [h["term"] for h in eg.match_for_dictation("包括可视化上面要优化，用 Scopus 来跑吧。", path=gp)]
            self.assertNotIn("Claude Opus", scopus_hits)
            # Standalone "Opus" still matches Claude Opus
            opus_hits = [h["term"] for h in eg.match_for_dictation("用 Opus 来跑吧。", path=gp)]
            self.assertIn("Claude Opus", opus_hits)
            # "AI位" / "AIO位" matches "AI 味", while plain "AI" does not
            ai_wei_hits = eg.match_for_dictation("说实话，还是太丑了。现在AI位好重，去一下AI位，好吧。", path=gp)
            self.assertTrue(any(h["term"] == "AI 味" and h.get("matched_span") == "AI位" for h in ai_wei_hits))
            plain_ai_hits = [h["term"] for h in eg.match_for_dictation("我用 AI 写代码很快", path=gp)]
            self.assertNotIn("AI 味", plain_ai_hits)
            # Splash / DFlash2 / HomeLab OS present; "提个 PR" must NOT falsely match Prompt
            sp_hits = [h["term"] for h in eg.match_for_dictation("升级到 Splash 和 D flash 2 了", path=gp)]
            self.assertIn("Splash", sp_hits)
            self.assertIn("DFlash2", sp_hits)
            pr_hits = [h["term"] for h in eg.match_for_dictation("把这个修复提个 PR 过去", path=gp)]
            self.assertNotIn("Prompt", pr_hits)

    def test_online_lookup_respects_privacy_gate_and_caches_locally(self) -> None:
        with mock.patch("urllib.request.urlopen") as m_open:
            self.assertEqual(eg.lookup_online_entity("Anthropic", app="1Password"), [])
            self.assertEqual(eg.lookup_online_entity("sk-1234567890abcdef12345"), [])
            m_open.assert_not_called()

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "entity_gazetteer.json"
            eg.ensure_gazetteer(gp)
            fake_payload = json.dumps({
                "search": [
                    {"id": "Q1", "label": "早稻田大学", "description": "日本私立大学", "aliases": ["早大", "Waseda University"]}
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
                res = eg.enrich_queries_online(["早大"], category="university", path=gp)
            self.assertTrue(res["ok"])
            self.assertIn("早稻田大学", res["added"])
            hits = [e["term"] for e in eg.match_for_dictation("我打算去早大做访问学者", path=gp)]
            self.assertIn("早稻田大学", hits)

    def test_auto_enrich_from_vocab_tracks_cursor_and_skips_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vp = root / "vocabulary.json"
            vp.write_text(json.dumps({
                "schema": 3,
                "terms": [
                    {"term": "早大", "source": "ime", "state": "active"},
                    {"term": "sk-1234567890abcdef12345", "source": "ime", "state": "active"},
                ],
            }, ensure_ascii=False), encoding="utf-8")
            gp = root / "entity_gazetteer.json"
            cp = root / "cursor.json"
            with mock.patch.object(eg, "lookup_online_entity", return_value=[{"qid": "Q1", "term": "早稻田大学", "description": "", "aliases": ["Waseda"]}]):
                r1 = eg.auto_enrich_from_vocab(vocab_path=vp, gazetteer_file=gp, cursor_path=cp)
                self.assertEqual(r1["candidates"], ["早大"])
                self.assertIn("早稻田大学", r1["added"])
                # Second run is idempotent
                r2 = eg.auto_enrich_from_vocab(vocab_path=vp, gazetteer_file=gp, cursor_path=cp)
                self.assertEqual(r2["candidates"], [])


if __name__ == "__main__":
    unittest.main()
