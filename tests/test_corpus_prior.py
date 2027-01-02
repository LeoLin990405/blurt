"""Unit tests for corpus_prior (Gries's DP, Register Keyness, Log-Dice, Anti-Self-Pollution) and STTR/static_vote."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import corpus_prior as cp  # noqa: E402
import dual_asr as da  # noqa: E402


class CorpusPriorAndStaticVoteTests(unittest.TestCase):
    def _sample_records(self) -> list[dict]:
        rows = []
        # 5 days of dev takes with well-dispersed "skills", "PR", and collocation "可视"+"优化"
        for day in range(1, 6):
            for _ in range(3):
                rows.append({
                    "text": "这个可视化方案上面要继续优化，用 skills 跑一遍再提 PR。",
                    "t": f"2027-01-0{day}T10:00:00",
                    "app": "Antigravity",
                })
        # 5 days of chat takes without PR/skills
        for day in range(1, 6):
            rows.append({
                "text": "晚上一起吃饭吧，顺便聊聊周末安排。",
                "t": f"2027-01-0{day}T19:00:00",
                "app": "WeChat",
            })
        # 1 single-day bursty mistake "AIO" repeated 5 times on day 5 only
        for _ in range(5):
            rows.append({
                "text": "现在 AIO 位好重，去一下 AIO 位。",
                "t": "2027-01-05T11:50:00",
                "app": "Antigravity",
            })
        return rows

    def test_gries_dp_and_anti_self_pollution_gate(self) -> None:
        prof = cp.build_profile_from_records(self._sample_records())
        # Well-dispersed dev term "skills" (and singular lemma "SKILL") gets positive bonus in Antigravity
        r_skill_dev = cp.score_candidate("SKILL", "用 Scopus 来跑吧", app="Antigravity", profile=prof)
        self.assertGreater(r_skill_dev["bonus"], 0.15)
        self.assertLessEqual(r_skill_dev["bonus"], cp.MAX_CORPUS_BONUS)
        self.assertIn("skills", r_skill_dev["reason"])
        # Same dev-only term gets 0.0 in WeChat (Register Keyness guard)
        r_skill_chat = cp.score_candidate("skills", "晚上聊聊", app="WeChat", profile=prof)
        self.assertEqual(r_skill_chat["bonus"], 0.0)
        # Single-day bursty mistake "AIO" (10 times on 1 day) gets strictly 0.0 (Anti-Self-Pollution Gate)
        r_aio = cp.score_candidate("AIO", "现在 AIO 位好重", app="Antigravity", profile=prof)
        self.assertEqual(r_aio["bonus"], 0.0)
        # Unseen term "Scopus" gets 0.0
        r_scopus = cp.score_candidate("Scopus", "用 Scopus 来跑吧", app="Antigravity", profile=prof)
        self.assertEqual(r_scopus["bonus"], 0.0)

    def test_log_dice_collocation_scores_agreed_context(self) -> None:
        prof = cp.build_profile_from_records(self._sample_records())
        r_good = cp.score_candidate("可视化", "这个 方案上面要继续优化", app="Antigravity", profile=prof)
        r_bad = cp.score_candidate("可置换", "这个 方案上面要继续优化", app="Antigravity", profile=prof)
        self.assertGreater(r_good["bonus"], 0.15)
        self.assertIsNotNone(r_good["log_dice"])
        self.assertEqual(r_bad["bonus"], 0.0)

    def test_static_vote_axioms_and_sttr(self) -> None:
        # A1: two local models agreeing on pure CJK slip CANNOT override primary without prior
        v1 = da.static_vote("关进了确", "关机的确", "关机的确", third_source="local")
        self.assertIsNone(v1["prefer"])
        # A2: two local models + strong corpus collocation CAN override CJK primary
        v2 = da.static_vote(
            "软无油", "软路由", "软路由",
            third_source="local",
            corpus_bonuses={"secondary": (0.35, "Log-Dice=11.0"), "tertiary": (0.35, "Log-Dice=11.0")},
        )
        self.assertIn(v2["prefer"], ("secondary", "tertiary"))
        self.assertEqual(v2["prefer_text"], "软路由")
        # A3: local2 + TRUE cloud CAN override CJK primary
        v3 = da.static_vote("软无油", "软路由", "软路由", third_source="cloud")
        self.assertEqual(v3["prefer_text"], "软路由")
        # A7: single local + corpus prior NEVER blindly overrides Latin primary
        v4 = da.static_vote("Scopus", "skus", "SKILL", third_source="local", corpus_bonuses={"tertiary": (0.35, "corpus skills")})
        self.assertIsNone(v4["prefer"])
        # STTR: long diverse transcript stays high; stuck loop collapses
        diverse = [f"tok{i}" for i in range(24)] * 5
        stuck = ["这个", "那个"] * 60
        self.assertEqual(da._sttr(diverse, 24), 1.0)
        self.assertLess(da._sttr(stuck, 24), 0.25)

    def test_build_and_save_roundtrip_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "history.jsonl"
            dst = Path(td) / "corpus_profile.json"
            import json
            src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in self._sample_records()), encoding="utf-8")
            prof = cp.build_and_save(src=src, dst=dst, include_ref=False)
            self.assertTrue(dst.is_file())
            loaded = cp.load_profile(dst, auto_build=False)
            assert loaded is not None
            self.assertEqual(loaded["records"], prof["records"])

    def test_code_switching_directional_delta_p_and_phonetic_coupling(self) -> None:
        rows = []
        left_variants = ["我把", "用台", "跑在", "部署"]
        for idx, day in enumerate(range(1, 5)):
            lv = left_variants[idx]
            rows.append({"text": f"{lv}全闪 NAS 挂载到上面跑测试", "t": f"2027-01-0{day}T10:00:00", "app": "Antigravity"})
            rows.append({"text": "这个给上游提个 issue 过去吧", "t": f"2027-01-0{day}T11:00:00", "app": "Antigravity"})
            rows.append({"text": "整体 UI 设计要再优化一下", "t": f"2027-01-0{day}T12:00:00", "app": "Antigravity"})
        ref_docs = [
            {"text": "开源项目需要做验证工具和数学证明，用来校验不变量。", "doc_id": "ref:concepts/vf1.md"},
            {"text": "我们用形式验证来检验静态权重，并通过测试验证边界条件。", "doc_id": "ref:concepts/vf2.md"},
            {"text": "自动验证能直接产出反例，手工验证很难覆盖。", "doc_id": "ref:concepts/vf3.md"},
        ]
        prof = cp.build_profile_from_records(rows, reference_docs=ref_docs)
        self.assertEqual(prof["schema"], 2)
        self.assertGreater(len(prof["cjk_lexicon"]), 0)
        # Forward MLF cue: [全闪] -> NAS matches phonetically similar "纳斯", blocks unrelated "内存"
        r_nas_ok = cp.score_candidate("NAS", left_context="全闪", right_context="挂载", primary_text="纳斯", app="Antigravity", profile=prof)
        r_nas_blk = cp.score_candidate("NAS", left_context="全闪", right_context="挂载", primary_text="内存", app="Antigravity", profile=prof)
        self.assertGreater(r_nas_ok["bonus"], 0.20)
        self.assertIsNotNone(r_nas_ok["delta_p"])
        self.assertEqual(r_nas_blk["bonus"], 0.0)
        # Forward MLF cue: [提个] -> issue matches "Es", blocks unrelated "需求"
        r_iss_ok = cp.score_candidate("issue", left_context="提个", primary_text="Es", app="Antigravity", profile=prof)
        r_iss_blk = cp.score_candidate("issue", left_context="提个", primary_text="需求", app="Antigravity", profile=prof)
        self.assertGreater(r_iss_ok["bonus"], 0.20)
        self.assertEqual(r_iss_blk["bonus"], 0.0)
        # Backward MLF cue: UI <- [设计]
        r_ui = cp.score_candidate("UI", right_context="设计", primary_text="有爱", app="Antigravity", profile=prof)
        self.assertGreater(r_ui["bonus"], 0.15)
        self.assertIsNotNone(r_ui["delta_p"])
        # Scopus <-> SKILL and 不乐 <-> blurt pass phonetic compatibility
        self.assertTrue(cp.phonetically_compatible("Scopus", "SKILL"))
        self.assertTrue(cp.phonetically_compatible("不乐", "blurt"))
        # Log-Likelihood G^2 keyness is finite & signed
        self.assertGreater(cp.compute_log_likelihood_g2(50, 1000, 1, 1000), 10.0)
        self.assertLess(cp.compute_log_likelihood_g2(1, 1000, 50, 1000), -10.0)

    def test_extract_accent_profile_enforces_multi_day_and_privacy_filter(self) -> None:
        rows = [
            # Multi-day recurring accent repair: 星 -> 芯 across 2 days (kept)
            {"raw": "瑞星微开发板", "text": "瑞芯微开发板", "t": "2027-01-01T10:00:00", "app": "Antigravity"},
            {"raw": "瑞星微刷机", "text": "瑞芯微刷机", "t": "2027-01-02T10:00:00", "app": "Antigravity"},
            # Single-day bursty repair: 壁 -> 必 on 1 day only (blocked by anti-self-pollution)
            {"raw": "壁挂逻辑", "text": "必挂逻辑", "t": "2027-01-02T11:00:00", "app": "Antigravity"},
            {"raw": "壁挂技能", "text": "必挂技能", "t": "2027-01-02T11:05:00", "app": "Antigravity"},
            # Trivial particle swap: 的 -> 得 (excluded from lexical accent hint)
            {"raw": "写的好看", "text": "写得好看", "t": "2027-01-01T12:00:00", "app": "Antigravity"},
            {"raw": "跑的很快", "text": "跑得很快", "t": "2027-01-02T12:00:00", "app": "Antigravity"},
            # Secret-bearing record (excluded)
            {"raw": "sk-1234567890abcdef12345 瑞星微", "text": "sk-1234567890abcdef12345 瑞芯微", "t": "2027-01-03T10:00:00", "app": "Antigravity"},
        ]
        ap = cp.extract_accent_profile(rows)
        pairs = {(p["from"], p["to"]) for p in ap["pairs"]}
        self.assertIn(("星", "芯"), pairs)
        self.assertNotIn(("壁", "必"), pairs)
        self.assertNotIn(("的", "得"), pairs)
        hint = cp.accent_prompt_hint({"accent_profile": ap})
        self.assertIn("星→芯", hint)
        self.assertLessEqual(len(hint), 200)


if __name__ == "__main__":
    unittest.main()
