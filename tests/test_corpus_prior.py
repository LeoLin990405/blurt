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
            prof = cp.build_and_save(src=src, dst=dst)
            self.assertTrue(dst.is_file())
            loaded = cp.load_profile(dst, auto_build=False)
            assert loaded is not None
            self.assertEqual(loaded["records"], prof["records"])


if __name__ == "__main__":
    unittest.main()
