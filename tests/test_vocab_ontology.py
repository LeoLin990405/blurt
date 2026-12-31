"""Tests for lightweight Hotword <-> Ontology sidecar (vocab_ontology.py + dictation_vocab.py)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import dictation_vocab as vocab  # noqa: E402
import vocab_ontology as onto  # noqa: E402


def _make_sample_vault(root: Path) -> Path:
    (root / "concepts" / "Host").mkdir(parents=True)
    (root / "concepts" / "Agent").mkdir(parents=True)
    (root / "memories").mkdir(parents=True)

    (root / "concepts" / "Host" / "m4-a.md").write_text(
        "---\noid: host:m4-a\nclass: Host\npref_label: M4a\nalt_labels:\n- m4a\nstatus: active\nmerged_into: null\n---\n"
        "M4a Mac mini running Homelab services over Tailscale and CrossDesk.\n",
        encoding="utf-8",
    )
    (root / "concepts" / "Agent" / "antigravity.md").write_text(
        "---\noid: agent:antigravity\nclass: Agent\npref_label: Antigravity\nalt_labels:\n- antigravity\n"
        "status: retired\nmerged_into: agent:gemini\n---\nAntigravity agent environment.\n",
        encoding="utf-8",
    )
    # Empirical memory co-occurrences
    for idx in range(3):
        (root / "memories" / f"homelab-{idx}.md").write_text(
            f"# Homelab check {idx}\nN100 connects to M4a via Tailscale and CrossDesk.\n",
            encoding="utf-8",
        )
    return root


def _make_sample_vocab(path: Path) -> Path:
    doc = {
        "schema": 3,
        "terms": [
            {"term": "Antigravity", "sounds_like": [], "hits": 90, "source": "manual", "state": "active"},
            {"term": "RAID1", "sounds_like": [], "hits": 50, "source": "manual", "state": "active"},
            {"term": "N100", "sounds_like": [], "hits": 12, "source": "manual", "state": "active"},
            {"term": "HA500", "sounds_like": [], "hits": 11, "source": "manual", "state": "active"},
            {"term": "M4a", "sounds_like": [], "hits": 10, "source": "manual", "state": "active"},
            {"term": "Tailscale", "sounds_like": [], "hits": 8, "source": "manual", "state": "active"},
            {"term": "CrossDesk", "sounds_like": [], "hits": 5, "source": "manual", "state": "active"},
            {"term": "Lancaster", "sounds_like": [], "hits": 2, "source": "manual", "state": "active"},
            {"term": "LAELD7711", "sounds_like": [], "hits": 1, "source": "manual", "state": "active"},
            {"term": "SOAS", "sounds_like": [], "hits": 1, "source": "manual", "state": "active"},
            {"term": "ANT7511", "sounds_like": [], "hits": 1, "source": "manual", "state": "active"},
            {"term": "蓝卡", "sounds_like": [], "hits": 1, "source": "manual", "state": "active"},
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class TestVocabOntology(unittest.TestCase):
    def test_compile_links_concepts_and_preserves_vocabulary_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = _make_sample_vault(root / "vault")
            vpath = _make_sample_vocab(root / "dictation" / "vocabulary.json")
            before = vpath.read_text(encoding="utf-8")

            res = onto.compile_ontology_index(vault, vpath)
            self.assertTrue(res["ok"])
            self.assertEqual(vpath.read_text(encoding="utf-8"), before)  # vocabulary.json untouched
            self.assertEqual(res["terms_linked_to_concepts"], 2)  # M4a + Antigravity

            idx = onto.load(Path(res["output"]))
            assert idx is not None
            self.assertEqual(idx["terms"]["m4a"]["oid"], "host:m4-a")
            self.assertEqual(idx["terms"]["m4a"]["entity_type"], "Host")
            self.assertIn("homelab", idx["terms"]["m4a"]["domains"])
            self.assertEqual(idx["terms"]["antigravity"]["canonical_oid"], "agent:gemini")
            self.assertIn("Tailscale", idx["terms"]["n100"]["neighbors"])
            self.assertEqual(idx["terms"]["laeld7711"]["entity_type"], "Course")
            self.assertEqual(idx["terms"]["laeld7711"]["domains"], ["academic"])
            self.assertEqual(idx["terms"]["ha500"]["entity_type"], "Host")
            self.assertEqual(idx["terms"]["ha500"]["domains"], ["homelab"])

    def test_one_hop_neighbor_activation_and_polish_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = _make_sample_vault(root / "vault")
            vpath = _make_sample_vocab(root / "dictation" / "vocabulary.json")
            res = onto.compile_ontology_index(vault, vpath)
            idx = onto.load(Path(res["output"]))
            terms = vocab.load(vpath)

            # Saying N100 activates 1-hop neighbors (M4a, Tailscale, CrossDesk) ahead of high-hit Antigravity
            top = vocab.ranked(terms, raw="我看一下 N100 的状态", context="", limit=5, app="Terminal", ontology=idx)
            names = [t["term"] for t in top]
            self.assertIn("N100", names)
            self.assertIn("Tailscale", names)
            self.assertIn("M4a", names)

            # Polish expand_relevant pulls 1-hop neighbor Tailscale even when not spelled in raw
            matched = vocab.relevant(terms, "连一下 N100 看看", "")
            expanded = vocab.expand_relevant(terms, matched, raw="连一下 N100 看看", ontology=idx, max_neighbors=4)
            exp_names = {t["term"] for t in expanded}
            self.assertIn("Tailscale", exp_names)
            self.assertIn("M4a", exp_names)

    def test_academic_domain_damps_unrelated_high_hit_tech_terms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = _make_sample_vault(root / "vault")
            vpath = _make_sample_vocab(root / "dictation" / "vocabulary.json")
            res = onto.compile_ontology_index(vault, vpath)
            idx = onto.load(Path(res["output"]))
            terms = vocab.load(vpath)

            # Editing LAELD7711 notes in Obsidian: academic terms beat 90-hit Antigravity and 50-hit RAID1
            top = vocab.ranked(terms, raw="", context="LAELD7711 Week 3 Corpus Notes", limit=4, app="Obsidian", ontology=idx)
            names = {t["term"] for t in top}
            self.assertIn("LAELD7711", names)
            self.assertIn("Lancaster", names)
            self.assertNotIn("Antigravity", names)
            self.assertNotIn("RAID1", names)

    def test_casual_chat_damps_unmentioned_tech_but_keeps_explicitly_spoken(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = _make_sample_vault(root / "vault")
            vpath = _make_sample_vocab(root / "dictation" / "vocabulary.json")
            res = onto.compile_ontology_index(vault, vpath)
            idx = onto.load(Path(res["output"]))
            terms = vocab.load(vpath)

            # Explicit mention of Antigravity in WeChat still ranks #1 (never penalized when spoken)
            spoken = vocab.ranked(terms, raw="用 Antigravity 改一下", context="", limit=3, app="WeChat", ontology=idx)
            self.assertEqual(spoken[0]["term"], "Antigravity")

            # Casual utterance with no tech anchor in WeChat: non-tech term beats damped tech filler
            adj_tech = onto.ontology_adjustment(idx, "Antigravity", set(), {}, is_casual_app=True, direct_score=0)
            adj_academic = onto.ontology_adjustment(idx, "Lancaster", set(), {}, is_casual_app=True, direct_score=0)
            self.assertLess(adj_tech, 0)
            self.assertEqual(adj_academic, 0)

    def test_fail_open_when_ontology_disabled_or_missing(self) -> None:
        terms = [
            {"term": "Antigravity", "sounds_like": [], "hits": 90, "source": "manual"},
            {"term": "Lancaster", "sounds_like": [], "hits": 2, "source": "manual"},
        ]
        out = vocab.ranked(terms, raw="", context="", limit=1, app="Obsidian", ontology=False)
        self.assertEqual([t["term"] for t in out], ["Antigravity"])

    def test_pronoun_hints_and_polish_guard_allow_ta_disambiguation(self) -> None:
        import polish
        import polish_cloud

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = _make_sample_vault(root / "vault")
            vpath = _make_sample_vocab(root / "dictation" / "vocabulary.json")
            res = onto.compile_ontology_index(vault, vpath)
            idx = onto.load(Path(res["output"]))
            pfile = root / "dictation" / "pronouns.json"
            pfile.write_text(json.dumps({"王姐": "她", "糯米": "它"}, ensure_ascii=False), encoding="utf-8")

            # Zero overhead when utterance has no 他/她/它
            self.assertEqual(onto.pronoun_hints("重启一下 N100", "", index=idx, pronouns_path=pfile), [])

            # Entity hints fire when 他/她/它 is present
            h1 = onto.pronoun_hints("重启一下 N100，他卡死了", "", index=idx, pronouns_path=pfile)
            self.assertIn("N100 → 它", h1)
            h2 = onto.pronoun_hints("王姐说他明天来，顺便带糯米，他最近长胖了", "", index=idx, pronouns_path=pfile)
            self.assertIn("王姐 → 她", h2)
            self.assertIn("糯米 → 它", h2)

            # polish.guard() never blocks 他 -> 它/她 disambiguation even on very short sentences
            g1 = polish.guard("把猫抱过来，他冷了", "把猫抱过来，它冷了", cloud=False)
            self.assertTrue(g1["pass"], g1)
            g2 = polish.guard("我妈说他晚上来", "我妈说她晚上来", cloud=False)
            self.assertTrue(g2["pass"], g2)
            # Cloud prompt carries explicit pronoun disambiguation rule
            self.assertIn("他 / 她 / 它", polish_cloud.LIGHT)
            self.assertIn("他 / 她 / 它", polish_cloud.auto_messages("测试", [], None, None)[0]["content"])

    def test_local_openai_polish_never_hedges_same_gpu(self) -> None:
        from unittest import mock
        import polish

        eng = polish.Engine()
        local_cloud = {"provider": "custom-openai", "base_url": "http://127.0.0.1:11450/v1", "model": "Qwen4-35B", "key": "k"}
        remote_cloud = {"provider": "deepseek", "base_url": "https://api.deepseek.com", "model": "deepseek-flash", "key": "k"}
        self.assertTrue(polish._cloud_is_local(local_cloud))
        self.assertFalse(polish._cloud_is_local(remote_cloud))

        ok_reply = {"ok": True, "raw": "测试句子", "text": "测试句子。", "fell_back": False, "model": "custom-openai:Qwen4-35B", "ms": 1400}
        with mock.patch.object(polish, "cloud_polish", return_value=ok_reply) as m_cp, \
             mock.patch.object(polish, "hedged", side_effect=AssertionError("must not hedge localhost GPU")) as m_h:
            r1 = eng.polish("测试句子", model_id="gemma4-e4b", cloud=local_cloud, local_fallback=True)
            r2 = eng.structure("测试句子", model_id="gemma4-e4b", cloud=local_cloud, local_fallback=True, layout="auto")
            self.assertEqual(r1["text"], "测试句子。")
            self.assertEqual(r2["text"], "测试句子。")
            self.assertEqual(m_cp.call_count, 2)
            self.assertEqual(m_h.call_count, 0)

        # Remote cloud still uses hedged() when local_fallback=True
        with mock.patch.object(polish, "hedged", return_value=ok_reply) as m_h2:
            r3 = eng.structure("测试句子", model_id="gemma4-e4b", cloud=remote_cloud, local_fallback=True, layout="auto")
            self.assertEqual(r3["text"], "测试句子。")
            self.assertEqual(m_h2.call_count, 1)

    def test_polish_does_not_leak_unmentioned_ontology_neighbors(self) -> None:
        import polish
        terms = [
            {"term": "Agent", "sounds_like": [], "hits": 75, "source": "manual"},
            {"term": "Claude", "sounds_like": [], "hits": 25, "source": "manual"},
            {"term": "PR", "sounds_like": ["TPR"], "hits": 50, "source": "manual"},
        ]
        # #1832 & #1833 regressions: PPT must not pull PR; "没有装 C 那个 agent" must not pull Claude
        raw_1832 = "里面那个 PPT 里面那个质谱的 logo 是错的"
        raw_1833 = "前面的没有装 C 那个 agent 里面的备注上面要去写一下"
        self.assertEqual([t["term"] for t in vocab.relevant(terms, raw_1832, "")], [])
        self.assertNotIn("Claude", [t["term"] for t in vocab.relevant(terms, raw_1833, "")])
        self.assertTrue(polish._cloud_is_local({"base_url": "http://localhost:11434/v1"}))

    def test_dual_asr_rejects_whisper_cjk_stutter_and_prompt_anchors_primary(self) -> None:
        import dual_asr
        import polish_cloud

        # #1877 real Whisper stutter: "经常常常常往线的..." must be rejected at health gate
        res = dual_asr.compare(
            "您插上电源，插上网线了，你看一下吧。现在按照你那个说法去，去那个装的那个排线还是不亮灯。",
            "经常常常常往线的你看一下吧现在按照你那个说法去去那个装到那个排线还是不量等",
        )
        self.assertFalse(res["second_accepted"])
        self.assertEqual(res["reject_reason"], "repetition_loop")
        self.assertIn("stronger primary recognizer", polish_cloud.SECOND_NOTE)
        self.assertIn("NEVER copy, borrow, or invent", polish_cloud.LIGHT)

    def test_stage1_to_stage2_context_brief_hands_off_domains_without_typos(self) -> None:
        import omni_asr

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vault = _make_sample_vault(root / "vault")
            vpath = _make_sample_vocab(root / "dictation" / "vocabulary.json")
            res = onto.compile_ontology_index(vault, vpath)
            idx = onto.load(Path(res["output"]))

            brief = onto.context_brief(raw="看一下 N100 上面安布图的状态", context="", app="Terminal", index=idx)
            self.assertIn("homelab", brief["domains"])
            self.assertIn("Homelab & Infrastructure", brief["domain_labels"])
            prompt = omni_asr._build_user_prompt(["Ubuntu", "N100"], app="Terminal", topic_domains=brief["domain_labels"])
            self.assertIn("当前语境领域：", prompt)
            self.assertIn("Homelab & Infrastructure", prompt)
            self.assertIn("常用词汇提示：Ubuntu, N100", prompt)
            self.assertNotIn("安布图", prompt)


if __name__ == "__main__":
    unittest.main()
