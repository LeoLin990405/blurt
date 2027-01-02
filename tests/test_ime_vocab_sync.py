"""Unit tests for read-only macOS Native IME -> Blurt vocabulary sync."""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import ime_vocab_sync as ime  # noqa: E402


class TestImeVocabSync(unittest.TestCase):
    def _make_text_replacements_db(self, path: Path) -> None:
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE ZTEXTREPLACEMENTENTRY (ZSHORTCUT TEXT, ZPHRASE TEXT, ZWASDELETED INTEGER)")
        con.executemany(
            "INSERT INTO ZTEXTREPLACEMENTENTRY VALUES (?, ?, ?)",
            [
                ("omw", "On my way!", 0),              # sentence punct -> rejected
                ("msd", "马上到！", 0),                  # sentence punct -> rejected
                ("mail", "leo@example.com", 0),         # email PII -> rejected
                ("tok", "sk-1234567890abcdef", 0),      # secret -> rejected
                ("omx", "oMLX", 0),                     # clean technical term -> accepted
                ("lk", "兰卡", 0),                       # clean proper noun -> accepted
                ("del", "DeletedTerm", 1),              # soft-deleted -> ignored
            ],
        )
        con.commit()
        con.close()

    def _make_dynamic_pinyin_db(self, path: Path) -> None:
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE Words (Identifier INTEGER PRIMARY KEY, Seed INTEGER, Reading BLOB, Surface BLOB)")
        rows = [
            (1, 100, "keyide".encode("utf-16-le"), "可以的".encode("utf-16-le")),          # stop-char -> rejected
            (2, 101, "lexie".encode("utf-16-le"), "L额写".encode("utf-16-le")),             # broken mixed typo -> rejected
            (3, 102, "goal".encode("utf-16-le"), "goal".encode("utf-16-le")),               # pure lowercase -> rejected
            (4, 103, "huawei".encode("utf-16-le"), "华威".encode("utf-16-le")),             # clean CJK proper noun
            (5, 104, "kuishe".encode("utf-16-le"), "蝰蛇".encode("utf-16-le")),             # clean CJK proper noun
            (6, 105, "peizhi".encode("utf-16-le"), "配置".encode("utf-16-le")),             # common word -> LLM rejects
            (7, 106, "qwen".encode("utf-16-le"), "QwenASR".encode("utf-16-le")),            # CamelCase -> deterministic keep
        ]
        con.executemany("INSERT INTO Words VALUES (?, ?, ?, ?)", rows)
        con.commit()
        con.close()

    def test_sync_merges_clean_terms_preserves_manual_and_advances_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_dict = root / "LocalDictionary"
            local_dict.write_text("typora\nTypora\n123456\n", encoding="utf-8")
            tr_db = root / "TextReplacements.db"
            self._make_text_replacements_db(tr_db)
            py_db = root / "DynamicPhraseLexicon_zh_Hans.db"
            self._make_dynamic_pinyin_db(py_db)

            vocab_path = root / "vocabulary.json"
            vocab_path.write_text(
                json.dumps({
                    "schema": 3,
                    "terms": [
                        {"term": "oMLX", "source": "manual", "state": "active", "hits": 5, "seen": 5, "sounds_like": []}
                    ],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            cursor_path = root / "ime-vocab-cursor.json"

            # Mock local LLM returning genuine proper nouns + 1 hallucinated word that MUST be rejected
            with mock.patch.object(ime, "_filter_proper_nouns_local_llm", return_value=["华威", "蝰蛇"]):
                res = ime.sync_ime_vocab(
                    vocab_path=vocab_path,
                    cursor_path=cursor_path,
                    local_dict_path=local_dict,
                    text_replacements_path=tr_db,
                    dynamic_pinyin_path=py_db,
                    use_llm=True,
                )

            self.assertTrue(res["ok"])
            self.assertEqual(set(res["added"]), {"Typora", "兰卡", "QwenASR", "华威", "蝰蛇"})
            self.assertEqual(res["last_seed"], 106)

            saved = json.loads(vocab_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema"], 3)
            # Existing manual entry untouched
            omlx = next(t for t in saved["terms"] if t["term"] == "oMLX")
            self.assertEqual(omlx["source"], "manual")
            self.assertEqual(omlx["hits"], 5)
            # Backup created
            self.assertTrue(vocab_path.with_suffix(".json.bak-ime").is_file())

            # Second run with same DB is idempotent (0 new scanned_pinyin because cursor advanced)
            res2 = ime.sync_ime_vocab(
                vocab_path=vocab_path,
                cursor_path=cursor_path,
                local_dict_path=local_dict,
                text_replacements_path=tr_db,
                dynamic_pinyin_path=py_db,
                use_llm=True,
            )
            self.assertEqual(res2["scanned_pinyin"], 0)
            self.assertEqual(res2["added_count"], 0)

    def test_llm_filter_verifies_verbatim_and_fails_closed_when_offline(self) -> None:
        with mock.patch.object(ime._DIRECT_OPENER, "open", side_effect=OSError("connection refused")):
            self.assertEqual(ime._filter_proper_nouns_local_llm(["华威", "配置"]), [])

    def test_llm_filter_defaults_to_splash_11455_with_reasoning_none_without_touching_11450(self) -> None:
        self.assertIn(":11455/", ime.DEFAULT_LOCAL_LLM_URL)
        seen_reqs = []

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": '["Splash", "DFlash2"]'}}]}).encode("utf-8")

        def fake_open(req, timeout=20.0):
            seen_reqs.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _Resp()

        with mock.patch.object(ime._DIRECT_OPENER, "open", side_effect=fake_open):
            out = ime._filter_proper_nouns_local_llm(["Splash", "DFlash2", "配置"])
        self.assertEqual(out, ["Splash", "DFlash2"])
        self.assertEqual(len(seen_reqs), 1)
        self.assertIn(":11455/", seen_reqs[0][0])
        self.assertNotIn(":11450/", seen_reqs[0][0])
        self.assertEqual(seen_reqs[0][1].get("reasoning_effort"), "none")
        self.assertEqual(seen_reqs[0][1].get("chat_template_kwargs"), {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
