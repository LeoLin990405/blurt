"""Unit tests for Blurt <-> memfw bridge (`memfw_bridge.py`) and full-duplex runner (`omni_duplex.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/blurt/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import homelab_route  # noqa: E402
import memfw_bridge  # noqa: E402
import omni_duplex  # noqa: E402


def test_privacy_redline_blocks_secrets_and_sensitive_apps():
    assert memfw_bridge.is_sensitive_text("我的验证码是 482910，快填一下") is True
    assert memfw_bridge.is_sensitive_text("API key sk-abcdef1234567890") is True
    assert memfw_bridge.is_sensitive_text("普通技术架构方案", app="1Password") is True
    assert memfw_bridge.is_sensitive_text("我们把 Blurt 润色切到 oMLX Qwen4-35B，速度提升一倍", app="Cursor") is False


def test_detect_memory_trigger():
    assert memfw_bridge.detect_memory_trigger("存进记忆：明天下午三点和团队评审架构") == ("memory", "明天下午三点和团队评审架构")
    assert memfw_bridge.detect_memory_trigger("帮我记个待办，把 Blurt 接入 memfw 词库同步") == ("todo", "把 Blurt 接入 memfw 词库同步")
    assert memfw_bridge.detect_memory_trigger("记一下这个电话号码") is None  # casual chat not hijacked
    assert memfw_bridge.detect_memory_trigger("今天天气不错") is None


def test_sync_vocab_extracts_recurring_terms_without_overwriting_manual(tmp_path):
    vault = tmp_path / "fleet-vault"
    mem = vault / "memories"
    mem.mkdir(parents=True)
    (mem / "m1.md").write_text("# Homelab OS\nUses SuperAgent, CrossDesk, RK3588S, MiniCPM-o.\n", encoding="utf-8")
    (mem / "m2.md").write_text("# Fleet Notes\nDeploy SuperAgent and CrossDesk on RK3588S with MiniCPM-o.\n", encoding="utf-8")
    (mem / "m3.md").write_text("# feedback-change-event-1234\ndeadbeefcafe should be ignored.\n", encoding="utf-8")

    vp = tmp_path / "vocabulary.json"
    vp.write_text(json.dumps({
        "schema": 3,
        "terms": [{"term": "CrossDesk", "source": "manual", "state": "active", "hits": 5, "seen": 0, "sounds_like": []}],
    }), encoding="utf-8")

    res = memfw_bridge.sync_vocab(vault=vault, vocab_path=vp, min_docs=2, max_terms=20, dry_run=False)
    assert res["ok"] is True
    assert "SuperAgent" in res["added"]
    assert "RK3588S" in res["added"]
    assert "MiniCPM-o" in res["added"]
    assert "CrossDesk" not in res["added"]  # existing manual term untouched

    saved = json.loads(vp.read_text(encoding="utf-8"))
    manual = next(t for t in saved["terms"] if t["term"] == "CrossDesk")
    assert manual["source"] == "manual" and manual["hits"] == 5
    synced = next(t for t in saved["terms"] if t["term"] == "SuperAgent")
    assert synced["source"] == "memfw"


def test_stage_candidate_writes_only_to_candidates_blurt(tmp_path):
    vault = tmp_path / "fleet-vault"
    (vault / "memories").mkdir(parents=True)
    res = memfw_bridge.stage_candidate(
        title="Blurt 切到 oMLX 35B",
        body="实测 oMLX Qwen4-35B 命中 Prefix KV Cache 后短句润色仅 245ms。",
        kind="decision_or_pref",
        tags=["blurt", "omlx"],
        source_app="Cursor",
        take_id="t-1",
        vault=vault,
    )
    assert res["ok"] is True
    p = Path(res["path"])
    assert p.parent == vault / "_candidates" / "blurt"
    assert p.is_file()
    assert list((vault / "memories").glob("*")) == []  # NEVER mutates memories/ directly!

    # Sensitive text is rejected
    bad = memfw_bridge.stage_candidate("secret", "登录密码是 abc123456", vault=vault)
    assert bad["ok"] is False and bad["reason"] == "sensitive_content"


def test_distill_history_filters_chat_and_stages_decisions(tmp_path):
    vault = tmp_path / "fleet-vault"
    (vault / "memories").mkdir(parents=True)
    hp = tmp_path / "history.jsonl"
    hp.write_text("\n".join([
        json.dumps({"id": "1", "app": "WeChat", "text": "好的收到晚上吃啥"}),
        json.dumps({"id": "2", "app": "WeChat", "text": "刚才的验证码是 654321 赶紧填进去别过期了"}),
        json.dumps({"id": "3", "app": "Cursor", "text": "决定把 Blurt 的实时润色彻底切到本地 oMLX Qwen4-35B，实测比云端更快更准。"}),
        json.dumps({"id": "4", "app": "Cursor", "text": "记个待办：下周给 MiniCPM-o 5.5 的全双工助手加上全局快捷键。"}),
    ]), encoding="utf-8")

    with mock.patch.object(
        memfw_bridge,
        "triage_take",
        return_value=("decision_or_pref", 0.91),
    ), mock.patch.object(
        memfw_bridge,
        "_distill_with_m4a",
        side_effect=lambda txt, kind, app: {"title": f"提炼-{kind}", "summary": txt, "tags": ["blurt"], "model": "qwen3:4b", "endpoint": "http://m4a"},
    ):
        res = memfw_bridge.distill_history(since_hours=48, vault=vault, history_path=hp, dry_run=False)
    assert res["ok"] is True
    assert res["staged_count"] == 2
    assert res["skipped_short_or_sensitive"] == 2
    assert len(list((vault / "_candidates" / "blurt").glob("*.md"))) == 2


def test_omni_duplex_pcm_conversion():
    import struct
    raw = struct.pack("<4h", 0, 16384, -16384, 32767)
    f32 = omni_duplex.pcm_s16_to_f32(raw)
    assert len(f32) == 4
    assert abs(f32[0] - 0.0) < 1e-6
    assert abs(f32[1] - 0.5) < 1e-4
    assert abs(f32[2] + 0.5) < 1e-4


def test_resolve_audio_device_skips_virtual_and_picks_builtin_mac_mic():
    fake_devs = [(0, "CrossDesk Microphone"), (1, "Zhongyue的iPhone Microphone"), (2, "MacBook Pro Microphone")]
    with mock.patch.object(omni_duplex, "list_avfoundation_audio_devices", return_value=fake_devs):
        spec, label = omni_duplex.resolve_audio_device("auto")
    assert spec == ":2"
    assert "MacBook Pro Microphone" in label
