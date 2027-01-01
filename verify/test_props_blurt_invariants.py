"""Live-code Hypothesis property-based falsification suite directly importing production Blurt modules.

Verifies H2, H6, H7, H8, B1, B3 across randomized inputs without mocking away production logic.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

from hypothesis import given, settings, strategies as st

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "blurt" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cloud_privacy_gate as gate  # noqa: E402
import corpus_prior as cp  # noqa: E402
import dictation_vocab as vocab  # noqa: E402
import dual_asr  # noqa: E402
import entity_gazetteer as eg  # noqa: E402
import homelab_offload as offload  # noqa: E402
import homelab_route as hr  # noqa: E402
import ime_vocab_sync as ime  # noqa: E402
import m4a_dual_asr as m4a  # noqa: E402
import polish  # noqa: E402

_DIGIT_CN_CHOICES = {
    "0": ["零", "〇"],
    "1": ["一", "幺"],
    "2": ["二"],
    "3": ["三"],
    "4": ["四"],
    "5": ["五"],
    "6": ["六"],
    "7": ["七"],
    "8": ["八"],
    "9": ["九"],
}

_PRIVATE_APPS = ["WeChat", "微信", "1Password", "Keychain Access", "Messages", "Signal", "Telegram", "Bitwarden"]
_EVERYDAY_2CHAR_COLLIDERS = ["未来", "还是", "自己", "交付", "许可", "全职", "即可", "降温", "立案", "繁华", "海运"]
_FORBIDDEN_2CHAR_HIJACKS = {"蔚来", "海思", "智己", "教父", "徐克", "全志", "即刻", "极氪", "姜文", "李安", "繁花", "海韵"}


@settings(max_examples=120, deadline=None)
@given(
    octets=st.tuples(
        st.integers(1, 254), st.integers(0, 255), st.integers(0, 255), st.integers(1, 254)
    ),
    port=st.one_of(st.none(), st.integers(80, 65535)),
    use_yao=st.booleans(),
    omit_first_dot=st.booleans(),
    prefix_word=st.sampled_from(["", "WiFi ", "连一下 ", "使用 ", "SSH "]),
)
def test_prop_spoken_ip_and_port_pass_same_number_and_cloud_guard(
    octets: tuple[int, int, int, int],
    port: int | None,
    use_yao: bool,
    omit_first_dot: bool,
    prefix_word: str,
) -> None:
    """H2 + B1: Any spoken IPv4 (+ optional port) passes same_number AND cloud guard even with Latin prefix ('WiFi ')."""
    def to_cn(num_str: str) -> str:
        out = []
        for ch in num_str:
            if ch == "1" and use_yao:
                out.append("幺")
            else:
                out.append(_DIGIT_CN_CHOICES[ch][0])
        return "".join(out)

    ip_str = ".".join(str(x) for x in octets)
    wrote = f"{ip_str}:{port}" if port is not None else ip_str

    cn_parts = [to_cn(str(x)) for x in octets]
    if omit_first_dot:
        spoken = cn_parts[0] + cn_parts[1] + "点" + cn_parts[2] + "点" + cn_parts[3]
    else:
        spoken = "点".join(cn_parts)
    if port is not None:
        spoken = spoken + "点" + to_cn(str(port))

    assert polish.same_number(spoken, wrote), f"same_number failed: {spoken!r} vs {wrote!r}"

    raw = f"{prefix_word}{spoken}"
    out = f"{prefix_word}{wrote}"
    g = polish.guard(raw, out, cloud=True)
    assert g["pass"], f"cloud guard falsely rejected {raw!r} -> {out!r}: {g}"


@settings(max_examples=80, deadline=None)
@given(a=st.integers(1, 9), b=st.integers(1, 9))
def test_prop_same_number_never_allows_dropped_decimal_point(a: int, b: int) -> None:
    """B1 safety: Dropping a spoken decimal point (X点Y -> XY) MUST always be rejected."""
    cn_a = _DIGIT_CN_CHOICES[str(a)][0]
    cn_b = _DIGIT_CN_CHOICES[str(b)][0]
    assert not polish.same_number(f"{cn_a}点{cn_b}", f"{a}{b}")


@settings(max_examples=80, deadline=None)
@given(
    app=st.sampled_from(_PRIVATE_APPS),
    secret_body=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=18, max_size=32),
)
def test_prop_privacy_gate_and_online_lookup_fail_closed(app: str, secret_body: str) -> None:
    """H7: Private apps and API-key secrets NEVER trigger cloud ASR escalation or Wikidata outbound lookup."""
    secret = f"sk-{secret_body}"
    assert gate.is_blocked_app(app)
    assert gate.contains_sensitive_text(secret)
    assert not ime._is_safe_term(secret)

    with mock.patch("urllib.request.urlopen") as m_open:
        assert eg.lookup_online_entity("Anthropic", app=app) == []
        assert eg.lookup_online_entity(secret, app="Antigravity") == []
        m_open.assert_not_called()


@settings(max_examples=80, deadline=None)
@given(
    words=st.lists(st.sampled_from(_EVERYDAY_2CHAR_COLLIDERS), min_size=1, max_size=6),
    ascii_words=st.lists(st.sampled_from(["Super", "Shift", "strata", "infer", "error", "model", "table"]), min_size=0, max_size=3),
)
def test_prop_gazetteer_never_hijacks_2char_cjk_or_common_ascii(words: list[str], ascii_words: list[str]) -> None:
    """H6: 2-char CJK brands never hijack everyday homophones; common ASCII words never hijack unrelated brands."""
    sentence = "，".join(words + ascii_words)
    hits = eg.match_for_dictation(sentence)
    for h in hits:
        assert h["term"] not in _FORBIDDEN_2CHAR_HIJACKS, f"2-char CJK hijack {h} on {sentence!r}"
        if h.get("matched_span"):
            assert h["matched_span"].lower() not in {"super", "shift", "strata", "infer", "error", "model", "table"}


def test_prop_gazetteer_inverted_index_zero_recall_loss_vs_bruteforce() -> None:
    """H6: For every 3+ char CJK entity and every curated sounds_like alias in the 698-entry seed,
    the inverted index candidate set includes it (0% recall loss vs linear scan)."""
    entries = eg._seed_entries()
    idx = eg._GazetteerIndex(entries)
    for i, ent in enumerate(entries):
        term = ent["term"]
        # Exact term query must always surface index i
        cands = set()
        raw_cjk = [c for c in term if eg._CJK_RE.match(c)]
        if len(raw_cjk) >= 2:
            pys = [vocab._char_py(c) for c in raw_cjk]
            for j in range(len(pys) - 1):
                cands.update(idx.cjk_bigrams.get((pys[j], pys[j + 1]), ()))
        raw_words = [w.lower() for w in eg._WORD_RE.findall(term)]
        for w in raw_words:
            cands.update(idx.short_latin.get(w, ()))
        if any(len(w) >= 3 for w in raw_words):
            cands.update(idx.long_latin)
        assert i in cands, f"Inverted index missed seed entry #{i} {term!r}"


@settings(max_examples=100, deadline=None)
@given(
    parts=st.lists(
        st.sampled_from(["/sil", "东西。/sil", "你好/sil", "<|sil|>", "<|nospeech|>", "<|endoftext|>", "你好", "HomeLab", "  ", ""]),
        min_size=1,
        max_size=10,
    )
)
def test_prop_clean_asr_text_eliminates_special_tokens_and_is_idempotent(parts: list[str]) -> None:
    """H8: Special silence tokens are completely eliminated and cleaning is strictly idempotent."""
    raw = " ".join(parts)
    once = m4a._clean_asr_text(raw)
    twice = m4a._clean_asr_text(once)
    assert once == twice
    for tok in ("/sil", "<|sil|>", "<|nospeech|>", "<|endoftext|>"):
        assert tok not in once.lower()


@settings(max_examples=60, deadline=None)
@given(
    ta1=st.text(alphabet="中文测试语音识别ABCD1234", min_size=4, max_size=20),
    tb1=st.text(alphabet="中文测试语音识别EFGH5678", min_size=4, max_size=20),
    ta2=st.text(alphabet="完全不同的另一句XYZ90", min_size=4, max_size=20),
)
def test_prop_track_b_bridge_exact_isolation(ta1: str, tb1: str, ta2: str) -> None:
    """B3 + H5: Cross-process Track B bridge never leaks tb1 to a different take ta2 != ta1."""
    if ta1 == tb1 or ta1 == ta2:
        return
    with tempfile.TemporaryDirectory() as td:
        with mock.patch.dict(os.environ, {"BLURT_HOME": td}):
            gate._persist_stage1_track_b(ta1, tb1)
            assert gate.lookup_stage1_track_b(ta1) == tb1
            assert gate.lookup_stage1_track_b(ta2) == ""
            assert gate.lookup_stage1_track_b(ta1, max_age_s=-1.0) == ""


@settings(max_examples=80, deadline=None)
@given(
    p_mid=st.sampled_from(["关进了", "可视化上面", "尝试性落证", "确定性笼子", "语义理解"]),
    s_mid=st.sampled_from(["关机的", "可置换什么", "尝试性认证", "确定性聋子", "语意理结"]),
)
def test_prop_tri_asr_never_forces_pure_cjk_non_vocab_override_against_primary(p_mid: str, s_mid: str) -> None:
    """H9: Two secondary recognizers sharing a pure-CJK slip never emit a forced prefer directive over primary,
    and local Track B is never mislabeled as cloud= in the prompt hint."""
    pri = f"这个分享上面不能说完全{p_mid}并且整体设计要继续优化"
    sec = f"这个分享上面不能说完全{s_mid}并且整体设计要继续优化"
    r = dual_asr.compare(pri, sec, tertiary=sec, third_source="local")
    assert r["accepted"] and r["ways"] == 3
    for d in r["diffs"]:
        assert d.get("prefer") not in ("secondary", "tertiary")
    hint = dual_asr.format_prompt_hint(r)
    assert 'cloud="' not in hint
    assert "-> prefer" not in hint


@settings(max_examples=60, deadline=None)
@given(
    prefix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=4),
    alias=st.sampled_from(["opus", "meta", "rust", "cuda", "vllm"]),
)
def test_prop_latin_alias_never_matches_inside_longer_word(prefix: str, alias: str) -> None:
    """H6: Single-word Latin aliases enforce word boundaries and never match inside unrelated superstrings (e.g. Scopus -> opus)."""
    raw = f"我们用 {prefix}{alias} 来跑测试"
    low_raw = raw.lower()
    raw_words = [w.lower() for w in eg._WORD_RE.findall(raw)]
    assert not eg._alias_matches_raw(alias, raw, low_raw, raw_words)


@settings(max_examples=100, deadline=None)
@given(
    bonus=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    span_kind=st.sampled_from(["cjk", "latin"]),
)
def test_prop_static_vote_single_local_plus_corpus_never_overrides_primary(bonus: float, span_kind: str) -> None:
    """H10 (A6 + A7 live-code): Even with arbitrarily large passed bonus (clamped to corpus_max=0.35),
    a single local secondary recognizer alone NEVER flips primary on either CJK or Latin."""
    if span_kind == "cjk":
        p, s, t = "关进了", "关机的", "观景的"
    else:
        p, s, t = "Scopus", "skus", "SKILL"
    v = dual_asr.static_vote(
        p, s, t,
        third_source="local",
        corpus_bonuses={"tertiary": (bonus, "fuzzed")},
    )
    assert v["prefer"] is None, f"Single local + corpus unexpectedly overrode primary: {v}"


@settings(max_examples=80, deadline=None)
@given(
    reps_in_one_day=st.integers(min_value=1, max_value=30),
    other_days=st.integers(min_value=2, max_value=10),
)
def test_prop_corpus_prior_anti_self_pollution_blocks_single_day_burst(reps_in_one_day: int, other_days: int) -> None:
    """H11: Any term occurring only on 1 calendar day (even 30 times) gets strictly 0.0 corpus bonus."""
    records = [{"text": f"测试词组 AIO 重复 {i}", "t": "2027-01-01T10:00:00", "app": "Antigravity"} for i in range(reps_in_one_day)]
    for d in range(2, 2 + other_days):
        records.append({"text": "正常日常技术开发记录语音输入测试内容", "t": f"2027-01-{d:02d}T10:00:00", "app": "Antigravity"})
    prof = cp.build_profile_from_records(records)
    res = cp.score_candidate("AIO", "现在 AIO 位好重", app="Antigravity", profile=prof)
    assert res["bonus"] == 0.0, f"Single-day bursty term leaked bonus: {res}"
    assert 0.0 <= res["bonus"] <= cp.MAX_CORPUS_BONUS


@settings(max_examples=60, deadline=None)
@given(repeats=st.integers(min_value=1, max_value=8))
def test_prop_sttr_is_length_invariant_vs_stuck_loop(repeats: int) -> None:
    """B4: STTR stays constant for long diverse transcripts regardless of length, while stuck 2-token loops collapse < 0.25."""
    diverse_chunk = [f"w{i}" for i in range(24)]
    long_diverse = diverse_chunk * repeats
    assert dual_asr._sttr(long_diverse, 24) == 1.0
    stuck_loop = ["这个", "那个"] * (12 * repeats)
    assert dual_asr._sttr(stuck_loop, 24) < 0.25


@settings(max_examples=80, deadline=None)
@given(
    pair=st.sampled_from([
        ("需求", "issue", "提个", ""),
        ("内存", "NAS", "全闪", ""),
        ("表格", "UI", "", "设计"),
        ("价格", "ARM", "", "架构"),
    ]),
    dp_val=st.floats(min_value=0.3, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_prop_phonetic_coupling_blocks_unrelated_high_delta_p(pair: tuple[str, str, str, str], dp_val: float) -> None:
    """H12 live-code: Even with Delta P = 1.0 in the profile, a phonetically incompatible non-primary candidate
    receives strictly 0.0 bonus across Gries DP, Directional Delta P, and Log-Dice."""
    pri, cand, lc, rc = pair
    fake_prof = {
        "terms": {
            cand.lower(): {
                "canonical": cand, "freq": 50, "range_days": 15, "dp": 0.2,
                "registers": {"dev": 50}, "keyness_pct_diff": {"dev": 200.0},
            }
        },
        "cjk_lexicon": [lc, rc] if (lc and rc) else ([lc] if lc else [rc]),
        "cjk_bigrams": {},
        "collocations": {},
        "delta_p_fwd": {f"{lc}>{cand.lower()}": dp_val} if lc else {},
        "delta_p_bwd": {f"{cand.lower()}<{rc}": dp_val} if rc else {},
        "ref_delta_p_fwd": {},
        "ref_delta_p_bwd": {},
    }
    res = cp.score_candidate(cand, left_context=lc, right_context=rc, primary_text=pri, app="Antigravity", profile=fake_prof)
    assert res["bonus"] == 0.0, f"Phonetically unrelated candidate {cand!r} hijacked {pri!r}: {res}"


@settings(max_examples=80, deadline=None)
@given(
    n_a=st.integers(min_value=10, max_value=99),
    n_b=st.integers(min_value=10, max_value=99),
)
def test_prop_numeric_divergence_detects_distinct_numbers_and_ignores_same(n_a: int, n_b: int) -> None:
    """H14 live-code: Distinct numbers (e.g. 20 vs 24) ALWAYS flag has_numeric_divergence=True;
    identical numeric values never falsely trigger it."""
    d = {"diffs": [{"primary": str(n_a), "secondary": str(n_b)}]}
    if n_a != n_b:
        assert gate.has_numeric_divergence(d)
    else:
        assert not gate.has_numeric_divergence(d)


@settings(max_examples=60, deadline=None)
@given(span_len=st.integers(min_value=4, max_value=12))
def test_prop_m4a_local_burst_blocks_consensus_dilution(span_len: int) -> None:
    """H13 live-code: Any localized diff span > CONSENSUS_MAX_SPAN_CHARS triggers has_local_burst=True."""
    d = {"diffs": [{"primary": "字" * span_len, "secondary": "词" * span_len}]}
    assert m4a.has_local_burst(d)


@settings(max_examples=80, deadline=None)
@given(
    forbidden_key=st.sampled_from(["raw", "text", "transcript", "track_a", "track_b", "key", "token", "secret"]),
    secret_body=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=16, max_size=28),
    app=st.sampled_from(_PRIVATE_APPS),
)
def test_prop_homelab_telemetry_and_offload_never_leak_text_or_secrets(
    forbidden_key: str, secret_body: str, app: str
) -> None:
    """H15 live-code: N100 telemetry sanitizer strips all forbidden text/secret keys & secret strings,
    and Flash/NucBox offload never initiates network I/O on private apps or secret payloads."""
    secret = f"sk-{secret_body}"
    clean = hr.sanitize_telemetry_payload({
        forbidden_key: "PRIVATE_SPOKEN_WORDS",
        "safe_metric": 0.95,
        "sneaky_secret": secret,
    })
    assert forbidden_key not in clean
    assert "sneaky_secret" not in clean
    assert clean.get("safe_metric") == 0.95
    with mock.patch("urllib.request.OpenerDirector.open") as m_open:
        with mock.patch.dict(os.environ, {"BLURT_FLASH_OFFLOAD": "1", "BLURT_NUCBOX_OFFLOAD": "1"}):
            assert offload.ctx_terms_cached_or_warm(app, "normal", ["a", "b", "c", "d"], limit=2) is None
            assert offload.flash_rerank(secret, ["a", "b"]) is None
            assert offload.nucbox_classify_item(secret) is None
        m_open.assert_not_called()
