# /// script
# requires-python = ">=3.10"
# ///
"""Chinese & Code-Switching Corpus Linguistics Engine for Blurt Multi-ASR Voting (stdlib-only).

Grounds ASR tie-breaking in quantitative Corpus Linguistics tailored for Mandarin + Chinese-English
Code-Switching (Brezina 2018; Gries 2013; Sinclair 1991; Biber & Conrad 2019; McEnery & Xiao LCMC;
Feng et al. 2004 Accessor Variety; Myers-Scotton Matrix Language Frame):

  1. Unsupervised Chinese Lexical Chunking (PMI Cohesion + Accessor Variety):
     Extracts true 2-4 char Chinese lexical units (e.g. 可视化, 形式化, 全闪, 软路由, 确定性)
     without external ML segmenters, eliminating cross-word bigram noise (e.g. "个可", "的笼"),
     and tokenizes Chinese + English into ONE unified mixed-script token stream.
  2. Gries (2013) Directional Association Delta P (L->R forward & R->L backward):
     Captures asymmetric Matrix-Language-Frame (MLF) Chinese-English & Chinese-Chinese cues:
       - Forward  dP(L->R): [全闪] -> NAS (+0.986), [提个] -> issue (+0.710)
       - Backward dP(R->L): UI <- [设计] (+0.884), ARM <- [架构] (+0.712), skills <- [优化] (+0.645)
  3. Phonetic-Collocational Coupling Guard (`phonetically_compatible`):
     Directional Delta P ONLY awards a bonus to a non-primary candidate when it is phonetically
     compatible with primary (soft-pinyin / cross-lingual sound bridge / compact edit distance),
     preventing high-dP frames like `[提个] -> issue` from hijacking unrelated words like `提个需求`.
  4. Dispersion & Register Keyness (Gries's DP + Brezina %DIFF + Log-Likelihood G^2):
     - Anti-Self-Pollution Gate: `range_days >= MIN_RANGE_DAYS (2)` & `dp <= MAX_DP (0.75)` & `freq >= 3`.
     - App Register partitioning (`dev` | `chat` | `other`) prevents dev terms leaking into WeChat.
  5. Two-Layer Reference Corpus (Read-Only `memfw` `concepts/` + `memories/`):
     - Layer 1 (Target Spoken Corpus): `~/.blurt/dictation/history.jsonl` (oral dispersion & MLF frames).
     - Layer 2 (Written Reference Corpus): curated local `memfw` vault Markdown (secrets & code fenced
       out) supplying Log-Likelihood G^2 spoken-vs-written Keyness, richer Chinese PMI/AV vocabulary,
       and written Chinese / code-switching collocations (capped by `REF_WEIGHT_MULT = 0.75`).
  6. Strict Bounded Output:
     Final `bonus` is ALWAYS clamped to `[0.0, MAX_CORPUS_BONUS]` (`0.35`), matching the Z3-proved
     Static Weighted ROVER envelope in `dual_asr.py` & `verify/verify_dictation_bounds.py`.

CLI:
  python3 corpus_prior.py build [--history PATH] [--ref-vault PATH] [--no-ref] [--out PATH]
  python3 corpus_prior.py query <candidate> [--left "..."] [--right "..."] [--primary "..."] [--app Antigravity]
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import difflib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

try:
    import dictation_vocab as _vocab
except ImportError:
    _vocab = None

try:
    import cloud_privacy_gate as _privacy_gate
except ImportError:
    _privacy_gate = None

try:
    import memfw_bridge as _memfw_bridge
except ImportError:
    _memfw_bridge = None

# Formal Anti-Self-Pollution, Coupling & Bounded Prior Constants (imported directly by Z3 / Hypothesis)
MAX_CORPUS_BONUS: float = 0.35
MIN_RANGE_DAYS: int = 2
MAX_DP: float = 0.75
MIN_FREQ: int = 3
LOG_DICE_THRESHOLD: float = 5.0
DELTA_P_THRESHOLD: float = 0.25
KWIC_WINDOW: int = 6
PMI_MIN_COHESION: float = 2.5
AV_MIN_VARIETY: int = 2
REF_WEIGHT_MULT: float = 0.75

_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]*")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_MIXED_SEG_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]*|[\u3400-\u4dbf\u4e00-\u9fff]+")
_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]{1,80}`")
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")

# Stop boundary characters that should NOT start or end extracted Chinese lexical chunks
_CJK_EDGE_STOP = frozenset("的了是在和也就不都把被给跟对到比从向于着过吗呢吧啊嘛呀哇哦嗯呃个这那们些么样很太挺蛮")

# Compact cross-lingual phonetic map (English initial/syllable -> soft-pinyin initials) for code-switching coupling
_EN_TO_PY_INITIALS: dict[str, tuple[str, ...]] = {
    "a": ("a", "ai", "e"),
    "b": ("b", "p"),
    "c": ("k", "s", "c", "z"),
    "d": ("d", "t"),
    "e": ("i", "y", "e", "a"),
    "f": ("f",),
    "g": ("g", "j"),
    "h": ("h",),
    "i": ("i", "y", "ai"),
    "j": ("j", "z"),
    "k": ("k", "g"),
    "l": ("l", "n"),
    "m": ("m",),
    "n": ("n", "l"),
    "o": ("o", "a", "w"),
    "p": ("p", "b"),
    "q": ("q", "k", "c"),
    "r": ("r", "l"),
    "s": ("s", "x", "z", "c"),
    "t": ("t", "d"),
    "u": ("y", "u", "w"),
    "v": ("w", "f", "v"),
    "w": ("w", "u"),
    "x": ("x", "s", "k"),
    "y": ("y", "i"),
    "z": ("z", "s", "c"),
}

_DEV_APPS = frozenset({
    "antigravity", "orca", "claude", "codex", "cursor", "visual studio code", "code",
    "terminal", "iterm", "iterm2", "warp", "ghostty", "zed", "xcode", "pycharm",
    "intellij", "chatgpt", "windsurf", "alacritty", "kitty",
})
_CHAT_APPS = frozenset({
    "wechat", "微信", "messages", "信息", "telegram", "whatsapp", "slack",
    "feishu", "飞书", "lark", "discord", "qq", "dingtalk", "钉钉", "line", "signal",
})

_CACHE_PATH: str = ""
_CACHE_MTIME: float = -1.0
_CACHE_PROFILE: dict[str, Any] | None = None


def blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def history_path() -> Path:
    return blurt_home() / "dictation" / "history.jsonl"


def profile_path() -> Path:
    return blurt_home() / "dictation" / "corpus_profile.json"


def app_register(app: str | None) -> str:
    """Map frontmost app name to coarse linguistic register (`dev` | `chat` | `other`)."""
    low = (app or "").strip().lower()
    if not low:
        return "other"
    for k in _DEV_APPS:
        if k in low:
            return "dev"
    for k in _CHAT_APPS:
        if k in low:
            return "chat"
    return "other"


def compute_gries_dp(counts_by_part: dict[str, int], part_sizes: dict[str, int]) -> float:
    """Compute Gries's Deviation of Proportions DP in [0.0, 1.0]."""
    total_freq = sum(v for v in counts_by_part.values() if v > 0)
    total_size = sum(v for v in part_sizes.values() if v > 0)
    if total_freq <= 0 or total_size <= 0:
        return 1.0
    dp = 0.0
    for part, sz in part_sizes.items():
        if sz <= 0:
            continue
        expected = sz / total_size
        observed = max(0, counts_by_part.get(part, 0)) / total_freq
        dp += abs(observed - expected)
    return round(min(1.0, max(0.0, 0.5 * dp)), 4)


def compute_log_dice(o11: int, r1: int, c1: int) -> float:
    """Compute Brezina (2018) / Rychly (2008) Log-Dice association score in [0.0, 14.0]."""
    if o11 <= 0 or (r1 + c1) <= 0:
        return 0.0
    val = 14.0 + math.log2((2.0 * o11) / (r1 + c1))
    return round(max(0.0, min(14.0, val)), 3)


def compute_delta_p(o11: int, cue_total: int, outcome_total: int, total_n: int) -> float:
    """Compute Gries (2013) Directional Delta P: P(outcome | cue) - P(outcome | ~cue) in [-1.0, 1.0]."""
    if o11 <= 0 or cue_total <= 0 or total_n <= cue_total:
        return 0.0
    p_given = min(1.0, o11 / cue_total)
    p_not = min(1.0, max(0, outcome_total - o11) / (total_n - cue_total))
    return round(max(-1.0, min(1.0, p_given - p_not)), 4)


def compute_log_likelihood_g2(o1: int, n1: int, o2: int, n2: int) -> float:
    """Compute Brezina (2018) / Rayson & Garside (2000) signed Log-Likelihood G^2 keyness.

    Positive = over-represented in target corpus (o1/n1 > o2/n2); negative = under-represented.
    """
    if n1 <= 0 or n2 <= 0 or (o1 + o2) <= 0:
        return 0.0
    total_o = o1 + o2
    total_n = n1 + n2
    e1 = n1 * total_o / total_n
    e2 = n2 * total_o / total_n
    g2 = 0.0
    if o1 > 0 and e1 > 0:
        g2 += o1 * math.log(o1 / e1)
    if o2 > 0 and e2 > 0:
        g2 += o2 * math.log(o2 / e2)
    g2 *= 2.0
    sign = 1.0 if (o1 / n1) >= (o2 / n2) else -1.0
    return round(sign * g2, 2)


def compute_percent_diff(freq_target: int, size_target: int, freq_ref: int, size_ref: int) -> float:
    """Compute Gabrielatos & Marchi / Brezina `%DIFF` keyness effect size (capped at [-100, 1000])."""
    if size_target <= 0:
        return 0.0
    nf_t = (freq_target / size_target) * 10000.0
    if size_ref <= 0 or freq_ref <= 0:
        return 1000.0 if freq_target > 0 else 0.0
    nf_r = (freq_ref / size_ref) * 10000.0
    if nf_r <= 0:
        return 1000.0 if nf_t > 0 else 0.0
    return round(max(-100.0, min(1000.0, ((nf_t - nf_r) * 100.0) / nf_r)), 2)


def _cjk_bigrams(text: str) -> list[str]:
    chars = _CJK_RE.findall(text or "")
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def _latin_tokens(text: str) -> list[str]:
    return [w.lower() for w in _LATIN_RE.findall(text or "") if len(w) >= 2]


def _normalize_latin_stem(tok: str) -> str:
    low = tok.strip().lower()
    if len(low) >= 4 and low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def phonetically_compatible(primary: str, alt: str) -> bool:
    """Phonetic-Collocational Coupling Guard (H12).

    Returns True iff `primary` and `alt` are plausibly the same spoken sounds (so a directional
    Delta P cue like `[提个] -> issue` can resolve `Es <-> issue` or `Scopus <-> SKILL`, while
    strictly refusing to hijack an unrelated real word like `需求 <-> issue`).
    """
    p = (primary or "").strip()
    a = (alt or "").strip()
    if not p or not a:
        return True  # empty primary (dropped word) can always accept candidate
    p_low, a_low = p.lower(), a.lower()
    if p_low == a_low:
        return True
    p_compact = re.sub(r"[\s\-._/]+", "", p_low)
    a_compact = re.sub(r"[\s\-._/]+", "", a_low)
    if p_compact == a_compact:
        return True

    p_cjk = _CJK_RE.findall(p)
    a_cjk = _CJK_RE.findall(a)
    p_lat = _LATIN_RE.findall(p_low)
    a_lat = _LATIN_RE.findall(a_low)

    # Case 1: Both predominantly CJK -> soft-pinyin similarity (n/l, z/zh, in/ing aware)
    if p_cjk and a_cjk and not p_lat and not a_lat:
        if _vocab is not None:
            p_py = "".join(_vocab._char_py(c) for c in p_cjk)
            a_py = "".join(_vocab._char_py(c) for c in a_cjk)
            if p_py and a_py:
                if p_py == a_py:
                    return True
                dist = _levenshtein(p_py, a_py)
                return dist <= max(2, int(0.45 * max(len(p_py), len(a_py))))
        # Fallback if dictation_vocab unavailable: shared CJK char or similar length
        return bool(set(p_cjk) & set(a_cjk))

    # Case 2: Both contain Latin -> compact edit / shared consonant skeleton / prefix overlap
    if p_lat and a_lat:
        pw = "".join(p_lat)
        aw = "".join(a_lat)
        if pw == aw or pw in aw or aw in pw:
            return True
        if _normalize_latin_stem(pw) == _normalize_latin_stem(aw):
            return True
        # Consonant skeleton (soft-normalized + deduped: Scopus ~ SKILL -> skps vs skl, skus ~ skill -> sks vs skl, AI ~ AIO)
        def _en_cons(s: str) -> str:
            c = re.sub(r"[aeiou]", "", s).replace("c", "k").replace("q", "k").replace("ph", "f")
            return re.sub(r"(.)\1+", r"\1", c)
        p_cons = _en_cons(pw)
        a_cons = _en_cons(aw)
        if p_cons and a_cons and p_cons[0] == a_cons[0]:
            if _levenshtein(p_cons, a_cons) <= max(2, int(0.5 * max(len(p_cons), len(a_cons)))):
                return True
        # Short acronym overlap (e.g. Es ~ issue, OK ~ oak)
        if pw[0] == aw[0] and _levenshtein(pw, aw) <= max(2, int(0.55 * max(len(pw), len(aw)))):
            return True
        # Vowel-initial English borrowing (e.g. "es" ~ "issue": s in both)
        if len(pw) <= 3 and len(aw) <= 6 and p_cons and a_cons and p_cons[0] == a_cons[0]:
            return True
        return False

    # Case 3: Cross-lingual (one CJK, one Latin — e.g. "不乐" <-> "blurt", "纳斯" <-> "NAS", "一休" <-> "issue", "有爱" <-> "UI")
    cjk_chars = p_cjk if p_cjk else a_cjk
    lat_word = "".join(a_lat if p_cjk else p_lat)
    if cjk_chars and lat_word:
        if _vocab is not None:
            cjk_py = [_vocab._char_py(c) for c in cjk_chars]
            first_py = cjk_py[0] if cjk_py else ""
            joined_py = "".join(cjk_py)
            if not joined_py or len(cjk_chars) > max(4, len(lat_word) + 1):
                return False
            # Special English letter-name pronunciations for 2-3 letter acronyms (e.g. UI -> you ai, AI -> ei ai, PR -> pi a)
            _LETTER_PY = {
                "a": "ei", "b": "bi", "c": "si", "d": "di", "e": "i", "f": "ef", "g": "ji", "h": "ei",
                "i": "ai", "j": "jei", "k": "kei", "l": "el", "m": "em", "n": "en", "o": "ou", "p": "pi",
                "q": "qiu", "r": "a", "s": "es", "t": "ti", "u": "you", "v": "wi", "w": "da", "x": "ek",
                "y": "wai", "z": "zi",
            }
            if len(lat_word) <= 3:
                spelled_py = "".join(_LETTER_PY.get(ch, ch) for ch in lat_word)
                if _levenshtein(joined_py, spelled_py) <= max(2, int(0.45 * max(len(joined_py), len(spelled_py)))):
                    return True
            # Consonant-skeleton + pinyin similarity check (blocks "内存 (nc)" vs "NAS (ns)", passes "纳斯 (ns)" vs "NAS (ns)")
            allowed = _EN_TO_PY_INITIALS.get(lat_word[0], ())
            init_ok = bool(first_py and any(first_py.startswith(init) for init in allowed))
            py_cons = re.sub(r"[aeiou]", "", joined_py)
            en_cons = re.sub(r"[aeiou]", "", lat_word)
            # Soft-normalize pinyin/English consonant pairs (c/s/z/sh, r/l/n, b/p, d/t, g/k)
            def _soft_cons(s: str) -> str:
                return (
                    s.replace("sh", "s").replace("zh", "z").replace("ch", "c")
                    .replace("l", "n").replace("r", "n").replace("p", "b").replace("t", "d").replace("k", "g")
                )
            sc_py, sc_en = _soft_cons(py_cons), _soft_cons(en_cons)
            if init_ok:
                if sc_py and sc_en:
                    if len(sc_py) >= 2 and sc_en.startswith(sc_py[:2]):
                        return True
                    if _levenshtein(sc_py, sc_en) <= max(1, int(0.4 * max(len(sc_py), len(sc_en)))):
                        return True
                if _levenshtein(joined_py, lat_word) <= max(2, int(0.5 * max(len(joined_py), len(lat_word)))):
                    return True
        return False

    return False


def extract_chinese_lexicon(
    texts: Iterable[str],
    *,
    min_freq: int = MIN_FREQ,
    min_pmi: float = PMI_MIN_COHESION,
    min_av: int = AV_MIN_VARIETY,
    max_words: int = 4000,
) -> set[str]:
    """Unsupervised Chinese lexical chunk extractor using Internal PMI + Accessor Variety (Feng et al. 2004).

    Eliminates cross-word dirty bigrams (e.g. "个可" from "这个可视化") without external ML segmenters.
    """
    char_cnt: dict[str, int] = collections.Counter()
    ngram_cnt: dict[str, int] = collections.Counter()
    left_nbrs: dict[str, set[str]] = collections.defaultdict(set)
    right_nbrs: dict[str, set[str]] = collections.defaultdict(set)
    total_chars = 0

    for text in texts:
        for seg in _MIXED_SEG_RE.findall(text or ""):
            if seg[0].isascii():
                continue
            n = len(seg)
            total_chars += n
            for ch in seg:
                char_cnt[ch] += 1
            for k in (2, 3, 4):
                if n < k:
                    continue
                for i in range(n - k + 1):
                    w = seg[i : i + k]
                    if w[0] in _CJK_EDGE_STOP or w[-1] in _CJK_EDGE_STOP:
                        continue
                    ngram_cnt[w] += 1
                    left_nbrs[w].add(seg[i - 1] if i > 0 else "^")
                    right_nbrs[w].add(seg[i + k] if i + k < n else "$")

    if total_chars <= 0:
        return set()

    scored: list[tuple[float, int, str]] = []
    for w, cnt in ngram_cnt.items():
        if cnt < min_freq:
            continue
        av = min(len(left_nbrs[w]), len(right_nbrs[w]))
        if av < min_av:
            continue
        # Internal cohesion: minimum PMI across every binary split w = u + v
        pw = cnt / total_chars
        min_split_pmi = float("inf")
        for split in range(1, len(w)):
            u, v = w[:split], w[split:]
            cu = char_cnt[u] if len(u) == 1 else ngram_cnt.get(u, 0)
            cv = char_cnt[v] if len(v) == 1 else ngram_cnt.get(v, 0)
            if cu <= 0 or cv <= 0:
                min_split_pmi = -1.0
                break
            pmi = math.log2((pw * total_chars * total_chars) / (cu * cv))
            if pmi < min_split_pmi:
                min_split_pmi = pmi
        if min_split_pmi >= min_pmi:
            scored.append((min_split_pmi, cnt, w))

    scored.sort(key=lambda x: (-x[1], -x[0]))
    return {w for _, _, w in scored[:max_words]}


def tokenize_mixed(text: str, cjk_lexicon: set[str] | frozenset[str] | None = None) -> list[str]:
    """Unified Chinese-English mixed-script tokenizer (longest-match over Chinese PMI/AV lexicon + Latin tokens)."""
    lex = cjk_lexicon or ()
    out: list[str] = []
    for seg in _MIXED_SEG_RE.findall(text or ""):
        if seg[0].isascii():
            low = seg.lower()
            if len(low) >= 2:
                out.append(low)
            continue
        # Forward longest-match (4 -> 3 -> 2) over extracted Chinese lexicon; fallback to 2-char chunk or char
        i = 0
        n = len(seg)
        while i < n:
            matched = ""
            if lex:
                for k in (4, 3, 2):
                    if i + k <= n and seg[i : i + k] in lex:
                        matched = seg[i : i + k]
                        break
            if matched:
                out.append(matched)
                i += len(matched)
            elif i + 2 <= n and seg[i] not in _CJK_EDGE_STOP and seg[i + 1] not in _CJK_EDGE_STOP:
                # Keep boundary 2-char chunk for Chinese Matrix-Language-Frame slots (e.g. "提个", "全闪")
                out.append(seg[i : i + 2])
                i += 2
            else:
                i += 1
    return out


def _clean_markdown(raw_md: str, max_chars: int = 8000) -> str:
    """Strip YAML frontmatter, fenced code blocks, URLs, and secrets from a reference Markdown note."""
    s = _FRONTMATTER_RE.sub("", raw_md or "")
    s = _CODE_FENCE_RE.sub(" ", s)
    s = _INLINE_CODE_RE.sub(" ", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _URL_RE.sub(" ", s)
    s = s[:max_chars]
    if _privacy_gate is not None and _privacy_gate.contains_sensitive_text(s):
        return ""
    return s


def load_memfw_reference_docs(vault: Path | None = None, *, max_files: int = 2000) -> list[dict[str, Any]]:
    """Read-only loader for curated local `memfw` Markdown (`concepts/` + `memories/`) as Layer-2 Reference Corpus."""
    v = vault
    if v is None and _memfw_bridge is not None:
        try:
            v = _memfw_bridge.resolve_vault()
        except Exception:
            v = None
    if v is None:
        cand = Path.home() / ".local" / "share" / "memfw" / "fleet-vault"
        v = cand if cand.is_dir() else None
    if v is None or not v.is_dir():
        return []

    docs: list[dict[str, Any]] = []
    for sub in ("concepts", "memories"):
        d = v / sub
        if not d.is_dir():
            continue
        for md in sorted(d.rglob("*.md")):
            if len(docs) >= max_files:
                break
            # Skip hidden dirs / candidate staging files
            if any(part.startswith((".", "_")) for part in md.relative_to(v).parts):
                continue
            try:
                txt = _clean_markdown(md.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            if len(txt.strip()) < 20:
                continue
            docs.append({"text": txt, "doc_id": f"ref:{sub}/{md.name}", "register": "written"})
    return docs


_PARTICLE_REPAIRS = frozenset({
    ("的", "得"), ("得", "的"), ("的", "地"), ("地", "的"),
    ("他", "她"), ("她", "他"), ("他", "它"), ("它", "他"), ("她", "它"), ("它", "她"),
    ("在", "再"), ("再", "在"), ("嘛", "吗"), ("吗", "嘛"), ("哪", "那"), ("那", "哪"),
})


def extract_accent_profile(
    records: Iterable[dict[str, Any]],
    *,
    min_count: int = 2,
    max_pairs: int = 12,
) -> dict[str, Any]:
    """Mine recurring speaker phonological/homophone repairs from `raw -> text` dictation history.

    Strictly filters out secrets/PII, trivial particle/pronoun swaps (的/得/地, 他/她/它),
    and single-occurrence noise (`count < min_count`).
    """
    if _vocab is None:
        return {"total_soft_repairs": 0, "pairs": []}
    pair_cnt: dict[tuple[str, str], int] = collections.Counter()
    pair_days: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    total_soft = 0

    for rec in records:
        if not isinstance(rec, dict):
            continue
        raw_s = str(rec.get("raw") or "")
        txt_s = str(rec.get("text") or "")
        if not raw_s or not txt_s or raw_s == txt_s:
            continue
        if _privacy_gate is not None and _privacy_gate.contains_sensitive_text(raw_s, txt_s):
            continue
        raw_c = "".join(_CJK_RE.findall(raw_s))
        txt_c = "".join(_CJK_RE.findall(txt_s))
        if not raw_c or not txt_c or raw_c == txt_c:
            continue
        day = str(rec.get("t") or "")[:10] or "unknown"
        sm = difflib.SequenceMatcher(None, raw_c, txt_c, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "replace" and (i2 - i1) == (j2 - j1) and 1 <= (i2 - i1) <= 3:
                a, b = raw_c[i1:i2], txt_c[j1:j2]
                if a == b:
                    continue
                if "".join(_vocab._char_py(c) for c in a) == "".join(_vocab._char_py(c) for c in b):
                    total_soft += 1
                    if (a, b) in _PARTICLE_REPAIRS:
                        continue
                    pair_cnt[(a, b)] += 1
                    pair_days[(a, b)].add(day)

    ranked = [
        {"from": a, "to": b, "count": cnt, "days": len(pair_days[(a, b)])}
        for (a, b), cnt in pair_cnt.most_common()
        if cnt >= min_count and len(pair_days[(a, b)]) >= MIN_RANGE_DAYS
    ][:max_pairs]
    return {"total_soft_repairs": total_soft, "pairs": ranked}


def accent_prompt_hint(profile: dict[str, Any] | None = None, *, max_pairs: int = 8) -> str:
    """Build a compact, Prefix-KV-Cache-friendly 1-line personal accent hint for polish system prompt."""
    prof = profile if isinstance(profile, dict) else load_profile()
    if not prof:
        return ""
    ap = prof.get("accent_profile")
    if not isinstance(ap, dict):
        return ""
    pairs = [p for p in (ap.get("pairs") or []) if isinstance(p, dict) and p.get("from") and p.get("to")][:max_pairs]
    if not pairs:
        return ""
    items = ", ".join(f"{p['from']}→{p['to']}" for p in pairs)
    return (
        f"Personal accent repairs mined from speaker history (apply ONLY when context requires it): {items}."
    )[:200]


def build_profile_from_records(
    records: Iterable[dict[str, Any]],
    *,
    reference_docs: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build unified Chinese + Code-Switching corpus profile (v2) with optional Layer-2 Reference Corpus."""
    spoken_rows = [r for r in records if isinstance(r, dict) and str(r.get("text") or "").strip()]
    ref_rows = [d for d in (reference_docs or ()) if isinstance(d, dict) and str(d.get("text") or "").strip()]

    # Step 1: Unsupervised Chinese PMI + Accessor-Variety lexicon across spoken + reference texts
    all_texts = [str(r["text"]) for r in spoken_rows] + [str(d["text"]) for d in ref_rows]
    cjk_lexicon = extract_chinese_lexicon(all_texts)

    # Step 2: Spoken Target Corpus statistics (Gries DP, Register Keyness, MLF Directional Delta P, Log-Dice)
    day_sizes: dict[str, int] = collections.Counter()
    reg_sizes: dict[str, int] = collections.Counter()
    term_days: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    term_regs: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    term_surface: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    cjk_uni: dict[str, int] = collections.Counter()
    cjk_days: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    cjk_cooc: dict[tuple[str, str], int] = collections.Counter()

    # Unified mixed-script token counts & directional adjacent pairs (L->R and R->L)
    mix_uni: dict[str, int] = collections.Counter()
    mix_days: dict[str, set[str]] = collections.defaultdict(set)
    dir_pair_cnt: dict[tuple[str, str], int] = collections.Counter()
    dir_pair_days: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    total_mix_tokens = 0

    n_records = 0
    total_chars = 0

    for rec in spoken_rows:
        text = str(rec.get("text") or "").strip()
        n_records += 1
        sz = len(text)
        total_chars += sz
        day = str(rec.get("t") or "")[:10] or "unknown"
        reg = app_register(str(rec.get("app") or ""))
        day_sizes[day] += sz
        reg_sizes[reg] += sz

        for m in _LATIN_RE.finditer(text):
            surf = m.group(0)
            low = surf.lower()
            if len(low) < 2:
                continue
            term_days[low][day] += 1
            term_regs[low][reg] += 1
            term_surface[low][surf] += 1

        # Clean CJK bigrams + KWIC skip-bigram collocations
        bis = _cjk_bigrams(text)
        for bi in bis:
            cjk_uni[bi] += 1
            cjk_days[bi][day] += 1
        n_bi = len(bis)
        for i in range(n_bi):
            b1 = bis[i]
            hi = min(n_bi, i + KWIC_WINDOW + 1)
            for j in range(i + 2, hi):
                b2 = bis[j]
                if b1 == b2:
                    continue
                pair = (b1, b2) if b1 <= b2 else (b2, b1)
                cjk_cooc[pair] += 1

        # Unified mixed-script sequence + immediate Code-Switching boundary frames (CN_2char <-> EN)
        mtoks = tokenize_mixed(text, cjk_lexicon)
        total_mix_tokens += len(mtoks)
        for tok in mtoks:
            mix_uni[tok] += 1
            mix_days[tok].add(day)
        for i in range(len(mtoks) - 1):
            u, v = mtoks[i], mtoks[i + 1]
            if u != v:
                dir_pair_cnt[(u, v)] += 1
                dir_pair_days[(u, v)].add(day)
        # Also extract exact immediate 2-char Chinese frames flanking every English token (MLF slots)
        segs = _MIXED_SEG_RE.findall(text)
        for i, seg in enumerate(segs):
            if seg[0].isascii() and len(seg) >= 2:
                e = seg.lower()
                if i > 0 and not segs[i - 1][0].isascii() and len(segs[i - 1]) >= 2:
                    lf = segs[i - 1][-2:]
                    if lf != e:
                        if lf not in mix_uni:
                            mix_uni[lf] += 1
                        dir_pair_cnt[(lf, e)] += 1
                        dir_pair_days[(lf, e)].add(day)
                if i + 1 < len(segs) and not segs[i + 1][0].isascii() and len(segs[i + 1]) >= 2:
                    rf = segs[i + 1][:2]
                    if rf != e:
                        if rf not in mix_uni:
                            mix_uni[rf] += 1
                        dir_pair_cnt[(e, rf)] += 1
                        dir_pair_days[(e, rf)].add(day)

    # Step 3: Layer-2 Reference Corpus statistics (written memfw notes -> G^2 keyness + written directional Delta P)
    ref_total_chars = 0
    ref_term_freq: dict[str, int] = collections.Counter()
    ref_term_docs: dict[str, set[str]] = collections.defaultdict(set)
    ref_mix_uni: dict[str, int] = collections.Counter()
    ref_dir_cnt: dict[tuple[str, str], int] = collections.Counter()
    ref_dir_docs: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    ref_total_mix = 0

    for idx_d, doc in enumerate(ref_rows):
        text = str(doc.get("text") or "").strip()
        did = str(doc.get("doc_id") or f"ref:{idx_d}")
        ref_total_chars += len(text)
        for m in _LATIN_RE.finditer(text):
            low = m.group(0).lower()
            if len(low) >= 2:
                ref_term_freq[low] += 1
                ref_term_docs[low].add(did)
        mtoks = tokenize_mixed(text, cjk_lexicon)
        ref_total_mix += len(mtoks)
        for tok in mtoks:
            ref_mix_uni[tok] += 1
        for i in range(len(mtoks) - 1):
            u, v = mtoks[i], mtoks[i + 1]
            if u != v:
                ref_dir_cnt[(u, v)] += 1
                ref_dir_docs[(u, v)].add(did)

    # Compile spoken terms + Brezina Log-Likelihood G^2 (spoken target vs written reference)
    terms_out: dict[str, dict[str, Any]] = {}
    for low, dc in term_days.items():
        freq = sum(dc.values())
        rng = len(dc)
        dp = compute_gries_dp(dc, day_sizes)
        if freq < 2:
            continue
        rc = term_regs[low]
        reg_keyness: dict[str, float] = {}
        for reg_name in ("dev", "chat", "other"):
            ft = rc.get(reg_name, 0)
            st_sz = reg_sizes.get(reg_name, 0)
            fr = freq - ft
            sr_sz = total_chars - st_sz
            reg_keyness[reg_name] = compute_percent_diff(ft, st_sz, fr, sr_sz)
        g2_vs_ref = (
            compute_log_likelihood_g2(freq, total_chars, ref_term_freq.get(low, 0), ref_total_chars)
            if ref_total_chars > 0 else 0.0
        )
        canonical = term_surface[low].most_common(1)[0][0]
        terms_out[low] = {
            "canonical": canonical,
            "freq": freq,
            "range_days": rng,
            "dp": dp,
            "registers": dict(rc),
            "keyness_pct_diff": reg_keyness,
            "g2_vs_ref": g2_vs_ref,
            "ref_docs": len(ref_term_docs.get(low, ())),
        }

    # Compile dispersed CJK bigrams + undirected Log-Dice collocations
    cjk_terms_out: dict[str, dict[str, Any]] = {}
    for bi, freq in cjk_uni.items():
        if freq < MIN_FREQ:
            continue
        rng = len(cjk_days[bi])
        if rng < MIN_RANGE_DAYS:
            continue
        dp = compute_gries_dp(cjk_days[bi], day_sizes)
        if dp <= MAX_DP:
            cjk_terms_out[bi] = {"freq": freq, "range_days": rng, "dp": dp}

    collocs_out: dict[str, float] = {}
    for (b1, b2), o11 in cjk_cooc.items():
        if o11 < 2:
            continue
        if len(cjk_days[b1]) < MIN_RANGE_DAYS or len(cjk_days[b2]) < MIN_RANGE_DAYS:
            continue
        ld = compute_log_dice(o11, cjk_uni[b1], cjk_uni[b2])
        if ld >= LOG_DICE_THRESHOLD:
            collocs_out[f"{b1}|{b2}"] = ld

    # Compile Gries (2013) Directional Delta P edges (spoken primary + written reference supplement)
    # Anti-Self-Pollution: spoken edge requires >= MIN_RANGE_DAYS distinct days; ref edge requires >= 2 distinct docs.
    fwd_dp: dict[str, float] = {}   # "L>R" -> dP(R | L)
    bwd_dp: dict[str, float] = {}   # "L<R" -> dP(L | R)
    for (u, v), o11 in dir_pair_cnt.items():
        if o11 < 2 or len(dir_pair_days[(u, v)]) < MIN_RANGE_DAYS:
            continue
        cu = max(o11, mix_uni[u])
        cv = max(o11, mix_uni[v])
        dp_lr = compute_delta_p(o11, cu, cv, max(total_mix_tokens, cu + cv + 1))
        dp_rl = compute_delta_p(o11, cv, cu, max(total_mix_tokens, cu + cv + 1))
        if dp_lr >= DELTA_P_THRESHOLD:
            fwd_dp[f"{u}>{v}"] = dp_lr
        if dp_rl >= DELTA_P_THRESHOLD:
            bwd_dp[f"{u}<{v}"] = dp_rl

    # Reference written directional edges (strictly marked with ref_ prefix / discounted by REF_WEIGHT_MULT at query time)
    ref_fwd_dp: dict[str, float] = {}
    ref_bwd_dp: dict[str, float] = {}
    if ref_total_mix > 0:
        for (u, v), o11 in ref_dir_cnt.items():
            if o11 < 3 or len(ref_dir_docs[(u, v)]) < 2:
                continue
            cu = max(o11, ref_mix_uni[u])
            cv = max(o11, ref_mix_uni[v])
            dp_lr = compute_delta_p(o11, cu, cv, max(ref_total_mix, cu + cv + 1))
            dp_rl = compute_delta_p(o11, cv, cu, max(ref_total_mix, cu + cv + 1))
            if dp_lr >= DELTA_P_THRESHOLD and f"{u}>{v}" not in fwd_dp:
                ref_fwd_dp[f"{u}>{v}"] = dp_lr
            if dp_rl >= DELTA_P_THRESHOLD and f"{u}<{v}" not in bwd_dp:
                ref_bwd_dp[f"{u}<{v}"] = dp_rl

    accent_prof = extract_accent_profile(spoken_rows)

    return {
        "schema": 2,
        "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "records": n_records,
        "total_chars": total_chars,
        "unique_days": len(day_sizes),
        "ref_docs": len(ref_rows),
        "ref_chars": ref_total_chars,
        "register_sizes": dict(reg_sizes),
        "cjk_lexicon": sorted(cjk_lexicon),
        "terms": terms_out,
        "cjk_bigrams": cjk_terms_out,
        "collocations": collocs_out,
        "delta_p_fwd": fwd_dp,
        "delta_p_bwd": bwd_dp,
        "ref_delta_p_fwd": ref_fwd_dp,
        "ref_delta_p_bwd": ref_bwd_dp,
        "accent_profile": accent_prof,
    }


def build_and_save(
    *,
    src: Path | None = None,
    dst: Path | None = None,
    ref_vault: Path | None = None,
    include_ref: bool = True,
) -> dict[str, Any]:
    """Read `~/.blurt/dictation/history.jsonl` + optional read-only `memfw` vault and save atomically."""
    hpath = src or history_path()
    out_path = dst or profile_path()
    records: list[dict[str, Any]] = []
    if hpath.is_file():
        try:
            for line in hpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
        except OSError:
            records = []
    ref_docs = load_memfw_reference_docs(ref_vault) if include_ref else []
    prof = build_profile_from_records(records, reference_docs=ref_docs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(prof, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, out_path)
    global _CACHE_MTIME
    _CACHE_MTIME = -1.0
    return prof


def load_profile(path: Path | None = None, *, auto_build: bool = True) -> dict[str, Any] | None:
    """Load mtime-cached corpus profile (auto-builds once if missing and history exists)."""
    global _CACHE_PATH, _CACHE_MTIME, _CACHE_PROFILE
    p = path or profile_path()
    if not p.is_file():
        if auto_build and path is None and history_path().is_file():
            try:
                return build_and_save(dst=p)
            except OSError:
                return None
        return None
    try:
        st = p.stat()
        if str(p) == _CACHE_PATH and st.st_mtime == _CACHE_MTIME and _CACHE_PROFILE is not None:
            return _CACHE_PROFILE
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("terms"), dict):
            return None
        # Pre-convert cjk_lexicon list to frozenset for O(1) runtime lookup
        doc["_lex_set"] = frozenset(doc.get("cjk_lexicon") or ())
        _CACHE_PATH = str(p)
        _CACHE_MTIME = st.st_mtime
        _CACHE_PROFILE = doc
        return doc
    except (OSError, ValueError):
        return None


def _lookup_term_entry(terms: dict[str, Any], token_low: str) -> tuple[str, dict[str, Any]] | None:
    """Look up a Latin token across its lemma variants (`skill` <-> `skills`), preferring the best dispersed entry."""
    stem = _normalize_latin_stem(token_low)
    cands = []
    for key in dict.fromkeys((token_low, stem, stem + "s")):
        if key in terms:
            info = terms[key]
            freq = int(info.get("freq") or 0)
            rng = int(info.get("range_days") or 0)
            dp = float(info.get("dp") if info.get("dp") is not None else 1.0)
            passes = freq >= MIN_FREQ and rng >= MIN_RANGE_DAYS and dp <= MAX_DP
            cands.append((passes, -dp, freq, key, info))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][3], cands[0][4]


def _extract_edge_cues(text: str, side: str, lex: frozenset[str]) -> list[str]:
    """Extract candidate left or right cue tokens (both PMI/AV lexicon token AND immediate 2-char CJK frame)."""
    s = (text or "").strip()
    if not s:
        return []
    cues: list[str] = []
    mtoks = tokenize_mixed(s, lex)
    if mtoks:
        cues.append(mtoks[-1] if side == "left" else mtoks[0])
    segs = _MIXED_SEG_RE.findall(s)
    if segs:
        edge = segs[-1] if side == "left" else segs[0]
        if edge[0].isascii():
            cues.append(edge.lower())
        elif len(edge) >= 2:
            cues.append(edge[-2:] if side == "left" else edge[:2])
    return list(dict.fromkeys(cues))


def score_candidate(
    candidate: str,
    context_window: str = "",
    *,
    left_context: str = "",
    right_context: str = "",
    primary_text: str = "",
    app: str = "",
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute bounded Corpus Linguistics prior bonus in `[0.0, MAX_CORPUS_BONUS]` for a candidate span.

    Strict invariants:
      - Anti-Self-Pollution (H11): any term with `range_days < MIN_RANGE_DAYS` or `dp > MAX_DP` or
        `freq < MIN_FREQ` contributes strictly `0.0`.
      - Phonetic-Collocational Coupling (H12): if `primary_text` is provided and NOT phonetically
        compatible with `candidate`, directional Delta P contributes strictly `0.0`.
      - Register-Aware: in a known register (`dev`/`chat`), terms skewed to the other register are suppressed.
      - Bounded: final `bonus` is strictly clamped to `[0.0, MAX_CORPUS_BONUS]` (`0.35`).
    """
    zero = {
        "bonus": 0.0,
        "dp": 1.0,
        "range_days": 0,
        "log_dice": None,
        "delta_p": None,
        "register": app_register(app),
        "reason": "",
    }
    cand = (candidate or "").strip()
    if not cand:
        return zero
    # Hard Phonetic-Collocational Coupling Guard (H12): a non-primary candidate that does NOT sound like
    # primary (e.g. primary="需求" vs candidate="issue", primary="内存" vs candidate="NAS") receives strictly 0.0
    # across ALL corpus signals (Gries DP, Directional Delta P, and Log-Dice).
    if primary_text and not phonetically_compatible(primary_text, cand):
        return zero
    prof = profile if isinstance(profile, dict) else load_profile()
    if not prof:
        return zero

    reg = app_register(app)
    terms = prof.get("terms") or {}
    cjk_terms = prof.get("cjk_bigrams") or {}
    collocs = prof.get("collocations") or {}
    fwd_dp = prof.get("delta_p_fwd") or {}
    bwd_dp = prof.get("delta_p_bwd") or {}
    ref_fwd_dp = prof.get("ref_delta_p_fwd") or {}
    ref_bwd_dp = prof.get("ref_delta_p_bwd") or {}
    lex = prof.get("_lex_set")
    if not isinstance(lex, frozenset):
        lex = frozenset(prof.get("cjk_lexicon") or ())

    best_bonus = 0.0
    best_dp = 1.0
    best_rng = 0
    best_ld: float | None = None
    best_delta_p: float | None = None
    reasons: list[str] = []

    # 1. Latin/technical dispersion + register-keyness prior (Brezina Gries DP + Biber Register)
    for tok in _latin_tokens(cand):
        hit = _lookup_term_entry(terms, tok)
        if not hit:
            continue
        matched_key, info = hit
        freq = int(info.get("freq") or 0)
        rng = int(info.get("range_days") or 0)
        dp = float(info.get("dp") if info.get("dp") is not None else 1.0)
        if freq < MIN_FREQ or rng < MIN_RANGE_DAYS or dp > MAX_DP:
            continue
        regs = info.get("registers") or {}
        keyness = (info.get("keyness_pct_diff") or {}).get(reg, 0.0)
        reg_hits = int(regs.get(reg) or 0)
        if reg in ("dev", "chat") and freq >= 5 and (reg_hits == 0 or (freq >= 10 and reg_hits <= 1 and keyness <= -60.0)):
            continue
        disp_factor = max(0.0, 1.0 - dp)
        freq_factor = min(1.0, math.log1p(freq) / math.log1p(40))
        reg_mult = 1.15 if (reg in ("dev", "chat") and keyness >= 50.0) else 1.0
        raw_bonus = MAX_CORPUS_BONUS * (0.45 * disp_factor + 0.55 * freq_factor) * reg_mult
        b = round(min(MAX_CORPUS_BONUS, max(0.0, raw_bonus)), 4)
        if b > best_bonus:
            best_bonus = b
            best_dp = dp
            best_rng = rng
            reasons = [f"corpus {matched_key}(DP={dp:.2f},d={rng})"]

    # 2. Gries (2013) Directional Delta P (Code-Switching MLF + Chinese-Chinese)
    if left_context or right_context:
        cand_toks = tokenize_mixed(cand, lex)
        # Also include normalized plural/singular lemma for Latin candidate tokens
        cand_keys: list[str] = []
        for t in cand_toks:
            cand_keys.append(t)
            if t[0].isascii():
                st = _normalize_latin_stem(t)
                for v in (st, st + "s"):
                    if v not in cand_keys:
                        cand_keys.append(v)
        # Also include raw 2-char edge chunks for short CJK candidates
        if not cand_keys and len(_CJK_RE.findall(cand)) >= 2:
            cand_keys = _cjk_bigrams(cand)[:2]

        left_cues = _extract_edge_cues(left_context, "left", lex)
        right_cues = _extract_edge_cues(right_context, "right", lex)

        best_dir_val = 0.0
        best_dir_label = ""
        best_dir_mult = 1.0

        for ck in cand_keys:
            for lc in left_cues:
                k = f"{lc}>{ck}"
                if k in fwd_dp and fwd_dp[k] > best_dir_val:
                    best_dir_val = float(fwd_dp[k])
                    best_dir_label = f"dP({lc}->{ck})={best_dir_val:.2f}"
                    best_dir_mult = 1.0
                elif k in ref_fwd_dp and ref_fwd_dp[k] * REF_WEIGHT_MULT > best_dir_val:
                    best_dir_val = float(ref_fwd_dp[k])
                    best_dir_label = f"ref-dP({lc}->{ck})={best_dir_val:.2f}"
                    best_dir_mult = REF_WEIGHT_MULT
            for rc in right_cues:
                k = f"{ck}<{rc}"
                if k in bwd_dp and bwd_dp[k] > best_dir_val:
                    best_dir_val = float(bwd_dp[k])
                    best_dir_label = f"dP({ck}<-{rc})={best_dir_val:.2f}"
                    best_dir_mult = 1.0
                elif k in ref_bwd_dp and ref_bwd_dp[k] * REF_WEIGHT_MULT > best_dir_val:
                    best_dir_val = float(ref_bwd_dp[k])
                    best_dir_label = f"ref-dP({ck}<-{rc})={best_dir_val:.2f}"
                    best_dir_mult = REF_WEIGHT_MULT

        if best_dir_val >= DELTA_P_THRESHOLD:
            # Map directional Delta P [0.25, 1.0] -> [0.18, MAX_CORPUS_BONUS] * source multiplier
            frac = min(1.0, max(0.0, (best_dir_val - DELTA_P_THRESHOLD) / (1.0 - DELTA_P_THRESHOLD)))
            dp_bonus = round(min(MAX_CORPUS_BONUS, (0.18 + (MAX_CORPUS_BONUS - 0.18) * frac) * best_dir_mult), 4)
            best_delta_p = round(best_dir_val, 3)
            if dp_bonus > best_bonus:
                best_bonus = dp_bonus
                reasons = [best_dir_label]
            elif best_dir_label and best_dir_label not in reasons:
                reasons.append(best_dir_label)

    # 3. CJK KWIC Collocation Log-Dice prior (Sinclair 1991 + Brezina 2018 Ch. 3)
    ctx_all = context_window or f"{left_context} {right_context}".strip()
    cand_bis = _cjk_bigrams(cand)
    ctx_bis = set(_cjk_bigrams(ctx_all)) - set(cand_bis)
    if cand_bis and ctx_bis:
        max_ld = 0.0
        best_pair = ""
        for cb in cand_bis:
            for xb in ctx_bis:
                key = f"{cb}|{xb}" if cb <= xb else f"{xb}|{cb}"
                ld = float(collocs.get(key) or 0.0)
                if ld > max_ld:
                    max_ld = ld
                    best_pair = key
        if max_ld >= LOG_DICE_THRESHOLD:
            frac = min(1.0, max(0.0, (max_ld - LOG_DICE_THRESHOLD) / (14.0 - LOG_DICE_THRESHOLD)))
            ld_bonus = round(min(MAX_CORPUS_BONUS, 0.15 + (MAX_CORPUS_BONUS - 0.15) * frac), 4)
            best_ld = round(max_ld, 2)
            if ld_bonus > best_bonus:
                best_bonus = ld_bonus
                for cb in cand_bis:
                    if cb in cjk_terms:
                        best_dp = min(best_dp, float(cjk_terms[cb]["dp"]))
                        best_rng = max(best_rng, int(cjk_terms[cb]["range_days"]))
                reasons = [f"Log-Dice({best_pair})={best_ld:.1f}"]

    return {
        "bonus": round(min(MAX_CORPUS_BONUS, max(0.0, best_bonus)), 4),
        "dp": round(best_dp, 4),
        "range_days": best_rng,
        "log_dice": best_ld,
        "delta_p": best_delta_p,
        "register": reg,
        "reason": "; ".join(reasons),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or query Blurt Chinese + Code-Switching corpus profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--history", type=Path, default=None)
    b.add_argument("--ref-vault", type=Path, default=None)
    b.add_argument("--no-ref", action="store_true")
    b.add_argument("--out", type=Path, default=None)
    q = sub.add_parser("query")
    q.add_argument("candidate")
    q.add_argument("--left", default="")
    q.add_argument("--right", default="")
    q.add_argument("--primary", default="")
    q.add_argument("--app", default="")
    args = ap.parse_args()
    if args.cmd == "build":
        prof = build_and_save(src=args.history, dst=args.out, ref_vault=args.ref_vault, include_ref=not args.no_ref)
        print(json.dumps({
            "ok": True,
            "schema": prof["schema"],
            "path": str(args.out or profile_path()),
            "records": prof["records"],
            "unique_days": prof["unique_days"],
            "ref_docs": prof["ref_docs"],
            "cjk_lexicon": len(prof["cjk_lexicon"]),
            "terms": len(prof["terms"]),
            "collocations": len(prof["collocations"]),
            "delta_p_fwd": len(prof["delta_p_fwd"]),
            "delta_p_bwd": len(prof["delta_p_bwd"]),
            "ref_delta_p_fwd": len(prof["ref_delta_p_fwd"]),
            "ref_delta_p_bwd": len(prof["ref_delta_p_bwd"]),
        }, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(
            score_candidate(
                args.candidate,
                left_context=args.left,
                right_context=args.right,
                primary_text=args.primary,
                app=args.app,
            ),
            ensure_ascii=False,
            indent=2,
        ))


if __name__ == "__main__":
    main()
