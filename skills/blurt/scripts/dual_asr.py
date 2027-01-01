# /// script
# requires-python = ">=3.10"
# ///
"""Dual-ASR similarity check and diff arbitration (stdlib only, < 2 ms).

Compares a primary speech transcript against a secondary recognizer's transcript of the same audio:
  1. Health gate: rejects empty, hallucinated (Whisper silence/subtitle outros), repetition-looped,
     wrong-script, or severely mismatched secondary transcripts before they can pollute cloud polish
     or polish.py's guard allow-list.
  2. Similarity & diff extraction: aligns the two transcripts at speech-unit level (CJK characters +
     alphanumeric words), computes a digit-normalized similarity score, and extracts divergent spans
     with deterministic hints for vocabulary matches and spoken-number vs compact-digit equivalents
     (e.g. "RK 三五八八" vs "RK3588", "N 一百五" vs "N150").
  3. Prompt formatting: emits a concise hint for polish_cloud.py so the LLM preserves agreed words
     and focuses arbitration on the exact spans where the two recognizers diverged.
"""
from __future__ import annotations

import difflib
import re
from typing import Any, Iterable

try:
    import corpus_prior as _corpus_prior
except ImportError:
    _corpus_prior = None

TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9]+(?:[-._/][A-Za-z0-9]+)*")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
ZH_NUM_RE = re.compile(r"[零〇一二两三四五六七八九十百千万点]+")

FILLERS = frozenset({"嗯", "呃", "啊", "哦", "唉", "哎", "um", "uh", "er", "ah", "hmm"})
# Spoken discourse markers frequently omitted by one recognizer in one-sided deletions
DISCOURSE_FILLERS = ("就是说", "那个", "这个", "就是", "然后", "反正")
# Structural particles that mark phrase boundaries (do not expand CJK diff context across them)
_CJK_BOUNDARY = frozenset("的了是在和也就不都把被给跟对到比从向于着过吗呢吧啊嘛呀哇")

# Known Whisper silence/outro subtitle hallucinations (lowercased for matching).
HALLUCINATION_PHRASES = (
    "请不吝点赞",
    "订阅转发",
    "打赏支持",
    "字幕由",
    "字幕提供",
    "感谢观看",
    "谢谢收看",
    "优优独播剧场",
    "中文字幕",
    "amara.org",
    "subtitles by",
    "mbc 뉴스",
    "ご視聴ありがとう",
)

_ZH_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}

MAX_DIFFS = 8

# Static Weighted ROVER / Nitzan-Paroush Voting Table (single source of truth imported by Z3 verifier).
# Axioms proved UNSAT in verify/verify_dictation_bounds.py:
#   A1: w_loc2 + w_loc3 < w_pri + margin on CJK (two weaker local models cannot gang up on CJK primary)
#   A2: w_loc2 + w_loc3 + w_corpus_max >= w_pri + margin on CJK (2 local + corpus evidence can flip)
#   A3: w_loc2 + w_cloud >= w_pri + margin on CJK (local + true cloud can flip)
#   A4: w_loc2 + w_loc3 >= w_pri + margin on Latin (2 local recognizers can rescue English/tech terms)
#   A5: w_loc2 + w_vocab >= w_pri + margin on CJK & Latin (explicit user vocab wins)
#   A6: single local recognizer alone can NEVER flip primary on CJK or Latin
#   A7: single local recognizer + corpus prior alone can NEVER blindly flip primary on CJK or Latin
VOTE_WEIGHTS: dict[str, dict[str, float]] = {
    "cjk": {"primary": 1.00, "local2": 0.45, "local3": 0.40, "cloud": 0.85},
    "latin": {"primary": 0.80, "local2": 0.45, "local3": 0.55, "cloud": 0.90},
}
PRIOR_WEIGHTS: dict[str, float] = {
    "vocab": 1.50,
    "corpus_max": 0.35,
    "compact_digit": 0.45,
}
VOTE_MARGIN: float = 0.15
STTR_CHUNK_SIZE: int = 24


def tokenize(text: str) -> list[str]:
    """Split text into speech units: single CJK characters and alphanumeric/identifier tokens."""
    return TOKEN_RE.findall(text or "")


def _join_tokens(tokens: list[str]) -> str:
    """Re-join speech tokens naturally (spaces between adjacent Latin/digit tokens, none around CJK)."""
    if not tokens:
        return ""
    out = [tokens[0]]
    for tok in tokens[1:]:
        prev = out[-1]
        if not CJK_RE.match(prev[-1]) and not CJK_RE.match(tok[0]):
            out.append(" ")
        out.append(tok)
    return "".join(out)


def _zh_num_to_arabic(s: str) -> str | None:
    """Convert a spoken Chinese number phrase to Arabic digits.

    Handles both digit-by-digit ("三五八八" -> "3588") and place-value ("一百五" -> "150",
    "二十七" -> "27", "三点五" -> "3.5"). Returns None if not convertible.
    """
    if not s:
        return None
    if "点" in s:
        parts = s.split("点")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return None
        left = _zh_num_to_arabic(parts[0])
        right = "".join(str(_ZH_DIGIT[c]) for c in parts[1] if c in _ZH_DIGIT)
        if left is None or len(right) != len(parts[1]):
            return None
        return f"{left}.{right}"
    # Pure digit-by-digit string (e.g. "三五八八", "零九")
    if all(c in _ZH_DIGIT for c in s):
        return "".join(str(_ZH_DIGIT[c]) for c in s)
    # Place-value number (e.g. "十", "二十七", "一百", "一百五", "两千零五")
    total = 0
    section = 0
    num = 0
    last_unit = 0
    saw_digit = False
    for ch in s:
        if ch in _ZH_DIGIT:
            num = _ZH_DIGIT[ch]
            saw_digit = True
        elif ch in _ZH_UNIT:
            unit = _ZH_UNIT[ch]
            if unit == 10000:
                section = (section + num) * unit
                total += section
                section = 0
            else:
                if not saw_digit and unit == 10:
                    num = 1
                elif not saw_digit:
                    return None
                section += num * unit
            num = 0
            saw_digit = False
            last_unit = unit
        else:
            return None
    if saw_digit:
        # Colloquial shorthand: "一百五" -> 150, "两千五" -> 2500 (when no trailing zero before last digit)
        if last_unit >= 100 and not s.endswith("零" + s[-1]) and not s.endswith("〇" + s[-1]):
            section += num * (last_unit // 10)
        else:
            section += num
    val = total + section
    return str(val)


def _normalize_spoken_numbers(text: str) -> str:
    """Replace spoken Chinese number runs with Arabic digits (for similarity & compact-digit matching)."""
    def repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        # Don't turn standalone single-char "一" (often "一下", "一个") unless next to ASCII/digit
        if len(raw) == 1 and raw in ("一", "二", "两", "万"):
            start, end = m.span()
            left_ascii = start > 0 and text[start - 1].isascii() and text[start - 1].isalnum()
            right_ascii = end < len(text) and text[end].isascii() and text[end].isalnum()
            if not (left_ascii or right_ascii):
                return raw
        conv = _zh_num_to_arabic(raw)
        return conv if conv is not None else raw

    return ZH_NUM_RE.sub(repl, text)


def _compact_key(text: str) -> str:
    """Lowercased, whitespace-stripped, spoken-digit-normalized key for equivalence checks."""
    norm = _normalize_spoken_numbers(text)
    return re.sub(r"[\s\-._/]+", "", norm).lower()


def _has_arabic_digit(text: str) -> bool:
    return any("0" <= c <= "9" for c in text)


def _has_zh_digit(text: str) -> bool:
    return any(c in _ZH_DIGIT or c in _ZH_UNIT for c in text)


_STUTTER_EXEMPT_CJK = frozenset("哈嘿呵嗯啊哦哎唉额呃唔呜嘿嘿")


def _sttr(tokens: list[str], chunk_size: int = STTR_CHUNK_SIZE) -> float:
    """Standardized Type-Token Ratio (Brezina 2018 Ch. 2): mean TTR over fixed-size chunks.

    Unlike raw TTR (which decays monotonically with transcript length N), STTR is length-invariant
    so long 40s dictations are never falsely flagged as repetition loops.
    """
    n = len(tokens)
    if n == 0:
        return 1.0
    if n < chunk_size:
        return len(set(tokens)) / n
    n_chunks = n // chunk_size
    total = 0.0
    for c in range(n_chunks):
        seg = tokens[c * chunk_size : (c + 1) * chunk_size]
        total += len(set(seg)) / chunk_size
    return total / n_chunks


def _has_repetition_loop(tokens: list[str], baseline: list[str]) -> bool:
    """Detect Whisper decode loops (an n-gram repeated >= 4x consecutively, 3x single-CJK stutter, or collapsed STTR)."""
    n = len(tokens)
    if n < 6:
        return False
    # Single-CJK-character 3+ stutter (e.g. Whisper "经常常常常") that wasn't spoken in primary
    for i in range(0, n - 2):
        tok = tokens[i]
        if len(tok) == 1 and CJK_RE.match(tok) and tok not in _STUTTER_EXEMPT_CJK:
            if tokens[i + 1] == tok and tokens[i + 2] == tok:
                if _max_consecutive_repeats(baseline, [tok]) < 3:
                    return True
    if n < 8:
        return False
    for size in range(2, min(9, n // 4 + 1)):
        for i in range(0, n - size * 4 + 1):
            gram = tokens[i : i + size]
            reps = 1
            j = i + size
            while j + size <= n and tokens[j : j + size] == gram:
                reps += 1
                j += size
            if reps >= 4:
                # Only reject if primary didn't genuinely repeat the same phrase >= 3 times
                if _max_consecutive_repeats(baseline, gram) < 3:
                    return True
    if n >= STTR_CHUNK_SIZE:
        sec_sttr = _sttr(tokens, STTR_CHUNK_SIZE)
        pri_sttr = _sttr(baseline, STTR_CHUNK_SIZE)
        if sec_sttr < 0.25 and pri_sttr >= 0.45:
            return True
    return False


def _max_consecutive_repeats(tokens: list[str], gram: list[str]) -> int:
    size = len(gram)
    best = 0
    i = 0
    n = len(tokens)
    while i + size <= n:
        if tokens[i : i + size] == gram:
            reps = 1
            j = i + size
            while j + size <= n and tokens[j : j + size] == gram:
                reps += 1
                j += size
            best = max(best, reps)
            i = j
        else:
            i += 1
    return best


def _extract_vocab_terms(vocab: Iterable[str | dict] | None) -> list[str]:
    if not vocab:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in vocab:
        term = item.get("term") if isinstance(item, dict) else item
        if not isinstance(term, str):
            continue
        t = term.strip()
        if len(t) < 2:
            continue
        low = t.lower()
        if low not in seen:
            seen.add(low)
            out.append(t)
    return out


def _speech_char_len(text: str) -> int:
    return len("".join(tokenize(text)))


def check_health(primary: str, secondary: str) -> tuple[bool, str | None]:
    """Validate secondary transcript before aligning or injecting into polish."""
    pri_tokens = tokenize(primary)
    sec_tokens = tokenize(secondary)
    if not sec_tokens:
        return False, "empty"
    if not pri_tokens:
        return False, "primary_empty"

    pri_low = (primary or "").lower()
    sec_low = (secondary or "").lower()
    for phrase in HALLUCINATION_PHRASES:
        if phrase in sec_low and phrase not in pri_low:
            return False, "hallucination"

    pri_norm = [t.lower() for t in pri_tokens]
    sec_norm = [t.lower() for t in sec_tokens]
    if _has_repetition_loop(sec_norm, pri_norm):
        return False, "repetition_loop"

    # Script mismatch: predominantly CJK primary vs zero-CJK secondary (e.g. Whisper English translation)
    pri_cjk = sum(1 for t in pri_tokens if CJK_RE.match(t))
    sec_cjk = sum(1 for t in sec_tokens if CJK_RE.match(t))
    if pri_cjk >= 8 and pri_cjk / len(pri_tokens) >= 0.6 and sec_cjk == 0:
        return False, "script_mismatch"

    # Length mismatch on speech characters (immune to "三五八八" vs "3588" token count collapse)
    pri_chars = _speech_char_len(primary)
    sec_chars = _speech_char_len(secondary)
    if pri_chars >= 10:
        ratio = sec_chars / pri_chars
        if ratio < 0.40 or ratio > 2.30:
            return False, "length_mismatch"

    return True, None


def _similarity(primary: str, secondary: str) -> float:
    """Compute speech similarity (0.0-1.0) on spoken-digit-normalized units."""
    p_toks = [t.lower() for t in tokenize(_normalize_spoken_numbers(primary))]
    s_toks = [t.lower() for t in tokenize(_normalize_spoken_numbers(secondary))]
    if not p_toks or not s_toks:
        return 0.0
    # Split mixed alphanumeric runs like "rk3588" into chars only if comparing across collapsed spaces
    tok_ratio = difflib.SequenceMatcher(None, p_toks, s_toks, autojunk=False).ratio()
    p_chars = re.sub(r"[\s\-._/]+", "", "".join(p_toks))
    s_chars = re.sub(r"[\s\-._/]+", "", "".join(s_toks))
    char_ratio = difflib.SequenceMatcher(None, p_chars, s_chars, autojunk=False).ratio()
    return round(max(tok_ratio, char_ratio), 3)


def _vocab_hit_in_context(
    tokens: list[str], start: int, end: int, terms: list[str]
) -> tuple[str, int, int] | None:
    """Find the longest vocab term overlapping tokens[start:end], returning (term, tok_start, tok_end)."""
    if not terms or start >= end:
        return None
    win_start = max(0, start - 4)
    win_end = min(len(tokens), end + 4)
    # Build window string and char -> token-index mapping
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for idx in range(win_start, win_end):
        tok = tokens[idx]
        if parts and not CJK_RE.match(parts[-1][-1]) and not CJK_RE.match(tok[0]):
            parts.append(" ")
            pos += 1
        s0 = pos
        parts.append(tok)
        pos += len(tok)
        spans.append((s0, pos))
    win_str = "".join(parts)
    diff_c0 = spans[start - win_start][0]
    diff_c1 = spans[end - 1 - win_start][1]

    low = win_str.lower()
    best: tuple[str, int, int] | None = None
    for term in terms:
        t_low = term.lower()
        t_compact = re.sub(r"[\s\-._/]+", "", t_low)
        if not t_compact:
            continue
        # Search occurrences of term in window (direct or space-collapsed)
        matches: list[tuple[int, int]] = []
        if CJK_RE.search(term):
            idx = -1
            while (idx := low.find(t_low, idx + 1)) >= 0:
                matches.append((idx, idx + len(t_low)))
        else:
            pat = rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])"
            for m in re.finditer(pat, low):
                matches.append((m.start(), m.end()))
            if not matches and len(t_compact) >= 3:
                # Try matching compactly across adjacent diff tokens (e.g. "i shot" vs "iShot")
                diff_str = win_str[diff_c0:diff_c1]
                if re.sub(r"[\s\-._/]+", "", diff_str.lower()) == t_compact:
                    matches.append((diff_c0, diff_c1))
        for m0, m1 in matches:
            if m1 <= diff_c0 or m0 >= diff_c1:
                continue  # does not overlap the divergent span
            # Map char bounds back to token bounds
            ts = win_start
            te = win_end
            for k, (c0, c1) in enumerate(spans):
                if c1 > m0:
                    ts = win_start + k
                    break
            for k in range(len(spans) - 1, -1, -1):
                c0, c1 = spans[k]
                if c0 < m1:
                    te = win_start + k + 1
                    break
            if best is None or len(term) > len(best[0]):
                best = (term, ts, te)
    return best


def _is_pure_filler_span(tokens: list[str]) -> bool:
    """True when a one-sided deleted/inserted span consists solely of spoken fillers or discourse markers."""
    if not tokens:
        return True
    s = "".join(t.lower() for t in tokens)
    # Greedily strip known fillers and discourse markers
    i = 0
    n = len(s)
    pieces = sorted(list(DISCOURSE_FILLERS) + list(FILLERS), key=len, reverse=True)
    while i < n:
        matched = False
        for p in pieces:
            if s.startswith(p, i):
                i += len(p)
                matched = True
                break
        if not matched:
            return False
    return True


def _strip_edge_fillers(text: str) -> str:
    """Strip leading/trailing spoken fillers/discourse markers for sub-span compact-digit comparison."""
    s = text.strip()
    pieces = sorted(list(DISCOURSE_FILLERS) + list(FILLERS), key=len, reverse=True)
    changed = True
    while changed and s:
        changed = False
        for p in pieces:
            if s.startswith(p):
                s = s[len(p):].strip()
                changed = True
            if s.endswith(p):
                s = s[:-len(p)].strip()
                changed = True
    return s


def _compact_digit_preference(p_str: str, s_str: str) -> tuple[str, str] | None:
    """Detect spoken Chinese digits vs compact Arabic digits, even with adjacent fillers ("那个三五八八" vs "3588")."""
    for p_cand, s_cand in ((p_str, s_str), (_strip_edge_fillers(p_str), _strip_edge_fillers(s_str))):
        if not p_cand or not s_cand:
            continue
        p_key = _compact_key(p_cand)
        s_key = _compact_key(s_cand)
        if p_key and p_key == s_key:
            if _has_arabic_digit(s_cand) and not _has_arabic_digit(p_cand) and _has_zh_digit(p_cand):
                return "secondary", "compact digits"
            if _has_arabic_digit(p_cand) and not _has_arabic_digit(s_cand) and _has_zh_digit(s_cand):
                return "primary", "compact digits"
    return None


def _extract_diffs(pri_tokens: list[str], sec_tokens: list[str], terms: list[str]) -> list[dict]:
    pri_norm = [t.lower() for t in pri_tokens]
    sec_norm = [t.lower() for t in sec_tokens]
    sm = difflib.SequenceMatcher(None, pri_norm, sec_norm, autojunk=False)
    diffs: list[dict] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        p_slice = pri_tokens[i1:i2]
        s_slice = sec_tokens[j1:j2]
        # Skip one-sided pure filler / discourse-marker insertions or deletions
        if (not p_slice and _is_pure_filler_span(s_slice)) or (not s_slice and _is_pure_filler_span(p_slice)):
            continue

        p_hit_info = _vocab_hit_in_context(pri_tokens, i1, i2, terms)
        s_hit_info = _vocab_hit_in_context(sec_tokens, j1, j2, terms)

        # Expand both sides symmetrically when a vocab hit extends into shared prefix/suffix tokens
        ei1, ei2, ej1, ej2 = i1, i2, j1, j2
        if p_hit_info and not s_hit_info:
            pre = max(0, i1 - p_hit_info[1])
            post = max(0, p_hit_info[2] - i2)
            ei1, ei2 = i1 - pre, i2 + post
            ej1, ej2 = max(0, j1 - pre), min(len(sec_tokens), j2 + post)
        elif s_hit_info and not p_hit_info:
            pre = max(0, j1 - s_hit_info[1])
            post = max(0, s_hit_info[2] - j2)
            ej1, ej2 = j1 - pre, j2 + post
            ei1, ei2 = max(0, i1 - pre), min(len(pri_tokens), i2 + post)
        elif (
            tag == "replace"
            and 1 <= len(p_slice) <= 3
            and 1 <= len(s_slice) <= 3
            and all(CJK_RE.match(t) for t in p_slice)
            and all(CJK_RE.match(t) for t in s_slice)
        ):
            # Short CJK homophone replacement: pull 1 shared non-boundary CJK char on left/right so compound words
            # stay visible (e.g. "无油" vs "路由" -> "软无油" vs "软路由")
            if (
                i1 > 0
                and j1 > 0
                and pri_tokens[i1 - 1] == sec_tokens[j1 - 1]
                and CJK_RE.match(pri_tokens[i1 - 1])
                and pri_tokens[i1 - 1] not in _CJK_BOUNDARY
            ):
                ei1 -= 1
                ej1 -= 1
            if (
                i2 < len(pri_tokens)
                and j2 < len(sec_tokens)
                and pri_tokens[i2] == sec_tokens[j2]
                and CJK_RE.match(pri_tokens[i2])
                and pri_tokens[i2] not in _CJK_BOUNDARY
            ):
                ei2 += 1
                ej2 += 1

        p_str = _join_tokens(pri_tokens[ei1:ei2])
        s_str = _join_tokens(sec_tokens[ej1:ej2])
        if p_str.lower() == s_str.lower():
            continue

        prefer: str | None = None
        reason: str | None = None

        p_hit = p_hit_info[0] if p_hit_info else None
        s_hit = s_hit_info[0] if s_hit_info else None
        if p_hit and not s_hit:
            prefer, reason = "primary", f"matches Words: {p_hit}"
        elif s_hit and not p_hit:
            prefer, reason = "secondary", f"matches Words: {s_hit}"
        elif p_str and s_str:
            if hit := _compact_digit_preference(p_str, s_str):
                prefer, reason = hit

        item: dict[str, str | None] = {"primary": p_str, "secondary": s_str}
        if prefer:
            item["prefer"] = prefer
            item["reason"] = reason
        diffs.append(item)
        if len(diffs) >= MAX_DIFFS:
            break
    return diffs


def _validate_candidate(pri: str, pri_tokens: list[str], cand: str) -> tuple[bool, str | None, float]:
    """Run health gate + similarity floor for one secondary/tertiary candidate against primary."""
    ok, reason = check_health(pri, cand)
    if not ok:
        return False, reason, 0.0
    sim = _similarity(pri, cand)
    floor = 0.25 if len(pri_tokens) >= 8 else 0.15
    if sim < floor:
        return False, "low_similarity", sim
    return True, None, sim


def _map_primary_span(opcodes: list[tuple[str, int, int, int, int]], a: int, b: int) -> tuple[int, int]:
    """Project primary token span [a, b) onto the aligned target token range [j1, j2)."""
    fallback_j = 0
    j_start: int | None = None
    j_end: int | None = None
    for tag, i1, i2, j1, j2 in opcodes:
        if i2 <= a:
            fallback_j = j2
            continue
        if i1 >= b:
            if a == b and i1 == a and tag == "insert":
                j_start = j1 if j_start is None else min(j_start, j1)
                j_end = j2 if j_end is None else max(j_end, j2)
            break
        if tag == "equal":
            lo = j1 + max(0, a - i1)
            hi = j1 + min(i2, b) - i1
        else:
            lo, hi = j1, j2
        if j_start is None or lo < j_start:
            j_start = lo
        if j_end is None or hi > j_end:
            j_end = hi
    if j_start is None:
        return fallback_j, fallback_j
    if j_end is None:
        j_end = j_start
    return j_start, max(j_start, j_end)


def _vote_key(text: str) -> str:
    """Case-insensitive, separator-insensitive key for majority vote (treats 'Super Agent' == 'SuperAgent')."""
    return re.sub(r"[\s\-._/]+", "", (text or "").lower())


def _is_pure_cjk_span(text: str) -> bool:
    """True when `text` has >= 1 speech token and every token is a CJK character (no Latin/digits)."""
    toks = tokenize(text)
    return bool(toks) and all(CJK_RE.match(t) for t in toks)


def _span_class(p_str: str, s_str: str, t_str: str) -> str:
    """Classify a divergent span as `cjk` (all non-empty readings pure CJK) or `latin` (contains Latin/digit)."""
    non_empty = [x for x in (p_str, s_str, t_str) if x]
    if non_empty and all(_is_pure_cjk_span(x) for x in non_empty):
        return "cjk"
    return "latin"


def static_vote(
    p_str: str,
    s_str: str,
    t_str: str,
    *,
    third_source: str = "cloud",
    vocab_hit_roles: dict[str, str] | None = None,
    corpus_bonuses: dict[str, tuple[float, str]] | None = None,
    compact_digit_role: str | None = None,
    terms: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic Z3-verified Static Weighted ROVER vote across 3 recognizers.

    Aggregates recognizer log-odds weights by normalized equivalence class (`_vote_key`) plus
    bounded lexical/corpus/digit priors (`PRIOR_WEIGHTS`), and emits a non-primary `prefer`
    ONLY when `Score(best) - Score(primary) >= VOTE_MARGIN`.
    """
    sc = _span_class(p_str, s_str, t_str)
    w_tbl = VOTE_WEIGHTS[sc]
    t_weight_key = "local3" if third_source == "local" else "cloud"
    role_weights = {
        "primary": w_tbl["primary"] if p_str else 0.0,
        "secondary": w_tbl["local2"] if s_str else 0.0,
        "tertiary": w_tbl[t_weight_key] if t_str else 0.0,
    }
    role_texts = {"primary": p_str, "secondary": s_str, "tertiary": t_str}
    vhits = vocab_hit_roles or {}
    cbonus = corpus_bonuses or {}
    term_list = terms or []

    # Group non-empty variants by normalized equivalence key
    buckets: dict[str, dict[str, Any]] = {}
    for role in ("primary", "secondary", "tertiary"):
        txt = role_texts[role]
        key = _vote_key(txt)
        if not key:
            continue
        b = buckets.get(key)
        if b is None:
            b = {
                "roles": [],
                "texts": [],
                "score": 0.0,
                "vocab_term": None,
                "corpus_bonus": 0.0,
                "corpus_reason": "",
                "compact_digit": False,
            }
            buckets[key] = b
        b["roles"].append(role)
        b["texts"].append(txt)
        b["score"] += role_weights[role]
        if role in vhits and not b["vocab_term"]:
            b["vocab_term"] = vhits[role]
        if role in cbonus:
            cb_val, cb_why = cbonus[role]
            cb_clamped = min(PRIOR_WEIGHTS["corpus_max"], max(0.0, float(cb_val or 0.0)))
            if cb_clamped > b["corpus_bonus"]:
                b["corpus_bonus"] = cb_clamped
                b["corpus_reason"] = cb_why
        if compact_digit_role == role:
            b["compact_digit"] = True

    if not buckets:
        return {"prefer": None, "prefer_text": None, "reason": None, "span_class": sc, "scores": {}}

    # Add deterministic priors once per equivalence class
    for b in buckets.values():
        if b["vocab_term"]:
            b["score"] += PRIOR_WEIGHTS["vocab"]
        b["score"] += b["corpus_bonus"]
        if b["compact_digit"]:
            b["score"] += PRIOR_WEIGHTS["compact_digit"]
        b["score"] = round(b["score"], 4)
        # Pick cleanest surface spelling among agreeing recognizers
        best_txt = b["texts"][0]
        for cand_txt in b["texts"][1:]:
            best_txt = _pick_cleaner(best_txt, cand_txt, term_list)
        b["surface"] = best_txt

    pk = _vote_key(p_str)
    pri_score = buckets[pk]["score"] if pk in buckets else 0.0
    ranked = sorted(buckets.items(), key=lambda kv: (-kv[1]["score"], 0 if kv[0] == pk else 1))
    top_key, top_b = ranked[0]
    runner_score = ranked[1][1]["score"] if len(ranked) > 1 else 0.0
    scores_summary = {b["surface"]: b["score"] for _, b in ranked}

    # Case 1: Primary's bucket wins (by agreement, vocab, or highest score when 2/3 agree with primary)
    if top_key == pk:
        if len(top_b["roles"]) >= 2:
            if len(top_b["roles"]) == 3:
                reason = "3/3 agree (compact spelling)"
            elif top_b["vocab_term"]:
                reason = f"matches Words: {top_b['vocab_term']}"
            else:
                reason = "2/3 recognizers agree"
            winner_role = next((r for r in top_b["roles"] if role_texts[r] == top_b["surface"]), "primary")
            return {
                "prefer": winner_role,
                "prefer_text": top_b["surface"],
                "reason": reason,
                "span_class": sc,
                "scores": scores_summary,
            }
        if top_b["vocab_term"] and top_b["score"] - runner_score >= VOTE_MARGIN:
            return {
                "prefer": "primary",
                "prefer_text": top_b["surface"],
                "reason": f"matches Words: {top_b['vocab_term']}",
                "span_class": sc,
                "scores": scores_summary,
            }
        return {"prefer": None, "prefer_text": None, "reason": None, "span_class": sc, "scores": scores_summary}

    # Case 2: Non-primary candidate leads — require strict hysteresis margin >= VOTE_MARGIN over primary
    if top_b["score"] - pri_score >= VOTE_MARGIN:
        parts: list[str] = []
        if top_b["vocab_term"]:
            parts.append(f"matches Words: {top_b['vocab_term']}")
        elif len(top_b["roles"]) >= 2:
            parts.append("2/3 recognizers agree")
        if top_b["compact_digit"]:
            parts.append("compact digits")
        if top_b["corpus_reason"]:
            parts.append(top_b["corpus_reason"])
        reason = "; ".join(parts) if parts else f"weighted {top_b['score']:.2f} vs {pri_score:.2f}"
        winner_role = next((r for r in top_b["roles"] if role_texts[r] == top_b["surface"]), top_b["roles"][0])
        return {
            "prefer": winner_role,
            "prefer_text": top_b["surface"],
            "reason": reason,
            "span_class": sc,
            "scores": scores_summary,
        }

    return {"prefer": None, "prefer_text": None, "reason": None, "span_class": sc, "scores": scores_summary}


def _pick_cleaner(a: str, b: str, terms: list[str]) -> str:
    """Between two equivalent majority-agreeing variants, pick the cleaner spelling (vocab hit, then compact)."""
    a_hit = _vocab_hit_in_context(tokenize(a), 0, len(tokenize(a)), terms) if a else None
    b_hit = _vocab_hit_in_context(tokenize(b), 0, len(tokenize(b)), terms) if b else None
    if a_hit and not b_hit:
        return a_hit[0] if _vote_key(a_hit[0]) == _vote_key(a) else a
    if b_hit and not a_hit:
        return b_hit[0] if _vote_key(b_hit[0]) == _vote_key(b) else b
    # Prefer compact Arabic digits over spoken Chinese digits
    if _has_arabic_digit(b) and not _has_arabic_digit(a):
        return b
    if _has_arabic_digit(a) and not _has_arabic_digit(b):
        return a
    # Prefer compact identifier without internal spaces ("ORCA" over "O R C A", "MEMFW" over "M E M F W")
    if " " in a and " " not in b:
        return b
    if " " in b and " " not in a:
        return a
    return a


def _extract_tri_diffs(
    pri_tokens: list[str],
    sec_tokens: list[str],
    ter_tokens: list[str],
    terms: list[str],
    *,
    third_source: str = "cloud",
    app: str = "",
    corpus_profile: dict[str, Any] | None = None,
) -> list[dict]:
    """3-way alignment & Z3-verified Static Weighted ROVER voting across primary, secondary, and tertiary."""
    pri_norm = [t.lower() for t in pri_tokens]
    sec_norm = [t.lower() for t in sec_tokens]
    ter_norm = [t.lower() for t in ter_tokens]
    ops_s = difflib.SequenceMatcher(None, pri_norm, sec_norm, autojunk=False).get_opcodes()
    ops_t = difflib.SequenceMatcher(None, pri_norm, ter_norm, autojunk=False).get_opcodes()

    # Collect primary intervals where either secondary or tertiary diverges
    intervals: list[tuple[int, int]] = []
    for ops, other in ((ops_s, sec_tokens), (ops_t, ter_tokens)):
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                continue
            p_sl, o_sl = pri_tokens[i1:i2], other[j1:j2]
            if (not p_sl and _is_pure_filler_span(o_sl)) or (not o_sl and _is_pure_filler_span(p_sl)):
                continue
            intervals.append((i1, i2))

    if not intervals:
        return []
    intervals.sort()
    merged: list[list[int]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    diffs: list[dict] = []
    for a, b in merged:
        sa, sb = _map_primary_span(ops_s, a, b)
        ta, tb = _map_primary_span(ops_t, a, b)

        # Skip if all three are identical after case/space normalization and only differ by fillers
        p_slice = pri_tokens[a:b]
        s_slice = sec_tokens[sa:sb]
        t_slice = ter_tokens[ta:tb]

        # Expand 1 shared non-boundary CJK char on left/right for short CJK homophone replacements
        ea, eb, esa, esb, eta, etb = a, b, sa, sb, ta, tb
        if (
            1 <= len(p_slice) <= 3
            and all(CJK_RE.match(t) for t in p_slice)
            and s_slice and t_slice
            and all(CJK_RE.match(t) for t in s_slice)
            and all(CJK_RE.match(t) for t in t_slice)
        ):
            if (
                ea > 0 and esa > 0 and eta > 0
                and pri_tokens[ea - 1] == sec_tokens[esa - 1] == ter_tokens[eta - 1]
                and CJK_RE.match(pri_tokens[ea - 1])
                and pri_tokens[ea - 1] not in _CJK_BOUNDARY
            ):
                ea -= 1; esa -= 1; eta -= 1
            if (
                eb < len(pri_tokens) and esb < len(sec_tokens) and etb < len(ter_tokens)
                and pri_tokens[eb] == sec_tokens[esb] == ter_tokens[etb]
                and CJK_RE.match(pri_tokens[eb])
                and pri_tokens[eb] not in _CJK_BOUNDARY
            ):
                eb += 1; esb += 1; etb += 1

        p_str = _join_tokens(pri_tokens[ea:eb])
        s_str = _join_tokens(sec_tokens[esa:esb])
        t_str = _join_tokens(ter_tokens[eta:etb])

        # Skip pure filler-only divergence across all 3
        non_empty = [x for x in (pri_tokens[ea:eb], sec_tokens[esa:esb], ter_tokens[eta:etb]) if x]
        if non_empty and all(_is_pure_filler_span(sl) for sl in non_empty):
            continue

        # Exact-match check (ignore trivial case-only diffs)
        if p_str.lower() == s_str.lower() == t_str.lower():
            continue

        # Majority & static weighted vote using normalized keys + spoken-digit compact keys + corpus prior
        pk, sk, tk = _vote_key(p_str), _vote_key(s_str), _vote_key(t_str)
        pck, sck, tck = _compact_key(_strip_edge_fillers(p_str)), _compact_key(_strip_edge_fillers(s_str)), _compact_key(_strip_edge_fillers(t_str))

        prefer_text: str | None = None
        prefer: str | None = None
        reason: str | None = None

        # 1. Check explicit vocabulary hits across the 3 recognizers
        vocab_hits = []
        vocab_hit_roles: dict[str, str] = {}
        if terms:
            for role, span, toks, lo, hi in (
                ("primary", p_str, pri_tokens, ea, eb),
                ("secondary", s_str, sec_tokens, esa, esb),
                ("tertiary", t_str, ter_tokens, eta, etb),
            ):
                info = _vocab_hit_in_context(toks, lo, hi, terms) if hi > lo else None
                if info:
                    vocab_hits.append((role, span, info[0]))
                    vocab_hit_roles[role] = info[0]
        unique_vocab_terms = {h[2].lower() for h in vocab_hits}

        # 2. Query Corpus Linguistics prior (Gries DP + Register Keyness + Directional Delta P + KWIC Log-Dice)
        # KWIC left/right context strictly excludes the divergent node span [ea:eb] itself!
        corpus_bonuses: dict[str, tuple[float, str]] = {}
        corpus_notes: list[str] = []
        if _corpus_prior is not None:
            left_ctx = _join_tokens(pri_tokens[max(0, ea - 8) : ea])
            right_ctx = _join_tokens(pri_tokens[eb : min(len(pri_tokens), eb + 8)])
            ctx_win = f"{left_ctx} {right_ctx}".strip()
            for role, span in (("primary", p_str), ("secondary", s_str), ("tertiary", t_str)):
                if not span:
                    continue
                try:
                    cs = _corpus_prior.score_candidate(
                        span,
                        ctx_win,
                        left_context=left_ctx,
                        right_context=right_ctx,
                        primary_text="" if role == "primary" else p_str,
                        app=app,
                        profile=corpus_profile,
                    )
                    if cs["bonus"] > 0.0:
                        corpus_bonuses[role] = (cs["bonus"], cs["reason"])
                        if cs["reason"]:
                            corpus_notes.append(f'{span}: {cs["reason"]}')
                except Exception:
                    pass

        # 3. Handle spoken-Chinese-digits vs compact Arabic-digits agreement first
        compact_role: str | None = None
        if pck and pck == sck == tck and any(_has_arabic_digit(x) for x in (p_str, s_str, t_str)) and any(
            _has_zh_digit(x) for x in (p_str, s_str, t_str)
        ):
            winner = _pick_cleaner(_pick_cleaner(p_str, s_str, terms), t_str, terms)
            prefer_text = winner
            prefer = "secondary" if winner == s_str else ("tertiary" if winner == t_str else "primary")
            reason = "3/3 agree + compact digits"
        else:
            if hit := (_compact_digit_preference(p_str, t_str) or _compact_digit_preference(p_str, s_str)):
                if hit == _compact_digit_preference(p_str, t_str):
                    compact_role = "tertiary" if hit[0] == "secondary" else "primary"
                else:
                    compact_role = hit[0]
            # Only pass unique vocab hit if it distinguishes recognizers (not all 3 matching the same term)
            filtered_vhits = vocab_hit_roles if (len(unique_vocab_terms) == 1 and 0 < len(vocab_hits) < 3) else {}
            vote = static_vote(
                p_str,
                s_str,
                t_str,
                third_source=third_source,
                vocab_hit_roles=filtered_vhits,
                corpus_bonuses=corpus_bonuses,
                compact_digit_role=compact_role,
                terms=terms,
            )
            prefer = vote["prefer"]
            prefer_text = vote["prefer_text"]
            reason = vote["reason"]
            # Fallback for 2-way compact-digit upgrade when static_vote didn't emit a prefer
            if not prefer and compact_role and compact_role != "primary":
                prefer = compact_role
                prefer_text = t_str if compact_role == "tertiary" else s_str
                reason = "compact digits"

        item: dict[str, Any] = {"primary": p_str, "secondary": s_str, "tertiary": t_str}
        if prefer and prefer_text:
            item["prefer"] = prefer
            item["prefer_text"] = prefer_text
            item["reason"] = reason
        if corpus_notes:
            # Surface non-forcing corpus evidence (e.g. Gries DP / Log-Dice) to the polish LLM
            item["corpus_note"] = ", ".join(dict.fromkeys(corpus_notes))
        diffs.append(item)
        if len(diffs) >= MAX_DIFFS:
            break
    return diffs


def compare(
    primary: str,
    secondary: str,
    vocab: Iterable[str | dict] | None = None,
    model: str | None = None,
    tertiary: str | None = None,
    third_model: str | None = None,
    third_source: str | None = None,
    app: str = "",
    corpus_profile: dict[str, Any] | None = None,
) -> dict:
    """Compare primary against secondary (and optional tertiary/cloud) ASR transcripts."""
    pri = " ".join((primary or "").split())
    sec = " ".join((secondary or "").split())
    ter = " ".join((tertiary or "").split())
    pri_tokens = tokenize(pri)
    t_src = third_source if third_source is not None else ("cloud" if ter else None)

    sec_ok, sec_reason, sec_sim = _validate_candidate(pri, pri_tokens, sec) if sec else (False, "empty", 0.0)
    ter_ok, ter_reason, ter_sim = _validate_candidate(pri, pri_tokens, ter) if ter else (False, None, 0.0)

    if not sec_ok and not ter_ok:
        return {
            "accepted": False,
            "second_accepted": False,
            "third_accepted": False,
            "reject_reason": sec_reason if sec else (ter_reason or "empty"),
            "third_reject_reason": ter_reason,
            "similarity": round(max(sec_sim, ter_sim), 3),
            "agreement": "rejected",
            "ways": 1,
            "diffs": [],
            "model": model,
            "third_model": third_model,
            "third_source": t_src,
        }

    terms = _extract_vocab_terms(vocab)

    if sec_ok and ter_ok:
        sim = round(max(sec_sim, ter_sim), 3)
        diffs = _extract_tri_diffs(
            pri_tokens,
            tokenize(sec),
            tokenize(ter),
            terms,
            third_source=t_src or "cloud",
            app=app,
            corpus_profile=corpus_profile,
        )
        if sim >= 0.90 and len(diffs) <= 1 and not any(d.get("prefer") in ("secondary", "tertiary") for d in diffs):
            agreement = "high"
        elif sim >= 0.55:
            agreement = "partial"
        else:
            agreement = "low"
        return {
            "accepted": True,
            "second_accepted": True,
            "third_accepted": True,
            "reject_reason": None,
            "third_reject_reason": None,
            "similarity": sim,
            "agreement": agreement,
            "ways": 3,
            "diffs": diffs,
            "model": model,
            "third_model": third_model,
            "third_source": t_src,
        }

    # 2-way fallback (either secondary or tertiary passed health gate)
    active = sec if sec_ok else ter
    sim = sec_sim if sec_ok else ter_sim
    diffs = _extract_diffs(pri_tokens, tokenize(active), terms)
    if sim >= 0.90 and len(diffs) <= 1 and not any(d.get("prefer") == "secondary" for d in diffs):
        agreement = "high"
    elif sim >= 0.55:
        agreement = "partial"
    else:
        agreement = "low"

    return {
        "accepted": True,
        "second_accepted": sec_ok,
        "third_accepted": ter_ok,
        "reject_reason": None if sec_ok else sec_reason,
        "third_reject_reason": None if ter_ok else ter_reason,
        "similarity": sim,
        "agreement": agreement,
        "ways": 2,
        "diffs": diffs,
        "model": model if sec_ok else (third_model or model),
        "third_model": third_model,
        "third_source": t_src,
    }


def format_prompt_hint(dual: dict | None) -> str:
    """Format a compact prompt hint for polish_cloud.py from compare()'s result."""
    if not isinstance(dual, dict) or not dual.get("accepted"):
        return ""
    diffs = dual.get("diffs") or []
    sim = dual.get("similarity")
    sim_str = f"{sim:.2f}" if isinstance(sim, (int, float)) else "?"
    ways = dual.get("ways") or 2
    prefix = "Tri-ASR" if ways >= 3 else "Dual-ASR"
    if dual.get("agreement") == "high" and not diffs:
        return f"{prefix} check: high agreement ({sim_str}) — keep agreed words unless surrounding context shows a shared homophone/accent error."
    if not diffs:
        return f"{prefix} check: similarity {sim_str}."
    lines = [f"{prefix} differences (similarity {sim_str}; treat agreed words as baseline unless context shows a shared homophone error, resolve these spans):"]
    for d in diffs[:MAX_DIFFS]:
        p = d.get("primary") or "∅"
        s = d.get("secondary") or "∅"
        prefer = d.get("prefer")
        reason = d.get("reason")
        if ways >= 3 and "tertiary" in d:
            t = d.get("tertiary") or "∅"
            pt = d.get("prefer_text")
            t_label = "local3" if dual.get("third_source") == "local" else "cloud"
            note = f' -> prefer "{pt}" ({reason})' if pt and reason else (f' -> prefer "{pt}"' if pt else "")
            cnote = f' [{d["corpus_note"]}]' if (not pt and d.get("corpus_note")) else ""
            lines.append(f'- primary="{p}" | local2="{s}" | {t_label}="{t}"{note}{cnote}')
        else:
            if prefer == "primary" and d.get("primary"):
                note = f' (prefer "{p}": {reason})' if reason else f' (prefer "{p}")'
            elif prefer == "secondary" and d.get("secondary"):
                note = f' (prefer "{s}": {reason})' if reason else f' (prefer "{s}")'
            else:
                note = ""
            lines.append(f'- "{p}" vs "{s}"{note}')
    return "\n".join(lines)
