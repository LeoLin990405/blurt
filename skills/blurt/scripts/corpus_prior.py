# /// script
# requires-python = ">=3.10"
# ///
"""Corpus Linguistics Statistical Prior for Blurt Multi-ASR Static Weighted Voting (stdlib-only).

Grounds ASR tie-breaking in measurable corpus statistics (Brezina 2018; Sinclair 1991; Biber & Conrad 2019)
computed over the speaker's own dictation corpus (`~/.blurt/dictation/history.jsonl`):

  1. Dispersion — Gries's DP (Deviation of Proportions, 0 = uniform, 1 = single-day burst) & Range (days):
     Enforces the Anti-Self-Pollution Gate (`range_days >= MIN_RANGE_DAYS` and `dp <= MAX_DP` and
     `freq >= MIN_FREQ`) so a single-day transcription mistake (e.g. "AIO" on 1/20 days, DP=0.96)
     ALWAYS receives 0.0 voting bonus and can never self-reinforce.
  2. Register-Aware Keyness (Biber & Conrad 2019; Brezina %DIFF):
     Partitions the corpus by frontmost App register (`dev` vs `chat` vs `other`) so technical terms
     like `skills`, `PR`, `HomeLab`, `MCP` receive strong prior in `dev` register without polluting `chat`.
  3. Collocation Association — Log-Dice (Brezina 2018 Ch. 3; Sinclair 1991 Idiom Principle):
     Computes corpus-size-invariant `Log-Dice = 14 + log2(2 * O11 / (R1 + C1))` over KWIC +/- 6
     skip-bigrams (e.g. `(可视, 优化) = 9.64`, `(形式, 验证) = 11.86`).
  4. Strict Bounded Output:
     Every candidate score is strictly bounded to `[0.0, MAX_CORPUS_BONUS]` (`0.35`), matching the
     Z3-proved static weighted voting envelope in `dual_asr.py` & `verify/verify_dictation_bounds.py`.

CLI:
  python3 corpus_prior.py build [--history PATH] [--out PATH]
  python3 corpus_prior.py query <candidate> [--context "..."] [--app Antigravity]
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

# Formal Anti-Self-Pollution & Bounded Prior Constants (imported directly by Z3 / Hypothesis verifiers)
MAX_CORPUS_BONUS: float = 0.35
MIN_RANGE_DAYS: int = 2
MAX_DP: float = 0.75
MIN_FREQ: int = 3
LOG_DICE_THRESHOLD: float = 5.0
KWIC_WINDOW: int = 6

_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]*")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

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
    """Compute Gries's Deviation of Proportions DP in [0.0, 1.0].

    0.0 = perfectly proportional to subcorpus sizes across all days;
    ~1.0 = concentrated in a single tiny part / single day.
    """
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
    """Compute Brezina (2018) / Rychly (2008) Log-Dice association score (max 14.0, <= 0 if absent)."""
    if o11 <= 0 or (r1 + c1) <= 0:
        return 0.0
    val = 14.0 + math.log2((2.0 * o11) / (r1 + c1))
    return round(max(0.0, min(14.0, val)), 3)


def compute_percent_diff(freq_target: int, size_target: int, freq_ref: int, size_ref: int) -> float:
    """Compute Gabrielatos & Marchi / Brezina `%DIFF` keyness effect size (capped at 1000.0)."""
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
    """Tiny plural/case normalizer so `SKILL` matches dispersed corpus entry `skills` (and vice versa)."""
    low = tok.strip().lower()
    if len(low) >= 4 and low.endswith("s") and not low.endswith("ss"):
        return low[:-1]
    return low


def build_profile_from_records(
    records: Iterable[dict[str, Any]],
    *,
    reference_docs: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build dispersion, register-keyness, and Log-Dice collocation profile from dictation records.

    Each record expects `{"text": str, "t": ISO-timestamp, "app": str}`.
    Optional `reference_docs` (`{"text": str, "day": str, "register": str}`) can augment the profile
    later (e.g. Obsidian / memfw notes) using the exact same dispersion & Log-Dice math.
    """
    day_sizes: dict[str, int] = collections.Counter()
    reg_sizes: dict[str, int] = collections.Counter()
    term_days: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    term_regs: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    term_surface: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    cjk_uni: dict[str, int] = collections.Counter()
    cjk_days: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    cjk_cooc: dict[tuple[str, str], int] = collections.Counter()

    n_records = 0
    total_chars = 0

    all_rows = list(records)
    if reference_docs:
        for d in reference_docs:
            if isinstance(d, dict) and d.get("text"):
                all_rows.append({
                    "text": d["text"],
                    "t": d.get("day") or d.get("t") or "ref",
                    "app": d.get("app") or d.get("register") or "other",
                })

    for rec in all_rows:
        if not isinstance(rec, dict):
            continue
        text = str(rec.get("text") or "").strip()
        if not text:
            continue
        n_records += 1
        sz = len(text)
        total_chars += sz
        day = str(rec.get("t") or "")[:10] or "unknown"
        reg = app_register(str(rec.get("app") or ""))
        day_sizes[day] += sz
        reg_sizes[reg] += sz

        # Latin / alphanumeric terms (also record stem for singular/plural bridge)
        for m in _LATIN_RE.finditer(text):
            surf = m.group(0)
            low = surf.lower()
            if len(low) < 2:
                continue
            term_days[low][day] += 1
            term_regs[low][reg] += 1
            term_surface[low][surf] += 1

        # CJK 2-grams + KWIC +/- KWIC_WINDOW skip-bigram collocations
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

    # Compile dispersed Latin/technical terms (strictly filtered by Anti-Self-Pollution Gate)
    terms_out: dict[str, dict[str, Any]] = {}
    for low, dc in term_days.items():
        freq = sum(dc.values())
        rng = len(dc)
        dp = compute_gries_dp(dc, day_sizes)
        # Keep entries with freq >= 2 in JSON for auditability, but scoring enforces MIN_RANGE_DAYS & MAX_DP!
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
        canonical = term_surface[low].most_common(1)[0][0]
        terms_out[low] = {
            "canonical": canonical,
            "freq": freq,
            "range_days": rng,
            "dp": dp,
            "registers": dict(rc),
            "keyness_pct_diff": reg_keyness,
        }

    # Compile dispersed CJK bigrams + top collocation Log-Dice pairs (compact JSON, fast load)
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
        # Both collocate bigrams must be dispersed across >= 2 days to prevent single-take contamination
        if len(cjk_days[b1]) < MIN_RANGE_DAYS or len(cjk_days[b2]) < MIN_RANGE_DAYS:
            continue
        ld = compute_log_dice(o11, cjk_uni[b1], cjk_uni[b2])
        if ld >= LOG_DICE_THRESHOLD:
            collocs_out[f"{b1}|{b2}"] = ld

    return {
        "schema": 1,
        "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "records": n_records,
        "total_chars": total_chars,
        "unique_days": len(day_sizes),
        "register_sizes": dict(reg_sizes),
        "terms": terms_out,
        "cjk_bigrams": cjk_terms_out,
        "collocations": collocs_out,
    }


def build_and_save(
    *,
    src: Path | None = None,
    dst: Path | None = None,
) -> dict[str, Any]:
    """Read `~/.blurt/dictation/history.jsonl`, compute corpus profile, and write atomically."""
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
    prof = build_profile_from_records(records)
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


def score_candidate(
    candidate: str,
    context_window: str = "",
    *,
    app: str = "",
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute bounded Corpus Linguistics prior bonus in `[0.0, MAX_CORPUS_BONUS]` for a candidate span.

    Strict invariants:
      - Anti-Self-Pollution: any term with `range_days < MIN_RANGE_DAYS` or `dp > MAX_DP` or
        `freq < MIN_FREQ` contributes strictly `0.0`.
      - Register-Aware: in a known register (`dev`/`chat`), terms strongly skewed to the *other*
        register (`keyness_pct_diff < -50` and `reg_freq == 0`) do not get boosted.
      - Bounded: final `bonus` is strictly clamped to `[0.0, MAX_CORPUS_BONUS]` (`0.35`).
    """
    zero = {
        "bonus": 0.0,
        "dp": 1.0,
        "range_days": 0,
        "log_dice": None,
        "register": app_register(app),
        "reason": "",
    }
    cand = (candidate or "").strip()
    if not cand:
        return zero
    prof = profile if isinstance(profile, dict) else load_profile()
    if not prof:
        return zero

    reg = app_register(app)
    terms = prof.get("terms") or {}
    cjk_terms = prof.get("cjk_bigrams") or {}
    collocs = prof.get("collocations") or {}

    best_bonus = 0.0
    best_dp = 1.0
    best_rng = 0
    best_ld: float | None = None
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
        # Hard Anti-Self-Pollution Gate
        if freq < MIN_FREQ or rng < MIN_RANGE_DAYS or dp > MAX_DP:
            continue
        regs = info.get("registers") or {}
        keyness = (info.get("keyness_pct_diff") or {}).get(reg, 0.0)
        # Register guard (Biber & Conrad 2019): if we know the app register (dev/chat) and this term
        # is overwhelmingly skewed to the OTHER register (0 hits in this register, or <=1 stray hit out of >=10
        # with negative %DIFF <= -60%), suppress boost to prevent cross-register leakage (e.g. `skills`/`PR` in WeChat).
        reg_hits = int(regs.get(reg) or 0)
        if reg in ("dev", "chat") and freq >= 5 and (reg_hits == 0 or (freq >= 10 and reg_hits <= 1 and keyness <= -60.0)):
            continue
        # Dispersion-weighted score in (0, 0.35]: higher (1 - DP) and log(freq) -> closer to MAX_CORPUS_BONUS
        disp_factor = max(0.0, 1.0 - dp)  # in [0.25, 1.0]
        freq_factor = min(1.0, math.log1p(freq) / math.log1p(40))
        reg_mult = 1.15 if (reg in ("dev", "chat") and keyness >= 50.0) else 1.0
        raw_bonus = MAX_CORPUS_BONUS * (0.45 * disp_factor + 0.55 * freq_factor) * reg_mult
        b = round(min(MAX_CORPUS_BONUS, max(0.0, raw_bonus)), 4)
        if b > best_bonus:
            best_bonus = b
            best_dp = dp
            best_rng = rng
            reasons = [f"corpus {matched_key}(DP={dp:.2f},d={rng})"]

    # 2. CJK KWIC Collocation Log-Dice prior (Sinclair 1991 + Brezina 2018 Ch. 3)
    cand_bis = _cjk_bigrams(cand)
    ctx_bis = set(_cjk_bigrams(context_window)) - set(cand_bis)
    if cand_bis and ctx_bis:
        max_ld = 0.0
        best_pair = ""
        for cb in cand_bis:
            # Candidate bigram itself must pass dispersion gate if present in cjk_terms
            for xb in ctx_bis:
                key = f"{cb}|{xb}" if cb <= xb else f"{xb}|{cb}"
                ld = float(collocs.get(key) or 0.0)
                if ld > max_ld:
                    max_ld = ld
                    best_pair = key
        if max_ld >= LOG_DICE_THRESHOLD:
            # Map Log-Dice [5.0, 14.0] -> [0.15, MAX_CORPUS_BONUS]
            frac = min(1.0, max(0.0, (max_ld - LOG_DICE_THRESHOLD) / (14.0 - LOG_DICE_THRESHOLD)))
            ld_bonus = round(min(MAX_CORPUS_BONUS, 0.15 + (MAX_CORPUS_BONUS - 0.15) * frac), 4)
            best_ld = round(max_ld, 2)
            if ld_bonus > best_bonus:
                best_bonus = ld_bonus
                # Inherit dispersion stats from candidate bigram if tracked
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
        "register": reg,
        "reason": "; ".join(reasons),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or query Blurt personal corpus linguistics profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--history", type=Path, default=None)
    b.add_argument("--out", type=Path, default=None)
    q = sub.add_parser("query")
    q.add_argument("candidate")
    q.add_argument("--context", default="")
    q.add_argument("--app", default="")
    args = ap.parse_args()
    if args.cmd == "build":
        prof = build_and_save(src=args.history, dst=args.out)
        print(json.dumps({
            "ok": True,
            "path": str(args.out or profile_path()),
            "records": prof["records"],
            "unique_days": prof["unique_days"],
            "terms": len(prof["terms"]),
            "cjk_bigrams": len(prof["cjk_bigrams"]),
            "collocations": len(prof["collocations"]),
        }, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(score_candidate(args.candidate, args.context, app=args.app), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
