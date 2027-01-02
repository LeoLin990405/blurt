# /// script
# requires-python = ">=3.10"
# ///
"""Read-only macOS Native Input Method (SCIM Pinyin / LocalDictionary / TextReplacements) -> Blurt vocabulary sync.

Design invariants:
  - Strictly READ-ONLY against macOS system databases (`mode=ro` SQLite URI, never modifies Apple files).
  - Privacy-safe & local-only: never sends user typing lexicon to any external cloud; optional LLM proper-noun
    precision filter routes via Homelab OS `heavy_reasoning` to localhost Splash (`127.0.0.1:11455`, DFlash2)
    with automatic cold failover to oMLX (`127.0.0.1:11450`, `ProxyHandler({})`) only if Splash is unreachable,
    and verifies every returned term verbatim against the input batch.
  - Zero pollution: filters out everyday Chinese phrases, typos, sentences, emails, URLs, phones, and secrets.
  - Idempotent & incremental: tracks `last_seed` in `~/.blurt/run/ime-vocab-cursor.json` so nightly runs only
    inspect newly typed phrases; never overwrites existing manual/learned/memfw entries in `vocabulary.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

DEFAULT_LOCAL_DICT = Path.home() / "Library" / "Spelling" / "LocalDictionary"
DEFAULT_TEXT_REPLACEMENTS = Path.home() / "Library" / "KeyboardServices" / "TextReplacements.db"
DEFAULT_DYNAMIC_PINYIN = Path.home() / "Library" / "Dictionaries" / "DynamicPhraseLexicon_zh_Hans.db"
DEFAULT_LOCAL_LLM_URL = "http://127.0.0.1:11455/v1/chat/completions"
FALLBACK_LOCAL_LLM_URL = "http://127.0.0.1:11450/v1/chat/completions"
DEFAULT_LOCAL_LLM_MODEL = "Qwen4-35B-A3B-oQ4e-mtp"

_STOP_CHARS = set(
    "我你他她它这那什怎为吗呢吧啊呀哦嗯哈的了着过在有是就不都没会把被让给从到去来要能可想说看做用听写买吃喝玩走跑找问弄搞打发开机关上下前后左右大小多少长短高低好坏快慢新旧对错真假一二三四五六七八九十百千万亿两几每各"
)
_SENTENCE_PUNCT_RE = re.compile(r"[。！？!?，,；;：:…\n\r\t]")
_SECRET_OR_PII_RE = re.compile(
    r"(?i)(?:sk-[a-z0-9]{12,}|ghp_[a-z0-9]{16,}|bearer\s+\S+|https?://|@[\w.-]+\.[a-z]{2,}|\b1[3-9]\d{9}\b|\b\d{6,}\b)"
)
_MIXED_CLEAN_RE = re.compile(r"^(?:[A-Z][A-Za-z0-9.+-]{1,}|[\u4e00-\u9fff]+)(?:[\s-]?(?:[A-Z][A-Za-z0-9.+-]{1,}|[\u4e00-\u9fff]+))+$")
_ACRONYM_OR_CAMEL_RE = re.compile(r"^(?:[A-Z]{2,8}[0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]{2,15}[0-9]+)$")


def blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def _is_safe_term(term: str, *, min_len: int = 2, max_len: int = 32) -> bool:
    s = (term or "").strip()
    if not (min_len <= len(s) <= max_len):
        return False
    if _SENTENCE_PUNCT_RE.search(s):
        return False
    if _SECRET_OR_PII_RE.search(s):
        return False
    if re.fullmatch(r"[\d.\-_:+/\\]+", s):
        return False
    if len(s.split()) > 3:
        return False
    return True


def read_local_dictionary(path: Path | None = None) -> list[str]:
    """Read macOS ~/Library/Spelling/LocalDictionary (user-learned spellings), keeping best casing."""
    p = path or DEFAULT_LOCAL_DICT
    if not p.is_file():
        return []
    try:
        raw = p.read_bytes().decode("utf-8", errors="ignore")
    except OSError:
        return []
    by_low: dict[str, str] = {}
    for line in raw.replace("\x00", "\n").splitlines():
        w = line.strip()
        if not _is_safe_term(w, min_len=2, max_len=32):
            continue
        low = w.lower()
        prev = by_low.get(low)
        # Prefer capitalized/mixed-case spelling (e.g. "Typora" over "typora")
        if prev is None or (sum(c.isupper() for c in w) > sum(c.isupper() for c in prev)):
            by_low[low] = w
    return list(by_low.values())


def read_text_replacements(path: Path | None = None) -> list[str]:
    """Read macOS ~/Library/KeyboardServices/TextReplacements.db (read-only) for non-sentence entity phrases."""
    p = path or DEFAULT_TEXT_REPLACEMENTS
    if not p.is_file():
        return []
    out: list[str] = []
    seen: set[str] = set()
    try:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = con.execute(
                "SELECT ZPHRASE FROM ZTEXTREPLACEMENTENTRY WHERE COALESCE(ZWASDELETED, 0) = 0"
            ).fetchall()
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        return []
    for (phrase,) in rows:
        s = str(phrase or "").strip()
        if not _is_safe_term(s, min_len=2, max_len=32):
            continue
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def read_dynamic_pinyin_candidates(
    path: Path | None = None,
    *,
    since_seed: int = 0,
    limit: int = 600,
) -> tuple[list[tuple[int, str]], int]:
    """Read macOS DynamicPhraseLexicon_zh_Hans.db (read-only) and return pre-filtered (seed, surface) candidates."""
    p = path or DEFAULT_DYNAMIC_PINYIN
    if not p.is_file():
        return [], since_seed
    try:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=1.0)
        try:
            max_seed_row = con.execute("SELECT COALESCE(MAX(Seed), 0) FROM Words").fetchone()
            max_seed = int(max_seed_row[0] if max_seed_row else 0)
            rows = con.execute(
                "SELECT Seed, Surface FROM Words WHERE Seed > ? ORDER BY Seed DESC LIMIT ?",
                (int(since_seed), int(limit * 3)),
            ).fetchall()
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        return [], since_seed

    cands: list[tuple[int, str]] = []
    seen: set[str] = set()
    for seed, surf_blob in rows:
        if not isinstance(surf_blob, (bytes, bytearray)):
            continue
        try:
            surf = surf_blob.decode("utf-16-le").strip("\x00 ")
        except UnicodeDecodeError:
            continue
        if not _is_safe_term(surf, min_len=2, max_len=10):
            continue
        # Reject pure lowercase English words (goal, ok, window, logo)
        if re.fullmatch(r"[a-z]+", surf):
            continue
        # Reject broken mixed CJK+ASCII typos like 两页u, L额写, open处理
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", surf))
        has_lat = bool(re.search(r"[A-Za-z]", surf))
        if has_cjk and not has_lat and len(surf) > 6:
            continue
        if has_cjk and has_lat and not _MIXED_CLEAN_RE.match(surf):
            continue
        if any(c in _STOP_CHARS for c in surf):
            continue
        low = surf.lower()
        if low not in seen:
            seen.add(low)
            cands.append((int(seed), surf))
            if len(cands) >= limit:
                break
    return cands, max(max_seed, since_seed)


def _chat_completions_url(endpoint: str) -> str:
    ep = (endpoint or "").strip().rstrip("/")
    if not ep:
        return ""
    if ep.endswith("/chat/completions"):
        return ep
    return ep + "/chat/completions"


def _resolve_local_llm_endpoints(
    llm_url: str,
    model: str,
    *,
    allow_fallback: bool = True,
) -> list[tuple[str, str]]:
    """Resolve ordered `(url, engine_label)` list: Splash (:11455) primary, oMLX (:11450) cold failover only."""
    if llm_url != DEFAULT_LOCAL_LLM_URL:
        return [(llm_url, "custom")]

    endpoints: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(url: str, eng: str) -> None:
        u = _chat_completions_url(url)
        if u and u not in seen:
            seen.add(u)
            endpoints.append((u, eng))

    try:
        import homelab_route
        hr = homelab_route.route("heavy_reasoning", caller="blurt", allow_cloud=False)
        sel = hr.get("selected") if isinstance(hr.get("selected"), dict) else {}
        if sel.get("nodeId") == "m5" and sel.get("endpoint"):
            _add(str(sel["endpoint"]), str(sel.get("engineId") or "splash-11455"))
        if allow_fallback:
            for cand in (hr.get("candidates") or []):
                if not isinstance(cand, dict):
                    continue
                if cand.get("nodeId") == "m5" and cand.get("status") == "fallback_ready" and cand.get("endpoint"):
                    _add(str(cand["endpoint"]), str(cand.get("engineId") or "omlx-11450"))
    except Exception:
        pass

    _add(DEFAULT_LOCAL_LLM_URL, "splash-11455")
    if allow_fallback and (os.environ.get("BLURT_IME_DISABLE_FALLBACK") or "").strip().lower() not in ("1", "true", "yes"):
        _add(FALLBACK_LOCAL_LLM_URL, "omlx-11450")
    return endpoints


def _filter_proper_nouns_local_llm(
    candidates: list[str],
    *,
    llm_url: str = DEFAULT_LOCAL_LLM_URL,
    model: str = DEFAULT_LOCAL_LLM_MODEL,
    batch_size: int = 120,
    timeout: float = 20.0,
    allow_fallback: bool = True,
) -> list[str]:
    """Select ONLY genuine proper nouns/niche technical terms; prefers Splash :11455 (DFlash2) via
    `homelab_route` so oMLX :11450 stays cold (zero double-loading), falling back to :11450 or online
    NucBox :18125 ONLY when Splash is unreachable."""
    if not candidates:
        return []
    use_nucbox_first = (os.environ.get("BLURT_IME_USE_NUCBOX") or "").strip().lower() in ("1", "true", "yes")
    if use_nucbox_first and llm_url == DEFAULT_LOCAL_LLM_URL:
        try:
            import homelab_offload
            offloaded = homelab_offload.nucbox_classify_proper_nouns(candidates, timeout=min(timeout, 15.0))
            if offloaded is not None:
                return offloaded
        except Exception:
            pass
    endpoints = _resolve_local_llm_endpoints(llm_url, model, allow_fallback=allow_fallback)
    allowed_set = set(candidates)
    selected: list[str] = []
    seen: set[str] = set()
    any_succeeded = False
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        prompt = (
            "From the following list of Chinese/English phrases typed by a user, select ONLY genuine proper nouns, "
            "brand/product/app/model/hardware/software names, university/project nicknames, or niche technical terms "
            "that a speech recognizer could easily mishear (e.g. 兰卡, 华威, 蝰蛇, 口喷机, 飞牛, 子代理, 面壁, 豆包, Typora, 百炼). "
            "Strictly REJECT all ordinary everyday Chinese words, verbs, adjectives, idioms, common cities, slang, "
            "super-common household brands/apps that every recognizer already knows (like 微信, 阿里, 微软, 腾讯, 腾讯云, 百度, 抖音, 谷歌, 苹果, 华为, 清华, 北大, 飞书, 英伟达), "
            "garbled Pinyin typos, and generic IT nouns (like 配置, 网络, 模型, 代码, 测试, 日志, 系统, 优化, 迭代, 团队, 公司, 方案, 面试, 深圳, 杭州, 昨天, 晚饭, 笑死, 牛逼, 老板, 朋友). "
            "Reply with a JSON array of the exact selected strings from the input list only.\n\n"
            + json.dumps(batch, ensure_ascii=False)
        )
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 512,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        content = ""
        batch_ok = False
        for ep_url, _eng in endpoints:
            req = urllib.request.Request(
                ep_url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
                method="POST",
            )
            try:
                with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                batch_ok = True
                any_succeeded = True
                break
            except (OSError, ValueError, urllib.error.URLError):
                continue
        if not batch_ok:
            if not any_succeeded and allow_fallback and llm_url == DEFAULT_LOCAL_LLM_URL:
                try:
                    import homelab_offload
                    offloaded = homelab_offload.nucbox_classify_proper_nouns(candidates[i:], timeout=min(timeout, 15.0))
                    if offloaded is not None:
                        for s in offloaded:
                            if s in allowed_set and s.lower() not in seen:
                                seen.add(s.lower())
                                selected.append(s)
                except Exception:
                    pass
            # Fail-closed: never dump unfiltered Pinyin candidates when all local LLMs are offline
            break
        m = re.search(r"\[.*\]", content, flags=re.S)
        if not m:
            continue
        try:
            arr = json.loads(m.group(0))
        except ValueError:
            continue
        if not isinstance(arr, list):
            continue
        for item in arr:
            s = str(item or "").strip()
            if s in allowed_set and s.lower() not in seen:
                seen.add(s.lower())
                selected.append(s)
    return selected


def sync_ime_vocab(
    *,
    vocab_path: str | Path | None = None,
    cursor_path: str | Path | None = None,
    local_dict_path: str | Path | None = None,
    text_replacements_path: str | Path | None = None,
    dynamic_pinyin_path: str | Path | None = None,
    use_llm: bool = True,
    full_scan: bool = False,
    max_add: int = 30,
    max_total_ime: int = 80,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Read-only extract proper nouns from macOS native IME sources and merge safely into Blurt vocabulary.json."""
    vp = Path(vocab_path) if vocab_path else (blurt_home() / "dictation" / "vocabulary.json")
    cp = Path(cursor_path) if cursor_path else (blurt_home() / "run" / "ime-vocab-cursor.json")

    if vp.is_file():
        vocab_data = json.loads(vp.read_text(encoding="utf-8"))
    else:
        vocab_data = {"schema": 3, "terms": []}
    terms_list = vocab_data.setdefault("terms", [])
    existing = {str(t.get("term") or "").strip().lower() for t in terms_list if isinstance(t, dict)}
    current_ime_count = sum(1 for t in terms_list if isinstance(t, dict) and t.get("source") == "ime")

    last_seed = 0
    if not full_scan and cp.is_file():
        try:
            last_seed = int(json.loads(cp.read_text(encoding="utf-8")).get("last_seed") or 0)
        except (OSError, ValueError):
            last_seed = 0

    local_dict_terms = [t for t in read_local_dictionary(Path(local_dict_path) if local_dict_path else None) if t.lower() not in existing]
    text_repl_terms = [t for t in read_text_replacements(Path(text_replacements_path) if text_replacements_path else None) if t.lower() not in existing]

    pinyin_raw, new_max_seed = read_dynamic_pinyin_candidates(
        Path(dynamic_pinyin_path) if dynamic_pinyin_path else None,
        since_seed=last_seed,
        limit=600,
    )
    pinyin_cands = [surf for _, surf in pinyin_raw if surf.lower() not in existing]

    # Deterministic safe subset from dynamic pinyin (CamelCase / acronyms only) + optional local LLM proper-noun gate
    pinyin_selected: list[str] = [s for s in pinyin_cands if _ACRONYM_OR_CAMEL_RE.match(s)]
    llm_used = False
    if use_llm and pinyin_cands:
        llm_picks = _filter_proper_nouns_local_llm(pinyin_cands)
        llm_used = True
        seen_p = {s.lower() for s in pinyin_selected}
        for s in llm_picks:
            if s.lower() not in seen_p:
                seen_p.add(s.lower())
                pinyin_selected.append(s)

    # Combine with priority: LocalDictionary > TextReplacements > DynamicPinyin
    merged_new: list[tuple[str, str]] = []
    seen_new: set[str] = set()
    for origin, bucket in (
        ("local_dict", local_dict_terms),
        ("text_replacement", text_repl_terms),
        ("dynamic_pinyin", pinyin_selected),
    ):
        for term in bucket:
            low = term.lower()
            if low in existing or low in seen_new:
                continue
            seen_new.add(low)
            merged_new.append((term, origin))

    budget = max(0, min(max_add, max_total_ime - current_ime_count))
    chosen = merged_new[:budget]

    now_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    added: list[str] = []
    origins: dict[str, int] = {"local_dict": 0, "text_replacement": 0, "dynamic_pinyin": 0}
    for term, origin in chosen:
        added.append(term)
        origins[origin] = origins.get(origin, 0) + 1
        terms_list.append({
            "added": now_iso,
            "hits": 0,
            "seen": 0,
            "sounds_like": [],
            "source": "ime",
            "state": "active",
            "term": term,
        })

    if not dry_run:
        if added:
            vp.parent.mkdir(parents=True, exist_ok=True)
            if vp.is_file():
                shutil.copy2(vp, vp.with_suffix(".json.bak-ime"))
            tmp = vp.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(vocab_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, vp)
        if new_max_seed > last_seed and (llm_used or not use_llm):
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(
                json.dumps({"last_seed": new_max_seed, "updated": now_iso}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    return {
        "ok": True,
        "vocab_path": str(vp),
        "scanned_pinyin": len(pinyin_cands),
        "llm_used": llm_used,
        "added_count": len(added),
        "added": added,
        "origins": origins,
        "last_seed": new_max_seed,
        "dry_run": dry_run,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only macOS native IME hotword sync into Blurt vocabulary.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--full-scan", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--max-add", type=int, default=30)
    args = ap.parse_args()
    res = sync_ime_vocab(
        use_llm=not args.no_llm,
        full_scan=args.full_scan,
        max_add=args.max_add,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
