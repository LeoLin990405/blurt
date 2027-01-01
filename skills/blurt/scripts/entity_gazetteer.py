# /// script
# requires-python = ">=3.10"
# ///
"""Categorized Proper-Noun Gazetteer & Privacy-Gated Online Entity Grounding for Blurt dictation.

Architecture (2-tier, sub-millisecond indexed lookup, zero prompt bloat):
  1. Local Indexed Phonetic Gazetteer (`~/.blurt/dictation/entity_gazetteer.json`, separate from `vocabulary.json`):
     - Pre-seeded from `entity_gazetteer_seed.json` (~670+ entities across AI/LLM labs, hardware/chips/NAS/EDA,
       tech/cloud/dev, film/directors/actors/series, universities, consumer brands, and public figures/scholars).
     - Builds an in-memory soft-pinyin bigram & Latin token inverted index (cached by file mtime), so
       `match_for_dictation(raw, ...)` runs in < 2 ms even at 1,000+ entities and returns ONLY the 0-10 entities
       whose pronunciation or spelling actually matches a span spoken in `raw`.
  2. Privacy-Gated Online Entity Grounding (`lookup_online_entity` / `enrich_queries_online` / `auto_enrich_from_vocab`):
     - Queries free public Wikidata (`wbsearchentities`, zh + en) to fetch canonical Chinese/English spellings
       and aliases for newly emerging brands, people, schools, chips, and films, caching them locally forever.
     - Strictly refuses sensitive text or private apps via `cloud_privacy_gate`.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import dictation_vocab as vocab

try:
    import cloud_privacy_gate as _privacy_gate
except ImportError:
    _privacy_gate = None

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")
_SPELLED_RE = re.compile(r"(?<![A-Za-z])[A-Za-z](?:[ \t]+[A-Za-z]){2,}(?![A-Za-z])")
_SHORT_PAIR_RE = re.compile(r"(?<![A-Za-z])([A-Za-z]{1,2})[ \t]+([A-Za-z]{3,})(?![A-Za-z])")
_SEED_FILE = Path(__file__).resolve().parent / "entity_gazetteer_seed.json"

_CACHE_MTIME: float = -1.0
_CACHE_PATH: str = ""
_CACHE_INDEX: "_GazetteerIndex | None" = None


class _GazetteerIndex:
    """In-memory inverted index over gazetteer entries for O(sentence_len) phonetic + Latin lookup."""

    __slots__ = ("entries", "cjk_bigrams", "short_latin", "long_latin")

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = entries
        self.cjk_bigrams: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
        self.short_latin: dict[str, set[int]] = collections.defaultdict(set)
        self.long_latin: list[int] = []
        long_seen: set[int] = set()

        for idx, ent in enumerate(entries):
            term = str(ent.get("term") or "").strip()
            aliases = [str(a).strip() for a in (ent.get("sounds_like") or []) if str(a).strip()]
            for form in (term, *aliases):
                if not form:
                    continue
                cjk_chars = [c for c in form if _CJK_RE.match(c)]
                if len(cjk_chars) >= 2:
                    pys = [vocab._char_py(c) for c in cjk_chars]
                    for i in range(len(pys) - 1):
                        self.cjk_bigrams[(pys[i], pys[i + 1])].add(idx)
                if not cjk_chars:
                    low = form.lower()
                    if len(low) <= 3:
                        self.short_latin[low].add(idx)
                    elif idx not in long_seen:
                        long_seen.add(idx)
                        self.long_latin.append(idx)
                else:
                    # Mixed CJK + Latin (e.g. "海螺AI", "立创EDA") — also index its Latin words if any
                    for w in _WORD_RE.findall(form):
                        wl = w.lower()
                        if len(wl) <= 3:
                            self.short_latin[wl].add(idx)
                        elif idx not in long_seen:
                            long_seen.add(idx)
                            self.long_latin.append(idx)


def blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def gazetteer_path() -> Path:
    return blurt_home() / "dictation" / "entity_gazetteer.json"


def _seed_entries() -> list[dict[str, Any]]:
    if _SEED_FILE.is_file():
        try:
            doc = json.loads(_SEED_FILE.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("entities"), list):
                return [
                    {
                        "term": str(e["term"]).strip(),
                        "category": str(e.get("category") or "entity").strip(),
                        "sounds_like": [str(a).strip() for a in (e.get("sounds_like") or []) if str(a).strip()],
                        "source": "seed",
                    }
                    for e in doc["entities"]
                    if isinstance(e, dict) and str(e.get("term") or "").strip()
                ]
        except (OSError, ValueError):
            pass
    # Minimal inline fallback if seed JSON is unavailable
    return [
        {"term": "Issue", "category": "tech", "sounds_like": ["Es", "一休", "伊修"], "source": "seed"},
        {"term": "Anthropic", "category": "ai_llm", "sounds_like": ["安索匹克"], "source": "seed"},
        {"term": "兰卡斯特大学", "category": "university", "sounds_like": ["蓝卡斯特大学", "兰卡斯特"], "source": "seed"},
    ]


def ensure_gazetteer(path: Path | None = None) -> Path:
    """Create or upgrade `~/.blurt/dictation/entity_gazetteer.json` with seed entities while keeping custom/web ones."""
    p = path or gazetteer_path()
    existing_entries: list[dict[str, Any]] = []
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("entities"), list):
                existing_entries = [e for e in doc["entities"] if isinstance(e, dict) and e.get("term")]
        except (OSError, ValueError):
            existing_entries = []

    by_key: dict[str, dict[str, Any]] = {}
    for e in existing_entries:
        by_key[str(e["term"]).strip().lower()] = e

    changed = not p.is_file()
    for se in _seed_entries():
        k = se["term"].lower()
        if k not in by_key:
            by_key[k] = se
            changed = True
        else:
            cur_sl = list(by_key[k].get("sounds_like") or [])
            for alias in se["sounds_like"]:
                if alias not in cur_sl:
                    cur_sl.append(alias)
                    changed = True
            by_key[k]["sounds_like"] = cur_sl
            # Upgrade older seed categories (e.g. tech_brand -> ai_llm/hardware/tech) without touching user custom ones
            if by_key[k].get("source") == "seed" and by_key[k].get("category") != se["category"]:
                by_key[k]["category"] = se["category"]
                changed = True
            elif not by_key[k].get("category"):
                by_key[k]["category"] = se["category"]
                changed = True

    if changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": 1,
            "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "entities": list(by_key.values()),
        }
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        global _CACHE_MTIME
        _CACHE_MTIME = -1.0
    return p


def _load_index(path: Path | None = None) -> _GazetteerIndex:
    global _CACHE_MTIME, _CACHE_PATH, _CACHE_INDEX
    p = path or gazetteer_path()
    if not p.is_file():
        if path is None:
            try:
                ensure_gazetteer(p)
            except OSError:
                return _GazetteerIndex(_seed_entries())
        else:
            return _GazetteerIndex(_seed_entries())
    try:
        st = p.stat()
        if str(p) == _CACHE_PATH and st.st_mtime == _CACHE_MTIME and _CACHE_INDEX is not None:
            return _CACHE_INDEX
        doc = json.loads(p.read_text(encoding="utf-8"))
        entries = [e for e in (doc.get("entities") or []) if isinstance(e, dict) and e.get("term")]
        idx = _GazetteerIndex(entries)
        _CACHE_PATH = str(p)
        _CACHE_MTIME = st.st_mtime
        _CACHE_INDEX = idx
        return idx
    except (OSError, ValueError):
        return _GazetteerIndex(_seed_entries())


def load_gazetteer(path: Path | None = None) -> list[dict[str, Any]]:
    return _load_index(path).entries


_COMMON_ASCII_WORDS = frozenset({
    "super", "shift", "enter", "space", "control", "option", "command", "escape", "delete", "return",
    "click", "check", "model", "audio", "video", "image", "server", "client", "build", "debug", "error",
    "cloud", "local", "proxy", "cache", "memory", "agent", "skill", "script", "branch", "commit", "merge",
    "deploy", "config", "status", "update", "install", "table", "index", "query", "search", "filter",
    "limit", "timeout", "format", "style", "light", "heavy", "power", "speed", "score", "level", "point",
    "order", "price", "money", "share", "value", "paper", "study", "notes", "movie", "music", "phone",
    "email", "login", "token", "admin", "owner", "group", "world", "smart", "ultra", "hyper", "micro",
    "macro", "multi", "extra", "inner", "outer", "upper", "lower", "first", "second", "third", "final",
    "total", "other", "about", "after", "under", "above", "again", "still", "where", "which", "while",
    "their", "there", "these", "those", "think", "thing", "start", "close", "write", "print", "clean",
    "focus", "reset", "retry", "abort", "valid", "empty", "match", "count", "ratio", "scale", "graph",
    "chart", "panel", "sheet", "frame", "layer", "stage", "track", "voice", "sound", "field", "plain",
    "fresh", "quick", "short", "small", "large", "great", "right", "wrong", "happy", "sorry", "thank",
    "hello", "please", "strata", "infer", "bench", "benchmark", "daemon",
})


def _strict_latin_fuzzy(w: str, k: str, *, is_collapsed: bool = False) -> bool:
    """Tight Latin fuzzy matcher preventing false hits like super -> Whisper."""
    if not is_collapsed and w in _COMMON_ASCII_WORDS:
        return False
    if len(w) < 5 or len(k) < 5:
        return False
    if not is_collapsed and w[0] != k[0]:
        return False
    # Levenshtein distance
    m, n = len(w), len(k)
    if abs(m - n) > 2:
        return False
    prev = list(range(n + 1))
    for i, ca in enumerate(w, 1):
        cur = [i] + [0] * n
        for j, cb in enumerate(k, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    dist = prev[n]
    return dist <= 2 and (dist / max(m, n)) <= 0.30


def _alias_matches_raw(alias: str, raw: str, low_raw: str, raw_words: list[str]) -> bool:
    al = alias.strip()
    if not al:
        return False
    low_al = al.lower()
    if _CJK_RE.search(al):
        return (low_al in low_raw) or bool(len(al) >= 2 and vocab.sounds_in(al, raw))
    if " " not in low_al and "-" not in low_al:
        return low_al in raw_words
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(low_al)}(?![a-z0-9])", low_raw))


def match_for_dictation(
    raw: str,
    context: str = "",
    *,
    existing_terms: list[str] | None = None,
    limit: int = 10,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return ONLY gazetteer entities whose pronunciation/spelling matches a span spoken in `raw`."""
    raw = (raw or "").strip()
    if not raw or limit <= 0:
        return []
    index = _load_index(path)
    low_raw = raw.lower()
    low_ctx = (context or "").lower()
    raw_words = [w.lower() for w in _WORD_RE.findall(raw)]
    # Capture spelled-out single letters (e.g. "H T O P I C" -> "htopic") and split-initial pairs ("H Topik" -> "htopik")
    collapsed_spans: dict[str, str] = {}
    for m in _SPELLED_RE.finditer(raw):
        joined = re.sub(r"\s+", "", m.group(0)).lower()
        if len(joined) >= 4:
            collapsed_spans[joined] = m.group(0)
            if joined not in raw_words:
                raw_words.append(joined)
    for m in _SHORT_PAIR_RE.finditer(raw):
        joined = (m.group(1) + m.group(2)).lower()
        if len(joined) >= 4:
            collapsed_spans[joined] = m.group(0)
            if joined not in raw_words:
                raw_words.append(joined)
    existing_low = {str(t).strip().lower() for t in (existing_terms or []) if str(t).strip()}

    # O(sentence_len) candidate pre-selection via inverted soft-pinyin bigram & Latin token indices
    cand_ids: set[int] = set()
    raw_cjk = [c for c in raw if _CJK_RE.match(c)]
    if len(raw_cjk) >= 2:
        raw_pys = [vocab._char_py(c) for c in raw_cjk]
        for i in range(len(raw_pys) - 1):
            hits = index.cjk_bigrams.get((raw_pys[i], raw_pys[i + 1]))
            if hits:
                cand_ids.update(hits)
    if raw_words:
        for w in raw_words:
            if hits := index.short_latin.get(w):
                cand_ids.update(hits)
        if any(len(w) >= 3 for w in raw_words):
            cand_ids.update(index.long_latin)

    if not cand_ids:
        return []

    # Words in raw that ALREADY exactly match a known gazetteer/vocab term (e.g. "OpenAI")
    # must NOT fuzzy-match unrelated similar-prefix terms (e.g. "OpenClaw").
    exact_words = {
        w for w in raw_words
        if w in existing_low or any(str(index.entries[i].get("term") or "").strip().lower() == w for i in cand_ids)
    }

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx in cand_ids:
        ent = index.entries[idx]
        term = str(ent.get("term") or "").strip()
        if not term:
            continue
        k = term.lower()
        aliases = [str(a).strip() for a in (ent.get("sounds_like") or []) if str(a).strip()]

        score = 0
        matched_span: str | None = None
        for a in aliases:
            if _alias_matches_raw(a, raw, low_raw, raw_words):
                score += 10
                if a.lower() != k:
                    matched_span = vocab.sounds_in(a, raw) if (_CJK_RE.search(a) and a.lower() not in low_raw) else a
                break
        if len(k) <= 3 and not _CJK_RE.search(k):
            if k in raw_words:
                score += 4
        elif k in low_raw:
            score += 4
        elif _CJK_RE.search(term) and len(term) >= 3 and (span := vocab.sounds_in(term, raw)):
            # Only 3+ CJK-char proper nouns use automatic fuzzy soft-pinyin matching.
            # 2-char CJK proper nouns (e.g. 蔚来/未来, 海思/还是, 智己/自己, 教父/交付, 徐克/许可)
            # collide heavily with everyday Chinese words and must match via exact spelling or explicit sounds_like.
            score += 8
            if span != term:
                matched_span = matched_span or span
        elif not _CJK_RE.search(term) and len(k) >= 5:
            for w in raw_words:
                if w not in exact_words and _strict_latin_fuzzy(w, k, is_collapsed=(w in collapsed_spans)):
                    score += 6
                    if w != k:
                        matched_span = matched_span or collapsed_spans.get(w, w)
                    break

        if score <= 0:
            continue
        if k in low_ctx:
            score += 2
        if k in existing_low and score < 10 and not matched_span:
            continue
        out_ent = dict(ent)
        if matched_span and matched_span.lower() != k:
            out_ent["matched_span"] = matched_span
        scored.append((score, len(term), out_ent))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]["term"]))
    return [ent for _, _, ent in scored[:limit]]


def lookup_online_entity(
    query: str,
    *,
    language: str = "zh",
    timeout: float = 2.5,
    app: str = "",
) -> list[dict[str, Any]]:
    """Privacy-gated public Wikidata entity search (no API key) returning canonical zh/en labels & aliases."""
    q = (query or "").strip()
    if not (2 <= len(q) <= 40):
        return []
    if _privacy_gate is not None:
        if app and _privacy_gate.is_blocked_app(app):
            return []
        if _privacy_gate.contains_sensitive_text(q):
            return []

    params = urllib.parse.urlencode({
        "action": "wbsearchentities",
        "search": q,
        "language": language,
        "uselang": language,
        "format": "json",
        "limit": 5,
    })
    url = f"https://www.wikidata.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "BlurtEntityGrounding/1.0 (local personal IME)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, ValueError, urllib.error.URLError):
        return []

    results: list[dict[str, Any]] = []
    for item in data.get("search") or []:
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        desc = str(item.get("description") or "").strip()
        aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip() and str(a).strip() != label]
        results.append({
            "qid": str(item.get("id") or ""),
            "term": label,
            "description": desc,
            "aliases": aliases[:5],
        })
    return results


def add_entities(
    items: list[dict[str, Any]],
    *,
    path: Path | None = None,
    source: str = "web",
) -> dict[str, Any]:
    """Merge new proper-noun entities into `~/.blurt/dictation/entity_gazetteer.json`."""
    p = ensure_gazetteer(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    entities = doc.setdefault("entities", [])
    by_key = {str(e.get("term") or "").strip().lower(): e for e in entities if isinstance(e, dict)}

    added: list[str] = []
    updated: list[str] = []
    for item in items:
        term = str(item.get("term") or "").strip()
        if not (2 <= len(term) <= 40):
            continue
        cat = str(item.get("category") or "entity").strip()
        aliases = [str(a).strip() for a in (item.get("sounds_like") or item.get("aliases") or []) if str(a).strip() and str(a).strip() != term]
        k = term.lower()
        if k not in by_key:
            ent = {"term": term, "category": cat, "sounds_like": aliases[:8], "source": source}
            entities.append(ent)
            by_key[k] = ent
            added.append(term)
        else:
            cur = by_key[k].setdefault("sounds_like", [])
            new_a = [a for a in aliases if a not in cur]
            if new_a:
                cur.extend(new_a[:4])
                updated.append(term)

    if added or updated:
        doc["updated"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        global _CACHE_MTIME
        _CACHE_MTIME = -1.0

    return {"ok": True, "path": str(p), "added": added, "updated": updated, "total": len(entities)}


def enrich_queries_online(
    queries: list[str],
    *,
    category: str = "entity",
    path: Path | None = None,
) -> dict[str, Any]:
    """Query Wikidata for a list of entity names and cache verified canonical spellings locally."""
    collected: list[dict[str, Any]] = []
    for q in queries:
        hits = lookup_online_entity(q, language="zh")
        if not hits:
            hits = lookup_online_entity(q, language="en")
        if hits:
            top = hits[0]
            aliases = list(top.get("aliases") or [])
            if q.strip() and q.strip() != top["term"] and q.strip() not in aliases:
                aliases.append(q.strip())
            collected.append({"term": top["term"], "category": category, "aliases": aliases})
    res = add_entities(collected, path=path, source="wikidata")
    res["queried"] = len(queries)
    return res


def auto_enrich_from_vocab(
    *,
    vocab_path: Path | None = None,
    gazetteer_file: Path | None = None,
    cursor_path: Path | None = None,
    max_queries: int = 8,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Nightly fail-open enrichment: query Wikidata once for new IME/learned terms not yet in gazetteer."""
    vp = vocab_path or (blurt_home() / "dictation" / "vocabulary.json")
    gp = ensure_gazetteer(gazetteer_file)
    cp = cursor_path or (blurt_home() / "run" / "gazetteer-enrich-cursor.json")

    checked: set[str] = set()
    if cp.is_file():
        try:
            checked = set(json.loads(cp.read_text(encoding="utf-8")).get("checked") or [])
        except (OSError, ValueError):
            checked = set()

    existing_gaz = {str(e.get("term") or "").strip().lower() for e in load_gazetteer(gp)}
    candidates: list[str] = []
    if vp.is_file():
        try:
            vdoc = json.loads(vp.read_text(encoding="utf-8"))
            for t in vdoc.get("terms") or []:
                if not isinstance(t, dict) or t.get("state", "active") != "active":
                    continue
                if t.get("source") not in ("ime", "learned"):
                    continue
                term = str(t.get("term") or "").strip()
                low = term.lower()
                if not (2 <= len(term) <= 24) or low in existing_gaz or low in checked:
                    continue
                if _privacy_gate is not None and _privacy_gate.contains_sensitive_text(term):
                    continue
                candidates.append(term)
                if len(candidates) >= max_queries:
                    break
        except (OSError, ValueError):
            candidates = []

    if dry_run or not candidates:
        return {"ok": True, "candidates": candidates, "added": [], "updated": [], "dry_run": dry_run}

    res = enrich_queries_online(candidates, category="entity", path=gp)
    checked.update(c.lower() for c in candidates)
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(
        json.dumps(
            {"checked": sorted(checked), "updated": dt.datetime.now().astimezone().isoformat(timespec="seconds")},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "candidates": candidates,
        "added": res.get("added") or [],
        "updated": res.get("updated") or [],
        "total": res.get("total") or 0,
        "dry_run": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Blurt Proper-Noun Gazetteer & Online Entity Grounding")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="Initialize/upgrade local entity_gazetteer.json with curated seed packs")
    m = sub.add_parser("match", help="Test phonetic entity matching on a dictation sentence")
    m.add_argument("text")
    m.add_argument("--context", default="")
    lk = sub.add_parser("lookup", help="Privacy-gated Wikidata online entity lookup (and optionally --save)")
    lk.add_argument("queries", nargs="+")
    lk.add_argument("--category", default="entity")
    lk.add_argument("--save", action="store_true")
    en = sub.add_parser("enrich-vocab", help="Enrich new IME/learned terms from vocabulary.json via Wikidata")
    en.add_argument("--max-queries", type=int, default=8)
    en.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.cmd == "init":
        p = ensure_gazetteer()
        entries = load_gazetteer(p)
        cats: dict[str, int] = {}
        for e in entries:
            c = str(e.get("category") or "entity")
            cats[c] = cats.get(c, 0) + 1
        print(json.dumps({"ok": True, "path": str(p), "total": len(entries), "categories": cats}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "match":
        hits = match_for_dictation(args.text, args.context)
        print(json.dumps({"ok": True, "hits": hits}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "lookup":
        if args.save:
            print(json.dumps(enrich_queries_online(args.queries, category=args.category), ensure_ascii=False, indent=2))
        else:
            out = {q: lookup_online_entity(q) for q in args.queries}
            print(json.dumps({"ok": True, "results": out}, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "enrich-vocab":
        print(json.dumps(auto_enrich_from_vocab(max_queries=args.max_queries, dry_run=args.dry_run), ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
