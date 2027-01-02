# /// script
# requires-python = ">=3.10"
# ///
"""Lightweight Hotword <-> Ontology sidecar for Blurt dictation & asr-mcp (stdlib-only).

Design invariants:
  - Strictly read-only on `vocabulary.json` (never alters upstream BlurtCore schema v3)
    and strictly read-only on `fleet-vault/concepts/` + `fleet-vault/memories/`.
  - Compiles a compact static sidecar `$BLURT_HOME/dictation/ontology_index.json` (schema 1)
    linking active personal vocabulary terms to `memfw` ontology concepts (`oid`, `class`,
    `domains`, 1-hop empirical co-occurrence `neighbors`, and `canonical_oid`).
  - Live dictation lookup is pure in-memory O(1) with mtime caching (< 1 ms, zero SQLite/network IO).
  - Fails open: if `ontology_index.json` does not exist, all helpers return neutral adjustments so
    upstream tests and clean environments behave 100% identically.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

SCHEMA = 1

DEFAULT_DOMAINS: dict[str, dict[str, Any]] = {
    "homelab": {
        "label": "Homelab & Infrastructure",
        "app_hints": ["crossdesk", "tailscale", "royal tsx", "termius", "orbstack", "docker", "utm", "vmware"],
        "title_hints": [
            "homelab", "tailscale", "crossdesk", "openwrt", "istoreos", "fnos", "nas",
            "n100", "m4a", "n305", "nucbox", "r4s", "ha500", "gen8", "raid1", "dhcp", "sing-box",
            "ssh", "软路由", "飞牛", "内网", "节点",
        ],
    },
    "agent_dev": {
        "label": "Agents & Software Engineering",
        "app_hints": [
            "cursor", "visual studio code", "code", "xcode", "antigravity", "conductor",
            "warp", "iterm2", "iterm", "terminal", "ghostty", "zed", "github desktop", "fork",
        ],
        "title_hints": [
            "blurt", "orca", "conductor", "antigravity", "memfw", "codegraph", "claude code",
            "codex", "openclaw", "worktree", "github", "pull request", "pr #", "mcp",
            ".py", ".swift", ".ts", ".tsx", ".go", ".rs", "git ", "pytest", "swift",
        ],
    },
    "ai_models": {
        "label": "AI Models, Speech & ML",
        "app_hints": ["lm studio", "ollama", "jan", "msty", "chatbox"],
        "title_hints": [
            "asr", "llm", "vlm", "mlx", "qwen", "minicpm", "whisper", "ollama", "omlx", "splash", "dflash2",
            "rag", "vad", "tts", "ocr", "embedding", "benchmark", "模型", "语音", "全双工", "微调", "词库",
        ],
    },
    "academic": {
        "label": "Academic Courses & Research",
        "app_hints": ["obsidian", "zotero", "anki", "livedub", "microsoft word", "word", "pages", "preview", "skim"],
        "title_hints": [
            "laeld7711", "ant7511", "7aaox500", "ph5069", "cs329a", "lancaster", "soas", "kcl",
            "aberdeen", "binghamton", "umass", "umgc", "omscs", "dacss", "ssie", "sci-hub",
            "corpus", "linguistics", "anthropology", "ethnography", "syllabus", "reading", "lecture",
            "语料库", "人类学", "论文", "课程", "笔记",
        ],
    },
}

CASUAL_APPS: frozenset[str] = frozenset({
    "wechat", "微信", "messages", "信息", "telegram", "whatsapp", "line", "qq",
    "feishu", "飞书", "lark", "dingtalk", "钉钉", "xiaohongshu", "小红书", "notes", "备忘录",
})

# Fallback entity_type & domains for active terms not yet represented as a concepts/*.md file
_ACADEMIC_COURSE_RE = re.compile(r"^(?:[A-Z]{2,5}\d{3,4}[A-Z]?|\d[A-Z]{3,5}\d{3})$")
_ACADEMIC_UNI_TERMS = frozenset({
    "lancaster", "soas", "kcl", "aberdeen", "binghamton", "umass", "umgc", "omscs", "dacss", "ssie", "sci-hub",
})
_HOMELAB_TERMS = frozenset({
    "homelab", "homelab os", "tailscale", "crossdesk", "fnos", "istoreos", "openwrt", "m5 max", "m4a", "m2", "m5",
    "n305", "nucbox", "r4s", "nas", "ha500", "n100", "vps", "npu", "leo-01", "leo-02", "leo-03",
    "sing-box", "sata", "raid1", "dhcp", "tun", "arm", "ssh", "cuda", "gen8",
})
_AI_MODEL_TERMS = frozenset({
    "qwen", "qwen3-asr", "gemma", "mlx", "deepseek", "gemini", "grok", "kimi", "minimax", "stepfun",
    "bailian", "arkcli", "ollama", "lm studio", "llm", "vlm", "rag", "asr", "ocr", "tts", "longcat",
    "glm", "whisper", "sensevoice", "fun-asr-nano", "openai", "anthropic", "chatgpt", "graph rag",
    "slm", "vad", "react", "qkv", "prefill", "softmax", "langchain", "text-to-sql", "jieba",
    "minicpm-o", "minicpm", "omlx", "sensenova", "splash", "dflash2", "prompt",
})
_AGENT_DEV_TERMS = frozenset({
    "agent", "orca", "antigravity", "conductor", "blurt", "typeless", "claude", "claude code",
    "codex", "codexbar", "cursor", "opencode", "openclaw", "openrouter", "github", "pr", "mcp",
    "codegraph", "memfw", "qmd", "worktree", "tmux", "tui", "super-agent", "multi-agent", "sub-agent",
    "ego-lite", "livedub", "obsidian", "lancedb", "openui", "opencli", "codegeist", "ticket conductor",
    "on-my-behalf", "milvus", "tauri", "cloudflare", "vercel", "databricks", "devpost", "alphacn",
    "opentars", "next.js", "vite", "postgresql", "cli", "api", "prompt", "fleet-memory",
    "knowledge-hub", "agos", "lobsterlab", "memory", "okf", "dsh", "fde", "aipm", "sdd", "prd", "freehand",
})

_CONCEPT_CLASS_DOMAINS: dict[str, list[str]] = {
    "Host": ["homelab"],
    "Agent": ["agent_dev", "ai_models"],
    "Project": ["agent_dev"],
    "Repo": ["agent_dev"],
    "Course": ["academic"],
    "University": ["academic"],
    "Model": ["ai_models"],
    "Tool": ["agent_dev"],
}

_NON_HUMAN_ENTITY_TYPES: frozenset[str] = frozenset({
    "Host", "Infra", "Model", "Tool", "Project", "Repo", "Course", "University", "Agent", "Pet",
})
_VALID_PRONOUNS: frozenset[str] = frozenset({"他", "她", "它"})

_CACHE: dict[str, Any] = {"path": None, "mtime_ns": None, "data": None}
_PRONOUN_CACHE: dict[str, Any] = {"path": None, "mtime_ns": None, "data": {}}


def ontology_file() -> Path:
    try:
        from _common import blurt_home  # noqa: PLC0415
        home = blurt_home()
    except ImportError:
        home = Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))
    return home / "dictation" / "ontology_index.json"


def pronouns_file() -> Path:
    return ontology_file().parent / "pronouns.json"


def load_custom_pronouns(path: Path | None = None) -> dict[str, str]:
    """Read optional `~/.blurt/dictation/pronouns.json` (`{"name": "她" | "他" | "它"}`) with mtime cache."""
    p = path or pronouns_file()
    key = str(p)
    try:
        st = p.stat()
    except OSError:
        if _PRONOUN_CACHE["path"] == key:
            _PRONOUN_CACHE.update(path=key, mtime_ns=None, data={})
        return {}
    if _PRONOUN_CACHE["path"] == key and _PRONOUN_CACHE["mtime_ns"] == st.st_mtime_ns:
        return dict(_PRONOUN_CACHE["data"])
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for name, pron in raw.items():
            n = str(name or "").strip()
            pr = str(pron or "").strip()
            if n and pr in _VALID_PRONOUNS:
                out[n] = pr
    _PRONOUN_CACHE.update(path=key, mtime_ns=st.st_mtime_ns, data=out)
    return dict(out)


def pronoun_hints(
    raw: str,
    context: str = "",
    index: dict[str, Any] | None = None,
    pronouns_path: Path | None = None,
    limit: int = 4,
) -> list[str]:
    """Return compact `["Entity → 它", ...]` hints ONLY when `raw` contains `他/她/它` and a known
    entity from `pronouns.json` or `ontology_index.json` appears in `raw` or `context`."""
    if not raw or not any(p in raw for p in _VALID_PRONOUNS):
        return []
    low_all = unicodedata.normalize("NFKC", f"{context or ''} {raw}").lower()
    hints: list[str] = []
    seen: set[str] = set()

    # 1. Explicit user Person/Pet overrides first (`~/.blurt/dictation/pronouns.json`)
    for name, pron in load_custom_pronouns(pronouns_path).items():
        if _term_in_text(name, low_all):
            k = name.lower()
            if k not in seen:
                seen.add(k)
                hints.append(f"{name} → {pron}")
                if len(hints) >= limit:
                    return hints

    # 2. Ontology entities (e.g. Host/Model/Tool/Project/Person with explicit pronoun)
    idx = index if index is not None else load()
    if idx:
        for tkey, entry in (idx.get("terms") or {}).items():
            if not isinstance(entry, dict):
                continue
            pron = str(entry.get("pronoun") or "").strip()
            if pron not in _VALID_PRONOUNS:
                continue
            term = str(entry.get("term") or tkey)
            if _term_in_text(term, low_all):
                k = term.lower()
                if k not in seen:
                    seen.add(k)
                    hints.append(f"{term} → {pron}")
                    if len(hints) >= limit:
                        return hints
    return hints


def _norm_slug(text: str) -> str:
    return re.sub(r"[\s\-_.·:/]+", "", unicodedata.normalize("NFKC", text or "").lower())


def _term_in_text(term: str, low_text: str) -> bool:
    """Match a term in lowercased text using word boundaries for short ASCII acronyms."""
    if not term or not low_text:
        return False
    low = term.lower()
    if low not in low_text:
        return False
    # Short pure-ASCII tokens (e.g. PR, M5, M2, ARM, TUN, SSH) require token boundaries
    if low.isascii() and len(low) <= 4 and re.fullmatch(r"[a-z0-9]+", low):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", low_text))
    return True


def load(path: Path | None = None) -> dict[str, Any] | None:
    """Load the compiled ontology sidecar with mtime caching; returns None if missing/unreadable."""
    p = path or ontology_file()
    key = str(p)
    try:
        st = p.stat()
    except OSError:
        if _CACHE["path"] == key:
            _CACHE.update(path=key, mtime_ns=None, data=None)
        return None
    if _CACHE["path"] == key and _CACHE["mtime_ns"] == st.st_mtime_ns and _CACHE["data"] is not None:
        return _CACHE["data"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("terms"), dict):
            return None
    except (OSError, ValueError):
        return None
    _CACHE.update(path=key, mtime_ns=st.st_mtime_ns, data=data)
    return data


def detect_active_domains(
    index: dict[str, Any] | None,
    raw: str = "",
    context: str = "",
    app: str = "",
) -> tuple[set[str], set[str], bool]:
    """Infer `(active_domains, anchor_term_keys, is_casual_app)` from utterance, context, and front app."""
    if not index:
        return set(), set(), False

    low_raw = unicodedata.normalize("NFKC", raw or "").lower()
    low_ctx = unicodedata.normalize("NFKC", context or "").lower()
    low_all = f"{low_ctx} {low_raw}".strip()
    low_app = unicodedata.normalize("NFKC", app or "").strip().lower()

    is_casual = any(c in low_app for c in CASUAL_APPS) if low_app else False
    active_domains: set[str] = set()
    anchor_keys: set[str] = set()

    # 1. Domain hints from foreground app & window/text hints
    domains_cfg = index.get("domains") or DEFAULT_DOMAINS
    for dom, cfg in domains_cfg.items():
        if not isinstance(cfg, dict):
            continue
        if low_app and any(h in low_app for h in (cfg.get("app_hints") or ())):
            active_domains.add(dom)
        if low_all and any(_term_in_text(h, low_all) for h in (cfg.get("title_hints") or ())):
            active_domains.add(dom)

    # 2. Anchor terms explicitly mentioned in `raw` or `context`
    terms_map = index.get("terms") or {}
    if low_all:
        for tkey, entry in terms_map.items():
            if not isinstance(entry, dict):
                continue
            term = str(entry.get("term") or tkey)
            if _term_in_text(term, low_all):
                anchor_keys.add(tkey)
                for dom in entry.get("domains") or ():
                    active_domains.add(dom)

    return active_domains, anchor_keys, is_casual


def context_brief(
    raw: str = "",
    context: str = "",
    app: str = "",
    index: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize Stage-1 ASR transcript into clean semantic domain labels (NO raw typo text)
    for Stage-2 context-conditioned re-listening without confirmation-bias anchoring."""
    idx = index if index is not None else load()
    if not idx:
        return {"domains": [], "domain_labels": [], "anchors": []}
    domains, anchors, _ = detect_active_domains(idx, raw=raw, context=context, app=app)
    domains_cfg = idx.get("domains") or DEFAULT_DOMAINS
    labels = [
        str((domains_cfg.get(d) or {}).get("label") or d)
        for d in sorted(domains)
    ]
    terms_map = idx.get("terms") or {}
    anchor_names = sorted({str((terms_map.get(k) or {}).get("term") or k) for k in anchors})
    return {"domains": sorted(domains), "domain_labels": labels, "anchors": anchor_names}


def neighbor_boosts(index: dict[str, Any] | None, anchor_keys: set[str]) -> dict[str, int]:
    """Return `{neighbor_lower: boost}` for 1-hop ontology neighbors of detected anchor terms."""
    if not index or not anchor_keys:
        return {}
    terms_map = index.get("terms") or {}
    boosts: dict[str, int] = {}
    for ak in anchor_keys:
        entry = terms_map.get(ak)
        if not isinstance(entry, dict):
            continue
        for nb in entry.get("neighbors") or ():
            nk = str(nb).strip().lower()
            if nk and nk not in anchor_keys:
                boosts[nk] = max(boosts.get(nk, 0), 3)
    return boosts


def ontology_adjustment(
    index: dict[str, Any] | None,
    term: str,
    active_domains: set[str],
    neighbor_map: dict[str, int],
    is_casual_app: bool,
    direct_score: int,
) -> int:
    """Compute soft additive score adjustment for `dictation_vocab.ranked()`.

    Safety invariant: NEVER penalizes a term that already matched `raw` or `context` (`direct_score > 0`).
    """
    if not index or not term:
        return 0
    tkey = term.lower()
    entry = (index.get("terms") or {}).get(tkey)
    adj = int(neighbor_map.get(tkey, 0))
    if not isinstance(entry, dict):
        return adj

    t_domains = set(entry.get("domains") or ())
    if active_domains:
        if t_domains & active_domains:
            adj += 2
        elif t_domains and direct_score == 0:
            adj -= 2
    elif is_casual_app and direct_score == 0:
        if t_domains & {"homelab", "agent_dev", "ai_models"}:
            adj -= 2
    return adj


def expand_relevant(
    all_terms: list[dict[str, Any]],
    matched: list[dict[str, Any]],
    raw: str = "",
    context: str = "",
    app: str = "",
    index: dict[str, Any] | None = None,
    max_neighbors: int = 6,
) -> list[dict[str, Any]]:
    """Expand `matched` polish candidates with up to `max_neighbors` 1-hop ontology neighbors
    of anchor terms actually present in `raw` or `context`."""
    idx = index if index is not None else load()
    if not idx or not all_terms or max_neighbors <= 0:
        return matched

    _domains, anchors, _casual = detect_active_domains(idx, raw=raw, context=context, app=app)
    if not anchors:
        return matched

    by_lower = {t["term"].lower(): t for t in all_terms if isinstance(t, dict) and t.get("term")}
    already = {t["term"].lower() for t in matched if isinstance(t, dict) and t.get("term")}
    terms_map = idx.get("terms") or {}

    # Prefer anchors that appeared in `raw` itself, then `context`
    low_raw = unicodedata.normalize("NFKC", raw or "").lower()
    ordered_anchors = sorted(
        anchors,
        key=lambda k: (0 if _term_in_text(str((terms_map.get(k) or {}).get("term") or k), low_raw) else 1, k),
    )

    added: list[dict[str, Any]] = []
    for ak in ordered_anchors:
        entry = terms_map.get(ak) or {}
        for nb in entry.get("neighbors") or ():
            nk = str(nb).strip().lower()
            if not nk or nk in already:
                continue
            cand = by_lower.get(nk)
            if cand is not None:
                added.append(cand)
                already.add(nk)
                if len(added) >= max_neighbors:
                    return list(matched) + added
    return list(matched) + added


# ------------------------------------------------------------------ compiler (memfw concepts + memories -> sidecar)

def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Minimal stdlib YAML frontmatter parser for `fleet-vault/concepts/**/*.md`."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, Any] = {}
    cur_list_key: str | None = None
    end_idx = 0
    for i in range(1, len(lines)):
        line = lines[i]
        s = line.strip()
        if s == "---":
            end_idx = i + 1
            break
        if not s or s.startswith("#"):
            continue
        if s.startswith("- ") and cur_list_key:
            val = s[2:].strip().strip("'\"")
            if val:
                meta.setdefault(cur_list_key, []).append(val)
            continue
        if ":" in line:
            k, _, v = line.partition(":")
            key = k.strip()
            val = v.strip()
            cur_list_key = None
            if not val:
                meta[key] = []
                cur_list_key = key
            elif val == "[]":
                meta[key] = []
            elif val.lower() in ("null", "none", "~"):
                meta[key] = None
            else:
                meta[key] = val.strip("'\"")
    body = "\n".join(lines[end_idx:]).strip()
    return meta, body


def _load_concepts(vault: Path | None) -> dict[str, dict[str, Any]]:
    """Read `vault/concepts/**/*.md` into `{oid: concept_dict}`."""
    if not vault:
        return {}
    cdir = vault / "concepts"
    if not cdir.is_dir():
        return {}
    concepts: dict[str, dict[str, Any]] = {}
    for md in sorted(cdir.rglob("*.md")):
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        meta, body = _parse_frontmatter(text)
        oid = str(meta.get("oid") or "").strip()
        cls = str(meta.get("class") or md.parent.name).strip()
        pref = str(meta.get("pref_label") or md.stem).strip()
        if not oid:
            oid = f"{cls.lower()}:{md.stem.lower()}"
        alt = [str(x).strip() for x in (meta.get("alt_labels") or []) if str(x).strip()]
        same_as = [str(x).strip() for x in (meta.get("same_as") or []) if str(x).strip()]
        status = str(meta.get("status") or "active").strip()
        merged_into = meta.get("merged_into")
        merged_into = str(merged_into).strip() if merged_into else None
        raw_pron = str(meta.get("pronoun") or "").strip()
        pronoun = raw_pron if raw_pron in _VALID_PRONOUNS else ("它" if cls in _NON_HUMAN_ENTITY_TYPES else None)

        domains = list(_CONCEPT_CLASS_DOMAINS.get(cls, ["agent_dev"]))
        low_body = f"{pref} {' '.join(alt)} {body}".lower()
        if any(w in low_body for w in ("nas", "tailscale", "homelab", "openwrt", "fnos", "crossdesk", "软路由")):
            if "homelab" not in domains:
                domains.append("homelab")
        if any(w in low_body for w in ("lancaster", "corpus", "soas", "anthropology", "语料库", "人类学", "lancsbox")):
            if "academic" not in domains:
                domains.append("academic")
        if any(w in low_body for w in ("asr", "llm", "mlx", "model", "模型", "语音", "ollama")):
            if "ai_models" not in domains:
                domains.append("ai_models")

        concepts[oid] = {
            "oid": oid,
            "class": cls,
            "pref_label": pref,
            "alt_labels": alt,
            "same_as": same_as,
            "status": status,
            "merged_into": merged_into,
            "pronoun": pronoun,
            "domains": domains,
            "terms": [],
            "neighbors": [],
        }
    return concepts


def _classify_term_fallback(term: str) -> tuple[str, list[str]]:
    low = term.lower()
    if low in _ACADEMIC_UNI_TERMS:
        return "University", ["academic"]
    domains: list[str] = []
    etype = "Concept"
    if low in _HOMELAB_TERMS:
        domains.append("homelab")
        etype = "Host" if re.fullmatch(r"(?:m[245](?:\s*max|a)?|n\d{3}|r4s|ha500|gen8|nucbox|leo-\d{2})", low) else "Infra"
    if low in _AI_MODEL_TERMS:
        domains.append("ai_models")
        if etype == "Concept":
            etype = "Model"
    if low in _AGENT_DEV_TERMS:
        domains.append("agent_dev")
        if etype == "Concept":
            etype = "Tool"
    if not domains and _ACADEMIC_COURSE_RE.fullmatch(term):
        return "Course", ["academic"]
    if not domains:
        domains = ["agent_dev"]
    return etype, domains


def _mine_cooccurrence(
    vault: Path | None,
    active_terms: list[str],
    term_domains: dict[str, list[str]],
    max_neighbors: int = 6,
) -> dict[str, list[str]]:
    """Mine 1-hop term co-occurrence neighbors from `vault/memories/*.md`."""
    if not vault or not active_terms:
        return {}
    mem_dir = vault / "memories"
    if not mem_dir.is_dir():
        return {}

    # Pre-compile boundary patterns for short ASCII terms once
    patterns: list[tuple[str, str, re.Pattern[str] | None]] = []
    for t in active_terms:
        low = t.lower()
        pat = (
            re.compile(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])")
            if (low.isascii() and len(low) <= 4 and re.fullmatch(r"[a-z0-9]+", low))
            else None
        )
        patterns.append((t, low, pat))

    co: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for md in mem_dir.glob("*.md"):
        if "change-event" in md.name:
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")[:2500]
        except OSError:
            continue
        if "feedback-change-event-" in text[:240]:
            continue
        low_doc = unicodedata.normalize("NFKC", text).lower()
        found: list[str] = []
        for orig, low, pat in patterns:
            if low in low_doc and (pat is None or pat.search(low_doc)):
                found.append(orig)
        if len(found) < 2 or len(found) > 25:
            continue
        for i, a in enumerate(found):
            da = set(term_domains.get(a.lower()) or ())
            for b in found[i + 1:]:
                db = set(term_domains.get(b.lower()) or ())
                w = 2 if (da & db) else 1
                co[a.lower()][b] += w
                co[b.lower()][a] += w

    out: dict[str, list[str]] = {}
    for t in active_terms:
        k = t.lower()
        top = [nb for nb, score in co[k].most_common(max_neighbors) if score >= 2]
        out[k] = top
    return out


def compile_ontology_index(
    vault: Path | None,
    vocab_path: Path,
    out_path: Path | None = None,
    dry_run: bool = False,
    max_neighbors: int = 6,
) -> dict[str, Any]:
    """Compile `~/.blurt/dictation/ontology_index.json` from `fleet-vault/concepts` + `vocabulary.json`."""
    target = out_path or (vocab_path.parent / "ontology_index.json")
    if not vocab_path.is_file():
        return {"ok": False, "error": f"vocabulary.json not found: {vocab_path}"}
    try:
        vdoc = json.loads(vocab_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"failed to read vocabulary.json: {exc}"}

    active_entries = [
        t for t in (vdoc.get("terms") or [])
        if isinstance(t, dict) and str(t.get("state") or "active").lower() == "active" and str(t.get("term") or "").strip()
    ]
    active_terms = [str(t["term"]).strip() for t in active_entries]
    hits_by_low = {str(t["term"]).strip().lower(): int(t.get("hits") or 0) for t in active_entries}

    concepts = _load_concepts(vault)
    # Build slug -> concept lookup (preferring active concepts over retired if collision, except exact match)
    slug_to_oids: dict[str, list[str]] = collections.defaultdict(list)
    for oid, c in concepts.items():
        candidates = [c["pref_label"], oid.split(":", 1)[-1], *c["alt_labels"]]
        for label in candidates:
            sl = _norm_slug(label)
            if sl and oid not in slug_to_oids[sl]:
                slug_to_oids[sl].append(oid)

    terms_index: dict[str, dict[str, Any]] = {}
    term_domains: dict[str, list[str]] = {}
    linked_concepts = 0

    for term in active_terms:
        low = term.lower()
        sl = _norm_slug(term)
        oids = slug_to_oids.get(sl) or []
        chosen: dict[str, Any] | None = None
        if oids:
            # Prefer exact pref_label match, then Project/Host/Agent over Repo
            prio = {"Host": 0, "Agent": 1, "Project": 2, "Course": 2, "Repo": 3}
            oids_sorted = sorted(
                oids,
                key=lambda o: (
                    0 if concepts[o]["pref_label"].lower() == low else 1,
                    0 if concepts[o]["status"] == "active" else 1,
                    prio.get(concepts[o]["class"], 9),
                    o,
                ),
            )
            chosen = concepts[oids_sorted[0]]

        fb_type, fb_domains = _classify_term_fallback(term)
        if chosen is not None:
            linked_concepts += 1
            domains = list(dict.fromkeys([*chosen["domains"], *fb_domains]))
            canonical_oid = chosen["merged_into"] or chosen["oid"]
            pronoun = chosen.get("pronoun") or ("它" if chosen["class"] in _NON_HUMAN_ENTITY_TYPES else None)
            terms_index[low] = {
                "term": term,
                "oid": chosen["oid"],
                "canonical_oid": canonical_oid,
                "entity_type": chosen["class"],
                "pronoun": pronoun,
                "domains": domains,
                "status": chosen["status"],
                "neighbors": [],
            }
            if term not in chosen["terms"]:
                chosen["terms"].append(term)
        else:
            pronoun = "它" if fb_type in _NON_HUMAN_ENTITY_TYPES else None
            terms_index[low] = {
                "term": term,
                "oid": None,
                "canonical_oid": None,
                "entity_type": fb_type,
                "pronoun": pronoun,
                "domains": fb_domains,
                "status": "active",
                "neighbors": [],
            }
        term_domains[low] = terms_index[low]["domains"]

    # Empirical 1-hop neighbors from memories, supplemented by same-domain peers for sparse domains (e.g. academic)
    co_neighbors = _mine_cooccurrence(vault, active_terms, term_domains, max_neighbors=max_neighbors)
    by_domain: dict[str, list[str]] = collections.defaultdict(list)
    for t in active_terms:
        for d in term_domains[t.lower()]:
            by_domain[d].append(t)
    for d in by_domain:
        by_domain[d].sort(key=lambda x: (-hits_by_low.get(x.lower(), 0), x.lower()))

    # Academic pair hints (university <-> course)
    academic_pairs = {
        "lancaster": ["LAELD7711", "SOAS", "KCL", "Aberdeen"],
        "laeld7711": ["Lancaster", "Obsidian", "ANT7511"],
        "soas": ["ANT7511", "Lancaster", "KCL"],
        "ant7511": ["SOAS", "Obsidian", "LAELD7711"],
        "kcl": ["7AAOX500", "Lancaster", "SOAS"],
        "7aaox500": ["KCL", "Obsidian"],
        "aberdeen": ["PH5069", "Lancaster"],
        "ph5069": ["Aberdeen", "Obsidian"],
        "binghamton": ["SSIE", "UMass", "OMSCS"],
        "ssie": ["Binghamton", "DACSS"],
        "umass": ["DACSS", "Binghamton"],
        "dacss": ["UMass", "OMSCS"],
    }
    active_by_low = {t.lower(): t for t in active_terms}

    for term in active_terms:
        k = term.lower()
        nbs = list(co_neighbors.get(k) or [])
        for pair_nb in academic_pairs.get(k, ()):
            canon = active_by_low.get(pair_nb.lower())
            if canon and canon != term and canon not in nbs:
                nbs.append(canon)
        # If still sparse (< 3 neighbors), backfill top peers from primary domain
        if len(nbs) < 3 and term_domains[k]:
            prim = term_domains[k][0]
            for peer in by_domain.get(prim, ()):
                if peer != term and peer not in nbs:
                    nbs.append(peer)
                    if len(nbs) >= min(4, max_neighbors):
                        break
        terms_index[k]["neighbors"] = nbs[:max_neighbors]
        oid = terms_index[k].get("oid")
        if oid and oid in concepts:
            for nb in terms_index[k]["neighbors"]:
                if nb not in concepts[oid]["neighbors"] and len(concepts[oid]["neighbors"]) < max_neighbors:
                    concepts[oid]["neighbors"].append(nb)

    payload = {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "vault": str(vault) if vault else None,
        "domains": DEFAULT_DOMAINS,
        "concepts": concepts,
        "terms": terms_index,
    }

    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        _CACHE.update(path=None, mtime_ns=None, data=None)

    domain_counts = collections.Counter(d for entry in terms_index.values() for d in entry["domains"])
    return {
        "ok": True,
        "output": str(target),
        "vault": str(vault) if vault else None,
        "concepts_total": len(concepts),
        "terms_total": len(terms_index),
        "terms_linked_to_concepts": linked_concepts,
        "domain_counts": dict(sorted(domain_counts.items())),
        "dry_run": dry_run,
    }
