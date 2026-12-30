# /// script
# requires-python = ">=3.10"
# ///
"""Bidirectional bridge between Blurt dictation and Leo's local `memfw` memory vault (stdlib-only).

Read direction (`memfw -> Blurt`):
  - `sync_vocab(...)`: scans high-signal project/tool/entity names from `memfw` memories and merges
    them into `$BLURT_HOME/dictation/vocabulary.json` (`source: "memfw"`) without overwriting manual
    or learned user terms.
  - `recall(query, ...)`: read-only two-stage recall via `memfw recall --json`, returning compact
    snippets for full-duplex voice lookup or window-context enrichment.

Write direction (`Blurt -> memfw`, strictly candidate-only — NEVER mutates `memories/` directly):
  - `detect_memory_trigger(text)` + `stage_candidate(...)`: explicit voice commands ("存进记忆：…",
    "记进记忆库：…", "记个待办：…") stage clean Markdown proposals in `<vault>/_candidates/blurt/`.
  - `distill_history(...)`: nocturnal asynchronous pipeline scanning new `history.jsonl` takes ->
    privacy redline filter -> local `SenseNova-Decision-4B` (:8095) 3-way triage -> `M4a qwen3:4b`
    (`light_background` lane via Homelab OS `/mcp`) structured distillation -> `_candidates/blurt/`.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import homelab_route
import vocab_ontology

DEFAULT_MEMFW_BIN = Path.home() / ".local" / "bin" / "memfw"
DEFAULT_VAULTS = (
    Path.home() / ".local" / "share" / "memfw" / "fleet-vault",
    Path.home() / ".local" / "share" / "memfw" / "vault",
)

# Explicit voice prefixes that signal "save this to memory candidates"
# Intentionally requires unambiguous memory/todo phrasing so ordinary chat ("记一下这个号码") isn't hijacked.
MEMORY_TRIGGERS = (
    ("todo", re.compile(r"^\s*(?:帮我)?(?:记个待办|记一下待办|加个待办)[：:，,\s]+(.+)$", re.S)),
    ("memory", re.compile(r"^\s*(?:帮我)?(?:存进记忆库|存进记忆|存入记忆|记进记忆库|存一下记忆)[：:，,\s]+(.+)$", re.S)),
)

# Privacy redline patterns: never distill credentials, OTPs, or sensitive secrets into memfw
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,}|"
    r"验证码|动态码|银行卡|信用卡|身份证号|登录密码|开机密码|口令是|密码是|\b\d{6}\b)"
)
_SENSITIVE_APPS = frozenset({"1password", "keychain access", "钥匙串访问", "bitwarden", "keepassxc", "pass"})

# High-signal technical/project identifiers extracted from memfw titles & backticks
_TERM_RE = re.compile(
    r"\b(?:[A-Za-z]+-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?|"     # Hyphenated tools: MiniCPM-o, Ego-lite (match first!)
    r"[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+|"             # CamelCase: SuperAgent, CrossDesk, LiveDub
    r"[A-Z]{2,}[0-9]+[A-Za-z0-9-]*|"                     # Model/chip IDs: RK3588S, N100, M5, Q4
    r"[A-Z]{3,8})\b"                                      # Acronyms: ASR, LLM, TTS, VAD, MCP, ORCA
)
_STOP_TERMS = frozenset({
    "HTTP", "HTTPS", "JSON", "YAML", "HTML", "CSS", "UTF", "UTC", "ISO", "EOF", "TODO", "NOTE",
    "TRUE", "FALSE", "NULL", "NONE", "INFO", "WARN", "ERROR", "DEBUG", "TEST", "MAIN", "HEAD",
    "README", "INDEX", "DATE", "TIME", "FILE", "PATH", "USER", "HOST", "PORT", "NAME", "TYPE",
    "STATE", "STATUS", "MODE", "DATA", "TEXT", "CODE", "LIST", "ITEM", "AUTO", "SYNC", "DOCS",
    "CHANGELOG", "LICENSE", "MACOS", "LINUX", "WINDOWS", "APPLE", "LOCAL", "CLOUD", "MODEL",
    "SHA", "UUID", "PID", "TTL", "CPU", "GPU", "RAM", "SSD", "API", "CLI", "GUI", "URL", "URI",
    "POST", "GET", "PUT", "DELETE", "PDF", "PNG", "JPG", "CSV", "SQL", "USB", "LAN", "WAN",
    "DNS", "SSH", "TLS", "SSL", "TCP", "UDP", "LOG", "ENV", "TMP", "VAR", "BIN", "SRC", "OUT",
})

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def memfw_bin() -> str | None:
    if env := (os.environ.get("MEMFW_BIN") or "").strip():
        return env if os.path.isfile(env) else None
    if DEFAULT_MEMFW_BIN.is_file():
        return str(DEFAULT_MEMFW_BIN)
    return shutil.which("memfw")


def resolve_vault(vault: str | Path | None = None) -> Path | None:
    if vault:
        p = Path(os.path.expanduser(str(vault)))
        return p if p.is_dir() else None
    if env := (os.environ.get("MEMFW_VAULT") or "").strip():
        p = Path(os.path.expanduser(env))
        if p.is_dir():
            return p
    for cand in DEFAULT_VAULTS:
        if (cand / "memories").is_dir():
            return cand
    for cand in DEFAULT_VAULTS:
        if cand.is_dir():
            return cand
    return None


def audit_log(event: dict[str, Any]) -> None:
    try:
        log_dir = blurt_home() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "memfw_bridge.jsonl"
        rec = {"ts": round(time.time(), 3), **event}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


def is_sensitive_text(text: str, app: str = "") -> bool:
    if (app or "").strip().lower() in _SENSITIVE_APPS:
        return True
    return bool(_SECRET_RE.search(text or ""))


def detect_memory_trigger(text: str) -> tuple[str, str] | None:
    """Return `(kind, content)` if text begins with an explicit memory-capture voice prefix."""
    raw = (text or "").strip()
    if not raw:
        return None
    for kind, pat in MEMORY_TRIGGERS:
        m = pat.match(raw)
        if m:
            body = m.group(1).strip()
            if len(body) >= 4:
                return kind, body
    return None


def _extract_body_snippet(md_path: Path, max_chars: int = 240) -> str:
    try:
        lines = md_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    out: list[str] = []
    in_fm = False
    for idx, line in enumerate(lines):
        s = line.strip()
        if idx == 0 and s == "---":
            in_fm = True
            continue
        if in_fm:
            if s == "---":
                in_fm = False
            continue
        if not s or s.startswith("#"):
            continue
        out.append(s)
        if sum(len(x) for x in out) >= max_chars:
            break
    return " ".join(out)[:max_chars]


def recall(query: str, limit: int = 4, vault: str | Path | None = None, timeout: float = 2.0) -> list[dict[str, Any]]:
    """Read-only two-stage recall against the active `memfw` vault."""
    vpath = resolve_vault(vault)
    mbin = memfw_bin()
    if not vpath or not mbin or not (query or "").strip():
        return []
    try:
        proc = subprocess.run(
            [mbin, "recall", "-r", str(vpath), "--json", "-n", str(max(1, int(limit))), query.strip()],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return []
        data = json.loads(proc.stdout or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        return []

    hits: list[dict[str, Any]] = []
    mem_dir = vpath / "memories"
    for r in (data.get("results") or [])[:limit]:
        mid = str(r.get("id") or "")
        title = str(r.get("title") or mid)
        snippet = ""
        if mid and mem_dir.is_dir():
            cand = mem_dir / f"{mid}.md"
            if cand.is_file():
                snippet = _extract_body_snippet(cand)
        hits.append({
            "id": mid,
            "title": title,
            "score": round(float(r.get("score") or 0.0), 4),
            "snippet": snippet,
        })
    return hits


def extract_vault_terms(vault: Path, min_docs: int = 2, max_terms: int = 80) -> list[tuple[str, int]]:
    """Extract recurring proper technical/project terms from `vault/memories/*.md`."""
    mem_dir = vault / "memories"
    if not mem_dir.is_dir():
        return []
    doc_freq: collections.Counter[str] = collections.Counter()
    canonical: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    for md in mem_dir.glob("*.md"):
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        # Skip automated change-event logs that hold noisy hashes
        head = text[:240]
        if "feedback-change-event-" in head or "change-event" in md.name:
            continue
        # Scan title/frontmatter + backticked spans + first 1500 chars for high signal
        sample = text[:1500]
        seen_in_doc: set[str] = set()
        for tok in _TERM_RE.findall(sample):
            clean = tok.strip("-_")
            if not (2 <= len(clean) <= 28):
                continue
            up = clean.upper()
            if up in _STOP_TERMS or clean.isdigit():
                continue
            # Ignore hex hashes or date-like tokens (e.g. 2026-12-30, deadbeef)
            if re.fullmatch(r"[0-9a-fA-F]{6,}", clean) or re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", clean):
                continue
            low = clean.lower()
            canonical[low][clean] += 1
            if low not in seen_in_doc:
                seen_in_doc.add(low)
                doc_freq[low] += 1

    ranked: list[tuple[str, int]] = []
    for low, cnt in doc_freq.most_common():
        if cnt < min_docs:
            break
        best_spelling = canonical[low].most_common(1)[0][0]
        ranked.append((best_spelling, cnt))
        if len(ranked) >= max_terms:
            break
    return ranked


def sync_vocab(
    vault: str | Path | None = None,
    vocab_path: str | Path | None = None,
    min_docs: int = 3,
    max_terms: int = 60,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Merge high-signal terms from `memfw` into Blurt's `vocabulary.json` (`source: "memfw"`)."""
    vpath = resolve_vault(vault)
    if not vpath:
        return {"ok": False, "error": "memfw vault not found"}
    vp = Path(vocab_path) if vocab_path else (blurt_home() / "dictation" / "vocabulary.json")
    extracted = extract_vault_terms(vpath, min_docs=min_docs, max_terms=max_terms)

    if vp.is_file():
        vocab_data = json.loads(vp.read_text(encoding="utf-8"))
    else:
        vocab_data = {"schema": 3, "terms": []}
    terms_list = vocab_data.setdefault("terms", [])
    existing = {str(t.get("term") or "").strip().lower() for t in terms_list if isinstance(t, dict)}

    now_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    added: list[str] = []
    for term, _cnt in extracted:
        if term.lower() in existing:
            continue
        existing.add(term.lower())
        added.append(term)
        terms_list.append({
            "added": now_iso,
            "hits": 0,
            "seen": 0,
            "sounds_like": [],
            "source": "memfw",
            "state": "active",
            "term": term,
        })

    if not dry_run and added:
        vp.parent.mkdir(parents=True, exist_ok=True)
        if vp.is_file():
            shutil.copy2(vp, vp.with_suffix(".json.bak-memfw"))
        tmp = vp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(vocab_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, vp)
        audit_log({"action": "sync_vocab", "vault": str(vpath), "added": len(added), "sample": added[:10]})

    return {
        "ok": True,
        "vault": str(vpath),
        "vocab_path": str(vp),
        "extracted": len(extracted),
        "added_count": len(added),
        "added": added,
        "dry_run": dry_run,
    }


def _slugify(text: str) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", (text or "").strip()).strip("-")
    return (s[:36] or "note").lower()


def stage_candidate(
    title: str,
    body: str,
    kind: str = "decision_or_pref",
    tags: list[str] | None = None,
    source_app: str = "",
    take_id: str = "",
    vault: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write a staged human-reviewable candidate note into `<vault>/_candidates/blurt/` (NEVER `memories/`)."""
    vpath = resolve_vault(vault)
    if not vpath:
        return {"ok": False, "error": "memfw vault not found"}
    if is_sensitive_text(body, source_app):
        return {"ok": False, "skipped": True, "reason": "sensitive_content"}

    now_utc = dt.datetime.now(dt.timezone.utc)
    day = now_utc.strftime("%Y-%m-%d")
    digest = hashlib.sha256(f"{title}\n{body}".encode("utf-8")).hexdigest()[:8]
    fname = f"{day}-{_slugify(title)}-{digest}.md"
    out_dir = vpath / "_candidates" / "blurt"
    out_path = out_dir / fname

    tag_list = list(dict.fromkeys(["blurt", kind, *(tags or [])]))
    md = (
        f"---\n"
        f"source: blurt\n"
        f"kind: {kind}\n"
        f"status: candidate\n"
        f"generated_at_utc: {now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        f"source_app: {source_app or 'unknown'}\n"
        f"take_id: {take_id or 'manual'}\n"
        f"tags: {json.dumps(tag_list, ensure_ascii=False)}\n"
        f"---\n\n"
        f"# {title.strip()}\n\n"
        f"{body.strip()}\n\n"
        f"> 本文件由 Blurt 语音输入沉淀至 `_candidates/blurt/` 候选区，未经人工确认不会直接写入正式记忆库。\n"
    )
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True, mode=0o750)
        fd = os.open(str(out_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            os.write(fd, md.encode("utf-8"))
        finally:
            os.close(fd)
        audit_log({"action": "stage_candidate", "path": str(out_path), "kind": kind, "take_id": take_id})
    return {"ok": True, "path": str(out_path), "title": title.strip(), "kind": kind, "dry_run": dry_run}


# Deterministic casual-chat filter: skip calling Decision-4B on obvious short chit-chat
_CASUAL_CHAT_RE = re.compile(
    r"^(?:好的|好呀|可以|可以的|没问题|收到|谢谢|行|嗯+|哦+|对的|是的|我知道了|明白了|晚上吃|中午吃|待会儿|等一下|拜拜|再见|辛苦了)"
)
_SIGNAL_WORDS_RE = re.compile(
    r"(?:决定|打算|方案|架构|原则|规范|规则|待办|计划|上线|迁移|切换|优化|踩坑|结论|偏好|配置|端口|模型|项目|记忆|策略|阈值|实测)"
)


def is_obvious_ephemeral_chat(text: str) -> bool:
    """Fast deterministic reject for obvious casual chat so Decision-4B only handles genuine gray-zone takes."""
    s = (text or "").strip()
    if len(s) < 28 and not _SIGNAL_WORDS_RE.search(s):
        return True
    if len(s) < 48 and _CASUAL_CHAT_RE.match(s) and not _SIGNAL_WORDS_RE.search(s):
        return True
    return False


def triage_take(text: str, app: str = "") -> tuple[str, float]:
    """Gray-zone filter via local SenseNova-Decision-4B (:8095): ephemeral_chat | decision_or_pref | idea_or_todo."""
    if is_obvious_ephemeral_chat(text):
        return "ephemeral_chat", 1.0
    state = f"来源应用：{app or '未知'}\n语音口播内容：{text[:600]}"
    qs = {
        "memory_value": {
            "type": "choice",
            "instructions": (
                "判断这段日常语音口播是否包含值得长期沉淀到个人知识记忆库的内容。"
                "日常微信闲聊、寒暄、一次性操作指令、情绪吐槽、碎片短句一律判为 ephemeral_chat；"
                "只有包含明确的技术/生活决策、长期偏好、架构设计、踩坑复盘，或明确待办/项目灵感才保留。"
            ),
            "criteria": {
                "ephemeral_chat": "日常闲聊、一次性对话/指令、无长期沉淀价值",
                "decision_or_pref": "包含长期偏好、架构/技术决策、经验教训或重要事实",
                "idea_or_todo": "包含明确的新想法、项目规划或待办事项",
            },
        }
    }
    res = homelab_route.decide_systemone(state, qs, timeout=2.5)
    if not res:
        return "ephemeral_chat", 0.0
    ans = (res.get("answers") or {}).get("memory_value") or {}
    choice = str(ans.get("choice") or "ephemeral_chat")
    prob = float((ans.get("probabilities") or {}).get(choice) or 0.0)
    return choice, prob


def _distill_with_m4a(text: str, kind: str, app: str = "") -> dict[str, Any]:
    """Stage-2 lightweight distillation routed via Homelab OS `light_background` (M4a qwen3:4b)."""
    dec = homelab_route.route("light_background", caller="blurt-distill", allow_cloud=False)
    sel = dec.get("selected") if isinstance(dec.get("selected"), dict) else {}
    ep = (sel.get("endpoint") or "http://100.94.112.1:11444").rstrip("/")
    model = sel.get("model") or "qwen3:4b"

    prompt = (
        "把下面这段中文口语提炼成一条个人记忆库候选卡片，仅返回 JSON 对象，字段为 title、summary、tags：\n"
        "- title：用口播里的真实关键词起一个 6~18 字的具体标题\n"
        "- summary：1~3 句保留核心事实/决策/数字的摘要，绝不编造\n"
        "- tags：2~4 个简短关键词数组\n"
        f"类别：{kind}\n来源应用：{app or '未知'}\n原文：{text[:800]}"
    )
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        req = urllib.request.Request(
            f"{ep}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with _DIRECT_OPENER.open(req, timeout=12.0) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        content = ((raw.get("message") or {}).get("content") or "").strip()
        parsed = json.loads(content)
        title = str(parsed.get("title") or "").strip()[:40]
        summary = str(parsed.get("summary") or "").strip()
        tags = [str(t).strip() for t in (parsed.get("tags") or []) if str(t).strip()][:5]
        # Reject echoed instruction placeholders from small 4B models
        if any(bad in title for bad in ("不超过", "清晰中文标题", "具体标题", "示例")):
            title = ""
        if not title and summary:
            title = re.split(r"[。！？\n]", summary)[0].strip()[:24]
        if title and summary:
            return {"title": title, "summary": summary, "tags": tags, "model": model, "endpoint": ep}
    except (OSError, ValueError, urllib.error.URLError):
        pass
    # Deterministic fallback when M4a Ollama is offline
    fallback_title = text.strip().splitlines()[0][:24]
    return {"title": fallback_title, "summary": text.strip(), "tags": [], "model": "fallback", "endpoint": ""}


def distill_history(
    since_hours: float = 24.0,
    limit: int = 40,
    min_chars: int = 24,
    confidence_floor: float = 0.75,
    vault: str | Path | None = None,
    history_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Nocturnal async distillation: Blurt `history.jsonl` -> Decision-4B triage -> M4a qwen3:4b -> `_candidates/blurt/`."""
    hp = Path(history_path) if history_path else (blurt_home() / "dictation" / "history.jsonl")
    if not hp.is_file():
        return {"ok": False, "error": f"history not found: {hp}"}

    cursor_path = blurt_home() / "run" / "memfw-distill-cursor.json"
    seen_ids: set[str] = set()
    if not dry_run and cursor_path.is_file():
        try:
            seen_ids = set(json.loads(cursor_path.read_text(encoding="utf-8")).get("seen_ids") or [])
        except (OSError, ValueError):
            seen_ids = set()

    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=since_hours)
    recent: list[dict[str, Any]] = []
    for line in hp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        tid = str(obj.get("id") or "")
        if tid and tid in seen_ids:
            continue
        ts_raw = str(obj.get("t") or "")
        if ts_raw:
            try:
                ts = dt.datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=dt.timezone.utc)
                if ts < cutoff:
                    continue
            except ValueError:
                pass
        recent.append(obj)

    recent = recent[-max(1, int(limit)) :]
    scanned = 0
    skipped_short_or_sensitive = 0
    dropped_chat = 0
    staged: list[dict[str, Any]] = []

    for obj in recent:
        scanned += 1
        tid = str(obj.get("id") or "")
        app = str(obj.get("app") or "")
        txt = str(obj.get("text") or obj.get("polished") or obj.get("raw") or "").strip()
        if len(txt) < min_chars or is_sensitive_text(txt, app):
            skipped_short_or_sensitive += 1
            if tid:
                seen_ids.add(tid)
            continue

        # Explicit voice trigger bypasses triage
        trig = detect_memory_trigger(txt)
        if trig:
            kind, body_txt = trig
            conf = 1.0
        else:
            kind, conf = triage_take(txt, app)
            body_txt = txt
            if kind == "ephemeral_chat" or conf < confidence_floor:
                dropped_chat += 1
                if tid:
                    seen_ids.add(tid)
                continue

        dist = _distill_with_m4a(body_txt, kind, app)
        res = stage_candidate(
            title=dist["title"],
            body=dist["summary"],
            kind=kind,
            tags=dist["tags"],
            source_app=app,
            take_id=tid,
            vault=vault,
            dry_run=dry_run,
        )
        res["confidence"] = round(conf, 3)
        res["distill_model"] = dist["model"]
        staged.append(res)
        if tid:
            seen_ids.add(tid)

    if not dry_run:
        cursor_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep the last 2000 processed take IDs bounded
        cursor_path.write_text(
            json.dumps({"updated_at": round(time.time(), 3), "seen_ids": sorted(seen_ids)[-2000:]}, ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "ok": True,
        "scanned": scanned,
        "skipped_short_or_sensitive": skipped_short_or_sensitive,
        "dropped_chat": dropped_chat,
        "staged_count": len(staged),
        "staged": staged,
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Blurt <-> memfw memory bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-vocab", help="Sync high-signal project/tech terms from memfw into vocabulary.json")
    p_sync.add_argument("--vault", default=None)
    p_sync.add_argument("--min-docs", type=int, default=3)
    p_sync.add_argument("--max-terms", type=int, default=60)
    p_sync.add_argument("--dry-run", action="store_true")

    p_onto = sub.add_parser("sync-ontology", help="Compile read-only Hotword <-> Ontology sidecar index from memfw concepts")
    p_onto.add_argument("--vault", default=None)
    p_onto.add_argument("--vocab-path", default=None)
    p_onto.add_argument("--out", default=None)
    p_onto.add_argument("--dry-run", action="store_true")

    p_rec = sub.add_parser("recall", help="Read-only recall from memfw vault")
    p_rec.add_argument("query")
    p_rec.add_argument("-n", "--limit", type=int, default=4)
    p_rec.add_argument("--vault", default=None)

    p_stage = sub.add_parser("stage", help="Stage a candidate note into _candidates/blurt/")
    p_stage.add_argument("--title", required=True)
    p_stage.add_argument("--body", required=True)
    p_stage.add_argument("--kind", default="decision_or_pref")
    p_stage.add_argument("--app", default="blurt")
    p_stage.add_argument("--vault", default=None)
    p_stage.add_argument("--dry-run", action="store_true")

    p_dist = sub.add_parser("distill-history", help="Triage & distill recent Blurt dictation history into memfw candidates")
    p_dist.add_argument("--hours", type=float, default=24.0)
    p_dist.add_argument("--limit", type=int, default=30)
    p_dist.add_argument("--confidence", type=float, default=0.75)
    p_dist.add_argument("--vault", default=None)
    p_dist.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "sync-vocab":
        res = sync_vocab(vault=args.vault, min_docs=args.min_docs, max_terms=args.max_terms, dry_run=args.dry_run)
        if res.get("ok"):
            vpath = resolve_vault(args.vault)
            vp = Path(res["vocab_path"]) if res.get("vocab_path") else (blurt_home() / "dictation" / "vocabulary.json")
            res["ontology"] = vocab_ontology.compile_ontology_index(vpath, vp, dry_run=args.dry_run)
    elif args.cmd == "sync-ontology":
        vpath = resolve_vault(args.vault)
        vp = Path(os.path.expanduser(args.vocab_path)) if args.vocab_path else (blurt_home() / "dictation" / "vocabulary.json")
        op = Path(os.path.expanduser(args.out)) if args.out else None
        res = vocab_ontology.compile_ontology_index(vpath, vp, out_path=op, dry_run=args.dry_run)
        audit_log({"cmd": "sync_ontology", "concepts": res.get("concepts_total"), "linked": res.get("terms_linked_to_concepts"), "dry_run": args.dry_run})
    elif args.cmd == "recall":
        res = {"ok": True, "query": args.query, "hits": recall(args.query, limit=args.limit, vault=args.vault)}
    elif args.cmd == "stage":
        res = stage_candidate(args.title, args.body, kind=args.kind, source_app=args.app, vault=args.vault, dry_run=args.dry_run)
    else:
        res = distill_history(since_hours=args.hours, limit=args.limit, confidence_floor=args.confidence, vault=args.vault, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
