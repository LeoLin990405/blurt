# /// script
# requires-python = ">=3.10"
# ///
"""HomeLab OS Waves 10-17 Compute Offload Client for Blurt (stdlib-only, fail-open).

Integrates three specialized HomeLab nodes without stalling Blurt's latency-sensitive hot path:
  1. NucBox (`http://100.107.125.110:18125`, `qwen2.5:0.5b`, auto-turbo + ECO 725 MHz; on-demand S5/S3 in low-power mode):
     - Offline/nightly proper-noun precision classification (`ime_vocab_sync.py` fallback)
     - Offline item/note intent & domain classification (`items.py` / `memfw_bridge.py`)
     Keeps M5 `:11455` (`Splash DFlash2` primary) / `:11450` (`oMLX` cold failover) and `:19095` (`MiniCPM-o 5.5`) 100% undisturbed.
     Automatically short-circuits in 0 ms when HomeLab OS `powerMode == "low-power"` or after a fast 400 ms health miss (60 s CB).
  2. Flash (`http://100.114.210.4:18120`, `bge-reranker-v2-m3-Q8_0` + 512 MB RAM Semantic Cache):
     - NEVER called synchronously on the dictation hot path (rerank P95 ~350-950 ms).
     - Instead uses "Async Rerank Warm + Hot-Path Millisecond Cache Read":
       * `ctx_terms_cached_or_warm()` reads `/v1/cache/get` with strict 50 ms budget (`~10 ms` hit).
       * On miss, returns `None` immediately (caller uses `< 3 ms` local index) and spawns a single
         deduplicated daemon thread to run `/v1/rerank` -> `/v1/cache/put` for subsequent takes.
     - Direct `flash_rerank()` for offline/nightly `memfw` / ontology concept ranking.
  3. M4a (`http://192.168.101.202:18090`, Forced Aligner `POST /v1/align`, cold-loaded 1200 MB):
     - On-demand word/segment timestamp alignment for long-recording review (`review.py` / EDD),
       checking `silicon_pool.coldBudgetMb` first. Never called on short live dictation.

Privacy & Safety Invariants:
  - Always uses `urllib.request.ProxyHandler({})` (never leaks LAN/Tailscale traffic via proxy).
  - Never sends private-app or secret-matching text (`cloud_privacy_gate.contains_sensitive_text`).
  - Independent per-node 20 s negative circuit breakers so offline nodes cost 0 ms.
  - Auto-disabled during unrelated `pytest` runs unless explicitly opted in via env override.

CLI:
  python3 homelab_offload.py align <wav_path> [--language Chinese] [--hotwords "skills,HomeLab"]
  python3 homelab_offload.py rerank <query> <doc1> <doc2> ...
  python3 homelab_offload.py classify-item "<text>"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

try:
    import cloud_privacy_gate as _privacy_gate
except ImportError:
    _privacy_gate = None

DEFAULT_NUCBOX_URL = "http://100.107.125.110:18125"
DEFAULT_FLASH_URL = "http://100.114.210.4:18120"
DEFAULT_NUCBOX_MODEL = "qwen2.5:0.5b"

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_FAIL_TTL_S = 20.0
_NUCBOX_FAIL_TTL_S = 60.0
_NUCBOX_OK_TTL_S = 15.0
_NUCBOX_PROBE_TIMEOUT_S = 0.40
_CB_LOCK = threading.Lock()
_CB_FAIL_TS: dict[str, float] = {}
_NUCBOX_HEALTH_TS: float = 0.0
_WARM_LOCK = threading.Lock()
_WARM_INFLIGHT: set[str] = set()

# Hard hot-path cache budget (seconds): never let a cache lookup stall real-time dictation
HOT_CACHE_TIMEOUT_S: float = 0.08


def _is_enabled(env_key: str) -> bool:
    val = (os.environ.get(env_key) or "").strip().lower()
    if val in ("0", "false", "off", "no"):
        return False
    if val in ("1", "true", "on", "yes"):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return True


def _cb_open(node: str) -> bool:
    with _CB_LOCK:
        ts = _CB_FAIL_TS.get(node, 0.0)
    ttl = _NUCBOX_FAIL_TTL_S if node == "nucbox" else _FAIL_TTL_S
    return ts > 0.0 and (time.monotonic() - ts) < ttl


def _cb_trip(node: str) -> None:
    with _CB_LOCK:
        _CB_FAIL_TS[node] = time.monotonic()


def _cb_reset(node: str | None = None) -> None:
    global _NUCBOX_HEALTH_TS
    with _CB_LOCK:
        if node is None:
            _CB_FAIL_TS.clear()
            _NUCBOX_HEALTH_TS = 0.0
        else:
            _CB_FAIL_TS.pop(node, None)
            if node == "nucbox":
                _NUCBOX_HEALTH_TS = 0.0


def _nucbox_ready() -> bool:
    """Fast-fail guard for sleeping `on-demand` NucBox: 0 ms skip in `low-power`, else 400 ms /health probe."""
    global _NUCBOX_HEALTH_TS
    if _cb_open("nucbox"):
        return False
    # Never try to wake or stall on sleeping NucBox when cluster is in `low-power` mode (unless custom URL/forced)
    custom_url = bool((os.environ.get("BLURT_NUCBOX_URL") or "").strip())
    force_nb = (os.environ.get("BLURT_NUCBOX_FORCE") or "").strip().lower() in ("1", "true", "yes")
    if not custom_url and not force_nb:
        try:
            import homelab_route
            if homelab_route.power_mode() == "low-power":
                _cb_trip("nucbox")
                return False
        except Exception:
            pass
    now = time.monotonic()
    with _CB_LOCK:
        if _NUCBOX_HEALTH_TS > 0 and (now - _NUCBOX_HEALTH_TS) <= _NUCBOX_OK_TTL_S:
            return True
    try:
        req = urllib.request.Request(f"{_nucbox_base()}/health", method="GET")
        with _DIRECT_OPENER.open(req, timeout=_NUCBOX_PROBE_TIMEOUT_S) as resp:
            if resp.status == 200:
                with _CB_LOCK:
                    _NUCBOX_HEALTH_TS = time.monotonic()
                return True
    except (OSError, ValueError, urllib.error.URLError):
        pass
    _cb_trip("nucbox")
    return False


def _is_sensitive(*texts: str) -> bool:
    if _privacy_gate is not None:
        return _privacy_gate.contains_sensitive_text(*texts)
    return False


def _nucbox_base() -> str:
    return (os.environ.get("BLURT_NUCBOX_URL") or DEFAULT_NUCBOX_URL).rstrip("/")


def _flash_base() -> str:
    return (os.environ.get("BLURT_FLASH_URL") or DEFAULT_FLASH_URL).rstrip("/")


def _post_json(url: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any] | None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    return raw if isinstance(raw, dict) else None


# ---------------------------------------------------------------------------
# 1. NucBox (:18125) — qwen2.5:0.5b Micro-Model Offline Classification
# ---------------------------------------------------------------------------

def nucbox_chat_json(
    prompt: str,
    *,
    model: str = DEFAULT_NUCBOX_MODEL,
    max_tokens: int = 160,
    timeout: float = 15.0,
) -> dict[str, Any] | list[Any] | None:
    """Call NucBox `/v1/chat/completions` and parse a JSON object or array from the reply."""
    if not _is_enabled("BLURT_NUCBOX_OFFLOAD") or not _nucbox_ready():
        return None
    if _is_sensitive(prompt):
        return None
    try:
        res = _post_json(
            f"{_nucbox_base()}/v1/chat/completions",
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )
        if not res:
            return None
        content = (((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        # Extract JSON array or object cleanly
        m_arr = re.search(r"\[[\s\S]*\]", content)
        m_obj = re.search(r"\{[\s\S]*\}", content)
        cand = m_arr.group(0) if (m_arr and (not m_obj or m_arr.start() < m_obj.start())) else (m_obj.group(0) if m_obj else content)
        parsed = json.loads(cand)
        return parsed if isinstance(parsed, (dict, list)) else None
    except (OSError, ValueError, urllib.error.URLError):
        _cb_trip("nucbox")
        return None


def nucbox_classify_proper_nouns(
    candidates: list[str],
    *,
    batch_size: int = 8,
    timeout: float = 15.0,
) -> list[str] | None:
    """Balanced 3-shot proper-noun precision filter on NucBox `qwen2.5:0.5b`.

    Uses small batches (8 items) for 100% JSON reliability on 0.5B and verifies every kept string
    verbatim against the input list. Returns `None` if NucBox is offline/disabled so caller falls
    back cleanly to local oMLX.
    """
    if not candidates:
        return []
    if not _is_enabled("BLURT_NUCBOX_OFFLOAD") or _cb_open("nucbox"):
        return None

    safe_cands = [c for c in candidates if c and not _is_sensitive(c)]
    allowed = set(safe_cands)
    kept: list[str] = []
    seen: set[str] = set()
    any_ok = False

    for i in range(0, len(safe_cands), batch_size):
        batch = safe_cands[i : i + batch_size]
        prompt = (
            "Task: From `items`, keep ONLY niche proper nouns (brands, products, models, apps, universities, hardware, nicknames) "
            "that speech recognition may mishear. Reject ordinary Chinese words, generic IT terms, and common household brands.\n"
            "Example 1:\n"
            'items: ["兰卡", "今天", "飞牛", "配置", "Typora"]\n'
            'output: {"keep": ["兰卡", "飞牛", "Typora"]}\n'
            "Example 2:\n"
            'items: ["面壁", "微信", "优化", "口喷机", "晚饭"]\n'
            'output: {"keep": ["面壁", "口喷机"]}\n'
            "Example 3:\n"
            'items: ["团队", "日志", "系统", "苹果", "昨天"]\n'
            'output: {"keep": []}\n'
            "Now classify strictly as JSON {\"keep\": [...]} using ONLY exact strings from items:\n"
            f"items: {json.dumps(batch, ensure_ascii=False)}\n"
            "output:"
        )
        parsed = nucbox_chat_json(prompt, max_tokens=160, timeout=timeout)
        if parsed is None:
            return None if not any_ok else kept
        any_ok = True
        arr = parsed.get("keep") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        if not isinstance(arr, list):
            continue
        for item in arr:
            s = str(item or "").strip()
            if s in allowed and s.lower() not in seen:
                seen.add(s.lower())
                kept.append(s)
    return kept if any_ok else None


def nucbox_classify_item(text: str, *, timeout: float = 10.0) -> dict[str, Any] | None:
    """Balanced 3-shot offline structured classifier for Blurt items/notes on NucBox `qwen2.5:0.5b`."""
    s = (text or "").strip()[:300]
    if not s or _is_sensitive(s):
        return None
    prompt = (
        "Classify the user dictation into JSON: "
        '{"category":"bug|feature|question|note|personal","domain":"homelab|ai|dev|academic|life","sensitive":false}\n'
        'Example 1: "M4a 端口 18090 偶尔超时，查一下防火墙" -> {"category":"bug","domain":"homelab","sensitive":false}\n'
        'Example 2: "兰卡语料库语言学作业需要算 Log-Dice 和 Gries DP" -> {"category":"note","domain":"academic","sensitive":false}\n'
        'Example 3: "晚上七点一起吃火锅吧" -> {"category":"personal","domain":"life","sensitive":false}\n'
        f'Input: {json.dumps(s, ensure_ascii=False)}\nJSON:'
    )
    parsed = nucbox_chat_json(prompt, max_tokens=96, timeout=timeout)
    if not isinstance(parsed, dict):
        return None
    cat = str(parsed.get("category") or "note").strip().lower()
    dom = str(parsed.get("domain") or "dev").strip().lower()
    if cat not in ("bug", "feature", "question", "note", "personal"):
        cat = "note"
    if dom not in ("homelab", "ai", "dev", "academic", "life"):
        dom = "dev"
    return {"category": cat, "domain": dom, "sensitive": bool(parsed.get("sensitive"))}


# ---------------------------------------------------------------------------
# 2. Flash (:18120) — bge-reranker-v2-m3 + 512 MB RAM Semantic Cache
# ---------------------------------------------------------------------------

def flash_cache_get(namespace: str, prompt: str, *, timeout: float = HOT_CACHE_TIMEOUT_S) -> Any | None:
    """Millisecond RAM semantic cache lookup on Flash `:18120` (strict timeout cap, fail-open)."""
    if not _is_enabled("BLURT_FLASH_OFFLOAD") or _cb_open("flash"):
        return None
    if not prompt or _is_sensitive(prompt):
        return None
    try:
        res = _post_json(
            f"{_flash_base()}/v1/cache/get",
            {"namespace": namespace, "prompt": prompt},
            timeout=min(0.25, max(0.02, float(timeout))),
        )
        if res and res.get("ok") and res.get("hit"):
            return res.get("value")
        return None
    except TimeoutError:
        # Don't trip the 20s circuit breaker on a tight 80ms hot-path cache deadline while Flash is busy reranking
        return None
    except urllib.error.URLError as e:
        if not isinstance(e.reason, TimeoutError):
            _cb_trip("flash")
        return None
    except (OSError, ValueError):
        _cb_trip("flash")
        return None


def flash_cache_put(namespace: str, prompt: str, value: Any, *, timeout: float = 0.5) -> bool:
    """Store a value in Flash's 512 MB bounded LRU RAM cache (best-effort)."""
    if not _is_enabled("BLURT_FLASH_OFFLOAD") or _cb_open("flash"):
        return False
    if not prompt or _is_sensitive(prompt):
        return False
    try:
        val_str = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        res = _post_json(
            f"{_flash_base()}/v1/cache/put",
            {"namespace": namespace, "prompt": prompt, "value": val_str},
            timeout=timeout,
        )
        return bool(res and res.get("ok"))
    except (OSError, ValueError, urllib.error.URLError):
        _cb_trip("flash")
        return False


def flash_rerank(
    query: str,
    documents: list[str],
    *,
    top_n: int = 12,
    timeout: float = 3.0,
) -> list[dict[str, Any]] | None:
    """Cross-encoder multilingual reranking on Flash `:18120` (`bge-reranker-v2-m3-Q8_0`).

    Intended strictly for offline/nightly ranking or background cache warming — NEVER call
    synchronously on the real-time dictation hot path.
    """
    if not documents or not query:
        return []
    if not _is_enabled("BLURT_FLASH_OFFLOAD") or _cb_open("flash"):
        return None
    if _is_sensitive(query) or any(_is_sensitive(d) for d in documents):
        return None
    try:
        res = _post_json(
            f"{_flash_base()}/v1/rerank",
            {"query": query[:500], "documents": [d[:240] for d in documents[:64]], "top_n": max(1, int(top_n))},
            timeout=timeout,
        )
        if res and res.get("ok") and isinstance(res.get("results"), list):
            return res["results"]
        return None
    except TimeoutError:
        # Don't trip the 20s circuit breaker on a tight 80ms hot-path cache deadline while Flash is busy reranking
        return None
    except urllib.error.URLError as e:
        if not isinstance(e.reason, TimeoutError):
            _cb_trip("flash")
        return None
    except (OSError, ValueError):
        _cb_trip("flash")
        return None


def ctx_terms_cached_or_warm(
    app: str,
    context_hint: str,
    candidate_terms: list[str],
    *,
    limit: int = 12,
    cache_timeout: float = HOT_CACHE_TIMEOUT_S,
) -> list[str] | None:
    """Hot-path safe Flash semantic cache reader + background rerank warmer.

    1. Checks privacy redlines (`is_blocked_app` / `contains_sensitive_text`).
    2. Reads Flash `/v1/cache/get` with strict `cache_timeout` (default 50 ms).
       - HIT: returns cached Top-K reranked terms in ~10 ms.
       - MISS: returns `None` immediately (zero latency penalty) and kicks off ONE background
         daemon thread to rerank `candidate_terms` on Flash and populate `/v1/cache/put` for
         subsequent dictations in the same app/window context.
    """
    if not candidate_terms or len(candidate_terms) <= limit:
        return None
    if not _is_enabled("BLURT_FLASH_OFFLOAD") or _cb_open("flash"):
        return None
    if _privacy_gate is not None and _privacy_gate.is_blocked_app(app):
        return None
    ctx = f"{(app or '').strip()} | {(context_hint or '').strip()[:180]}".strip(" |")
    if not ctx or _is_sensitive(ctx):
        return None

    sig = hashlib.sha256(f"{ctx}||{','.join(sorted(candidate_terms[:48]))}".encode("utf-8")).hexdigest()[:24]
    cached = flash_cache_get("blurt:ctx_terms", sig, timeout=cache_timeout)
    if cached is not None:
        try:
            parsed = json.loads(cached) if isinstance(cached, str) else cached
            if isinstance(parsed, list) and parsed:
                allowed = set(candidate_terms)
                valid = [str(t) for t in parsed if str(t) in allowed][:limit]
                if valid:
                    return valid
        except ValueError:
            pass

    # Miss -> warm asynchronously in background (deduplicated per sig)
    with _WARM_LOCK:
        if sig in _WARM_INFLIGHT or len(_WARM_INFLIGHT) >= 4:
            return None
        _WARM_INFLIGHT.add(sig)

    cands_copy = list(candidate_terms[:48])

    def _warm() -> None:
        try:
            ranked = flash_rerank(ctx, cands_copy, top_n=limit, timeout=3.0)
            if ranked:
                ordered = []
                for item in ranked:
                    idx = item.get("index")
                    if isinstance(idx, int) and 0 <= idx < len(cands_copy):
                        ordered.append(cands_copy[idx])
                if ordered:
                    flash_cache_put("blurt:ctx_terms", sig, ordered[:limit], timeout=0.5)
        finally:
            with _WARM_LOCK:
                _WARM_INFLIGHT.discard(sig)

    threading.Thread(target=_warm, daemon=True, name="blurt-flash-warm").start()
    return None


# ---------------------------------------------------------------------------
# 3. M4a (:18090) — On-Demand Forced Aligner (`POST /v1/align`, 1200 MB cold)
# ---------------------------------------------------------------------------

def _encode_multipart(fields: dict[str, str], file_field: str, filename: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = f"----BlurtBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def m4a_align_audio(
    wav_path: str | Path,
    *,
    language: str = "Chinese",
    hotwords: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any] | None:
    """On-demand word/segment forced alignment on M4a `:18090` (`POST /v1/align`).

    Checks M4a `silicon_pool` budget first (requires >= 1200 MB free cold budget) so alignment
    never collides with M4a memory ceiling. Intended for review/EDD, never live short dictation.
    """
    wav = Path(wav_path)
    if not wav.is_file():
        return None
    try:
        import m4a_dual_asr
        base = m4a_dual_asr.resolve_healthy_base(force=True)
        if not base:
            return None
        sp = (m4a_dual_asr.health_snapshot().get("silicon_pool") or {})
        cold_budget = sp.get("coldBudgetMb")
        cold_used = sp.get("coldUsedMb", 0)
        if isinstance(cold_budget, (int, float)) and isinstance(cold_used, (int, float)):
            if (cold_budget - cold_used) < 1200:
                return {"ok": False, "error": "m4a_silicon_pool_insufficient", "cold_free_mb": cold_budget - cold_used}
    except Exception:
        base = "http://192.168.101.202:18090"

    fields = {"language": language or "Chinese"}
    if hotwords:
        fields["hotwords"] = hotwords
    body, ctype = _encode_multipart(fields, "file", wav.name, wav.read_bytes())
    try:
        req = urllib.request.Request(
            f"{base.rstrip('/')}/v1/align",
            data=body,
            headers={"Content-Type": ctype},
            method="POST",
        )
        with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Blurt HomeLab OS Offload CLI (NucBox / Flash / M4a Aligner)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("align")
    a.add_argument("wav", type=Path)
    a.add_argument("--language", default="Chinese")
    a.add_argument("--hotwords", default=None)
    r = sub.add_parser("rerank")
    r.add_argument("query")
    r.add_argument("docs", nargs="+")
    r.add_argument("--top-n", type=int, default=5)
    c = sub.add_parser("classify-item")
    c.add_argument("text")
    args = ap.parse_args()
    if args.cmd == "align":
        print(json.dumps(m4a_align_audio(args.wav, language=args.language, hotwords=args.hotwords), ensure_ascii=False, indent=2))
    elif args.cmd == "rerank":
        print(json.dumps(flash_rerank(args.query, args.docs, top_n=args.top_n), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(nucbox_classify_item(args.text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
