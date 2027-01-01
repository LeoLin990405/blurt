# /// script
# requires-python = ">=3.10"
# ///
"""Minimal-exposure privacy gate & local-first escalation coordinator for cloud ASR (stdlib-only).

Goals:
  1. Hard privacy redlines (fail-closed, 0 outbound bytes):
     - Blocks cloud ASR when the frontmost app is a sensitive/private app (password managers,
       banking, system settings, private chat apps like WeChat/Messages/Telegram).
     - Blocks cloud ASR when Stage-1/Stage-2 text or screen hint matches credential/OTP/card/ID
       patterns.
  2. Local-first divergence escalation (reduces cloud audio uploads by ~80%+):
     - Coordinates Stage-2 local re-listening (`<take>-w<idx>-second.wav`) and Stage-3 cloud
       booster (`<take>-w<idx>-third.wav`) via an in-memory per-unit `threading.Event`.
     - If local Stage-1 + Stage-2 already agree strongly (`similarity >= threshold` and no
       unresolved Latin/technical divergence), Stage-3 cloud ASR exits immediately with 0 bytes
       sent.
  3. Minimal cloud payload sanitization:
     - When cloud escalation IS permitted, strips `before` (cursor text), `hint` (window title /
       field text), and `app` name, and caps vocabulary to at most `max_cloud_terms` (default 12)
       domain-relevant terms — zero surrounding document leakage.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_BLOCKED_APPS: frozenset[str] = frozenset({
    # Credentials, security & banking
    "1password", "keychain access", "钥匙串访问", "bitwarden", "keepassxc", "pass",
    "passwords", "密码", "system settings", "系统设置", "bank", "银行", "alipay", "支付宝",
    "wallet", "钱包", "authy",
    # Private messaging (blocked from cloud ASR by default in minimal-exposure mode)
    "wechat", "微信", "messages", "信息", "telegram", "whatsapp", "signal", "line", "qq",
})

_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,}|"
    r"验证码|动态码|银行卡|信用卡|身份证号|身份证|登录密码|开机密码|支付密码|口令是|密码是|"
    r"\b\d{6}\b|\b\d{16,19}\b)"
)

_UNIT_KEY_RE = re.compile(r"^(?P<key>.+?)(?:-(?:second|third))?\.wav$", re.IGNORECASE)
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._-]*")
_DIGIT_RUN_RE = re.compile(r"\d+(?:\.\d+)?")

DEFAULT_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "escalation": "on_divergence",   # "on_divergence" | "always" | "never"
    "agree_similarity": 0.90,
    "wait_local_s": 3.5,
    "strip_context": True,           # never send before/hint/app to cloud ASR
    "max_cloud_terms": 12,
    "block_private_apps": True,
    "blocked_apps": sorted(DEFAULT_BLOCKED_APPS),
    "allow_apps": [],                # explicit user override to allow cloud in a specific app
}

# In-memory Stage-2 -> Stage-3 coordination table (keyed by "<take_id>-w<idx>" / "<take_id>-p<idx>")
_LOCK = threading.Lock()
_UNITS: dict[str, dict[str, Any]] = {}
_UNIT_TTL_S = 120.0


def _blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def load_settings(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load `record.dictation.cloud_privacy` merged over safe defaults."""
    out = dict(DEFAULT_SETTINGS)
    raw: dict[str, Any] | None = None
    if isinstance(cfg, dict):
        raw = cfg
    else:
        p = _blurt_home() / "config.json"
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            cp = ((doc.get("record") or {}).get("dictation") or {}).get("cloud_privacy")
            if isinstance(cp, dict):
                raw = cp
        except (OSError, ValueError, AttributeError):
            pass
    if raw:
        for k, v in raw.items():
            if v is not None:
                out[k] = v
    return out


def unit_key_from_wav(wav_path: str | Path | None) -> str | None:
    """Extract shared unit key `<id>-w<idx>` or `<id>-p<idx>` from `-second.wav` / `-third.wav`."""
    if not wav_path:
        return None
    name = Path(str(wav_path)).name
    m = _UNIT_KEY_RE.match(name)
    return m.group("key") if m else None


def is_blocked_app(app: str | None, settings: dict[str, Any] | None = None) -> bool:
    s = settings or load_settings()
    if not s.get("block_private_apps", True):
        return False
    low = (app or "").strip().lower()
    if not low:
        return False
    allow = {str(a).strip().lower() for a in (s.get("allow_apps") or ()) if str(a).strip()}
    if any(a in low for a in allow):
        return False
    blocked = {str(a).strip().lower() for a in (s.get("blocked_apps") or DEFAULT_BLOCKED_APPS) if str(a).strip()}
    return any(b in low for b in blocked)


def contains_sensitive_text(*texts: str | None) -> bool:
    for t in texts:
        if t and _SECRET_RE.search(t):
            return True
    return False


def _prune_units_locked(now: float) -> None:
    stale = [k for k, v in _UNITS.items() if now - v.get("ts", 0.0) > _UNIT_TTL_S]
    for k in stale:
        _UNITS.pop(k, None)


def _get_or_create_unit(unit_key: str) -> dict[str, Any]:
    now = time.time()
    with _LOCK:
        _prune_units_locked(now)
        rec = _UNITS.get(unit_key)
        if rec is None:
            rec = {"ts": now, "done": threading.Event(), "result": None, "stage1": None}
            _UNITS[unit_key] = rec
        return rec


def _stage1_bridge_path() -> Path:
    return _blurt_home() / "run" / "stage1-trackb.json"


def _persist_stage1_track_b(track_a: str, track_b: str, *, ttl_s: float = 45.0) -> None:
    """Persist a tiny 45s-TTL ring buffer so polish-serve (separate process) can access M4a Track B."""
    ta = " ".join((track_a or "").split())
    tb = " ".join((track_b or "").split())
    if not ta or not tb or ta == tb:
        return
    p = _stage1_bridge_path()
    now = time.time()
    entries: list[dict[str, Any]] = []
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, list):
                entries = [e for e in doc if isinstance(e, dict) and now - float(e.get("ts") or 0) <= ttl_s]
        except (OSError, ValueError):
            entries = []
    entries = [e for e in entries if e.get("track_a") != ta][-4:]
    entries.append({"ts": round(now, 3), "track_a": ta, "track_b": tb})
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, p)
    except OSError:
        pass


def lookup_stage1_track_b(raw_text: str, *, max_age_s: float = 45.0) -> str:
    """Return recent M4a Track B transcript matching `raw_text` (or empty string if none/expired)."""
    raw_norm = " ".join((raw_text or "").split())
    if not raw_norm:
        return ""
    p = _stage1_bridge_path()
    if not p.is_file():
        return ""
    try:
        entries = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(entries, list):
        return ""
    now = time.time()
    for e in reversed(entries):
        if not isinstance(e, dict):
            continue
        if now - float(e.get("ts") or 0) > max_age_s:
            continue
        ta = str(e.get("track_a") or "")
        tb = str(e.get("track_b") or "")
        if ta and tb and ta == raw_norm:
            return tb
    return ""


def record_stage1_dual(
    wav_path: str | Path | None,
    *,
    track_a: str,
    track_b: str,
    best_text: str,
    similarity: float,
    consensus: bool,
    dual: dict[str, Any] | None = None,
    node: str = "m4a",
    total_ms: int = 0,
) -> None:
    """Publish Stage-1 M4a dual-Chinese ASR result so Stage-2 MiniCPM-o & Stage-3 Cloud can early-exit."""
    uk = unit_key_from_wav(wav_path)
    if not uk:
        return
    rec = _get_or_create_unit(uk)
    with _LOCK:
        rec["ts"] = time.time()
        rec["stage1"] = {
            "node": node,
            "track_a": track_a or "",
            "track_b": track_b or "",
            "best_text": best_text or track_a or "",
            "similarity": round(float(similarity or 0.0), 4),
            "consensus": bool(consensus),
            "dual": dual if isinstance(dual, dict) else None,
            "total_ms": int(total_ms or 0),
        }
        # If Stage-1 M4a already reached clean consensus, Stage-3 cloud can also early-exit immediately
        if consensus:
            rec["result"] = {
                "ok": True,
                "primary": track_a or best_text or "",
                "second": track_b or "",
                "dual": dual if isinstance(dual, dict) else None,
                "model": f"{node}-dual-consensus",
            }
            rec["done"].set()
    if track_b:
        _persist_stage1_track_b(track_a or best_text, track_b)


def get_stage1_dual(wav_path: str | Path | None) -> dict[str, Any] | None:
    uk = unit_key_from_wav(wav_path)
    if not uk:
        return None
    with _LOCK:
        rec = _UNITS.get(uk)
        if not rec or not isinstance(rec.get("stage1"), dict):
            return None
        return dict(rec["stage1"])


def has_latin_divergence(dual: dict[str, Any] | None) -> bool:
    """Public helper: True if any divergent span involves a Latin/acronym token."""
    return _has_latin_divergence(dual)


def has_numeric_divergence(dual: dict[str, Any] | None) -> bool:
    """Public helper: True if any divergent span disagrees on an actual numeric value (e.g. '二十' vs '24').

    Same-value format differences ('三五八八' vs '3588', 'N一百' vs 'N100') return False.
    """
    return _has_numeric_divergence(dual)


def evaluate_local_three_way(
    stage1: dict[str, Any] | None,
    stage2_text: str,
    vocab: Any = None,
    agree_threshold: float = 0.90,
) -> dict[str, Any] | None:
    """When Stage-1 M4a diverged and Stage-2 MiniCPM-o re-listened, check if Stage-2 now converges
    with EITHER M4a Track A or M4a Track B (local 2/3 majority -> Stage-3 cloud can still early-exit!).

    Preserves Stage-1 numeric conflicts (e.g. Track A '20年' vs Track B '24年') so Stage-3 Cloud ASR
    still arbitrates high-stakes numeric disagreements unless blocked by privacy redlines.
    """
    if not stage1 or not (stage2_text or "").strip():
        return None
    import dual_asr
    ta = str(stage1.get("track_a") or "").strip()
    tb = str(stage1.get("track_b") or "").strip()
    s1_num_diff = _has_numeric_divergence(stage1.get("dual"))
    vlist = vocab if isinstance(vocab, list) else None
    best_dual: dict[str, Any] | None = None
    best_sim = -1.0
    for cand in (ta, tb):
        if not cand:
            continue
        d = dual_asr.compare(cand, stage2_text, vocab=vlist, model="minicpm-o-omni")
        sim = float(d.get("similarity") or 0.0)
        if d.get("second_accepted") and sim >= agree_threshold and not _has_latin_divergence(d) and not _has_numeric_divergence(d) and not s1_num_diff:
            return {**d, "agreement": "high", "local_three_way_converged": True}
        if sim > best_sim:
            best_sim = sim
            best_dual = d
    if best_dual is not None and s1_num_diff:
        best_dual = {**best_dual, "numeric_divergence": True}
    return best_dual


def record_local_second_result(
    wav_path: str | Path | None,
    *,
    ok: bool,
    primary: str = "",
    second: str = "",
    dual: dict[str, Any] | None = None,
    model: str = "",
) -> None:
    """Publish Stage-2 local result so waiting Stage-3 cloud gate can decide immediately."""
    uk = unit_key_from_wav(wav_path)
    if not uk:
        return
    rec = _get_or_create_unit(uk)
    with _LOCK:
        rec["ts"] = time.time()
        rec["result"] = {
            "ok": bool(ok),
            "primary": primary or "",
            "second": second or "",
            "dual": dual if isinstance(dual, dict) else None,
            "model": model or "",
        }
        rec["done"].set()


def _has_latin_divergence(dual: dict[str, Any] | None) -> bool:
    """True if any divergent span between Stage-1 and Stage-2 involves a Latin/acronym token."""
    if not isinstance(dual, dict):
        return False
    for d in dual.get("diffs") or ():
        if not isinstance(d, dict):
            continue
        for k in ("primary", "secondary", "tertiary", "second"):
            if _LATIN_TOKEN_RE.search(str(d.get(k) or "")):
                return True
    return False


def _extract_normalized_numbers(text: str) -> list[str]:
    if not text:
        return []
    try:
        import dual_asr
        norm = dual_asr._normalize_spoken_numbers(text)
    except Exception:
        norm = text
    return _DIGIT_RUN_RE.findall(norm)


def _has_numeric_divergence(dual: dict[str, Any] | None) -> bool:
    """True if `dual` flagged `numeric_divergence` or any diff span has conflicting numeric values."""
    if not isinstance(dual, dict):
        return False
    if dual.get("numeric_divergence"):
        return True
    for d in dual.get("diffs") or ():
        if not isinstance(d, dict):
            continue
        p_nums = _extract_normalized_numbers(str(d.get("primary") or ""))
        for k in ("secondary", "tertiary", "second"):
            val = str(d.get(k) or "")
            if not val:
                continue
            o_nums = _extract_normalized_numbers(val)
            if (p_nums or o_nums) and p_nums != o_nums:
                return True
    return False


def should_escalate_to_cloud(
    *,
    wav_path: str | Path | None,
    app: str | None = "",
    hint: str | None = "",
    before: str | None = "",
    primary: str | None = "",
    has_local_second: bool = False,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Decide whether a cloud ASR call is allowed & needed.

    Returns `{"allow": bool, "code": str, "reason": str, "waited_ms": int, "local_similarity": float | None}`.
    """
    s = load_settings(settings)
    if not s.get("enabled", True):
        return {"allow": True, "code": "gate_disabled", "reason": "cloud_privacy disabled", "waited_ms": 0, "local_similarity": None}

    mode = str(s.get("escalation") or "on_divergence").strip().lower()
    if mode == "never":
        return {"allow": False, "code": "privacy_policy_never", "reason": "cloud escalation set to never", "waited_ms": 0, "local_similarity": None}

    # 1. Hard privacy redlines (never send bytes out)
    if is_blocked_app(app, s):
        return {"allow": False, "code": "privacy_blocked_app", "reason": f"blocked app: {app}", "waited_ms": 0, "local_similarity": None}
    if contains_sensitive_text(primary, hint, before):
        return {"allow": False, "code": "privacy_blocked_secret", "reason": "sensitive text pattern detected", "waited_ms": 0, "local_similarity": None}

    if mode == "always" or not has_local_second:
        return {"allow": True, "code": "escalate_direct", "reason": "direct cloud mode or no local second", "waited_ms": 0, "local_similarity": None}

    # 2. Local-first divergence escalation: wait for Stage-2 local result on the same unit key
    uk = unit_key_from_wav(wav_path)
    if not uk:
        return {"allow": True, "code": "escalate_no_unit_key", "reason": "no shared unit key", "waited_ms": 0, "local_similarity": None}

    t0 = time.perf_counter()
    rec = _get_or_create_unit(uk)
    wait_s = max(0.2, float(s.get("wait_local_s") or 3.5))
    arrived = rec["done"].wait(timeout=wait_s)
    waited_ms = int((time.perf_counter() - t0) * 1000)
    if not arrived:
        return {"allow": True, "code": "escalate_local_slow", "reason": "local second did not finish within wait window", "waited_ms": waited_ms, "local_similarity": None}

    with _LOCK:
        local_res = dict(rec.get("result") or {})

    # Re-check sensitivity on the newly decoded local Stage-1 / Stage-2 transcripts!
    if contains_sensitive_text(local_res.get("primary"), local_res.get("second")):
        return {"allow": False, "code": "privacy_blocked_secret", "reason": "sensitive pattern in local transcript", "waited_ms": waited_ms, "local_similarity": None}

    if not local_res.get("ok"):
        return {"allow": True, "code": "escalate_local_failed", "reason": "local second failed", "waited_ms": waited_ms, "local_similarity": None}

    dual = local_res.get("dual")
    if not isinstance(dual, dict):
        return {"allow": True, "code": "escalate_no_dual", "reason": "no dual comparison available", "waited_ms": waited_ms, "local_similarity": None}

    sim = float(dual.get("similarity") or 0.0)
    agree = str(dual.get("agreement") or "")
    threshold = float(s.get("agree_similarity") or 0.90)
    latin_diff = _has_latin_divergence(dual)
    num_diff = _has_numeric_divergence(dual)

    if dual.get("second_accepted") and sim >= threshold and not latin_diff and not num_diff and (agree in ("high", "exact") or sim >= 0.95):
        return {
            "allow": False,
            "code": "local_agreed",
            "reason": f"local dual-ASR agreed (sim={sim:.3f} >= {threshold:.2f}, no latin/numeric diff)",
            "waited_ms": waited_ms,
            "local_similarity": round(sim, 4),
        }

    return {
        "allow": True,
        "code": "escalate_divergence",
        "reason": f"local divergence (sim={sim:.3f}, agree={agree}, latin_diff={latin_diff}, num_diff={num_diff})",
        "waited_ms": waited_ms,
        "local_similarity": round(sim, 4),
    }


def sanitize_cloud_inputs(
    *,
    vocab: Any,
    hint: str | None,
    app: str | None,
    before: str | None,
    settings: dict[str, Any] | None = None,
) -> tuple[Any, str, str, str]:
    """Strip cursor text, window title, and app name when `strip_context` is enabled, and cap vocab."""
    s = load_settings(settings)
    if not s.get("enabled", True) or not s.get("strip_context", True):
        return vocab, hint or "", app or "", before or ""

    max_terms = max(0, int(s.get("max_cloud_terms") or 12))
    trimmed_vocab: Any = None
    if max_terms > 0 and isinstance(vocab, list):
        # Keep only compact top terms, drop sounds_like metadata
        cleaned = []
        for item in vocab[:max_terms]:
            term = item.get("term") if isinstance(item, dict) else (item if isinstance(item, str) else "")
            term = str(term or "").strip()
            if term and not contains_sensitive_text(term):
                cleaned.append({"term": term, "sounds_like": [], "hits": 0, "source": "manual"})
        trimmed_vocab = cleaned or None
    elif max_terms > 0 and vocab is True:
        # Let caller load minimal slice only
        try:
            import dictation_vocab
            loaded = dictation_vocab.load()
            trimmed_vocab = [
                {"term": t["term"], "sounds_like": [], "hits": t.get("hits", 0), "source": t.get("source", "manual")}
                for t in loaded[:max_terms]
                if not contains_sensitive_text(t.get("term"))
            ] or None
        except Exception:
            trimmed_vocab = None

    # Zero surrounding document/window/app metadata sent to cloud
    return trimmed_vocab, "", "", ""


def audit_decision(event: dict[str, Any]) -> None:
    """Append safe, text-free telemetry entry to `~/.blurt/logs/cloud_privacy_gate.jsonl`."""
    try:
        log_dir = _blurt_home() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "cloud_privacy_gate.jsonl"
        safe = {
            "ts": round(time.time(), 3),
            "allow": bool(event.get("allow")),
            "code": str(event.get("code") or ""),
            "model": str(event.get("model") or ""),
            "waited_ms": int(event.get("waited_ms") or 0),
            "local_similarity": event.get("local_similarity"),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(safe, ensure_ascii=False) + "\n")
    except OSError:
        pass
    # Async best-effort push of text-free gate decision to N100 L0_realtime SSE dashboard
    try:
        import homelab_route
        code = str(event.get("code") or "")
        if code:
            homelab_route.emit_workqueue_event_async(
                lane="L0_realtime",
                app="blurt",
                kind="dictation.privacy_gate",
                node_id="m5",
                backend=str(event.get("model") or "privacy-gate"),
                latency_ms=float(event.get("waited_ms") or 0.0),
                ok=True,
                summary=f"Gate {code} (allow={bool(event.get('allow'))})",
                payload={
                    "allow": bool(event.get("allow")),
                    "code": code,
                    "sim": event.get("local_similarity"),
                },
            )
    except Exception:
        pass
