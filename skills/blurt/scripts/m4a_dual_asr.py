# /// script
# requires-python = ">=3.10"
# ///
"""Stage-1 M4a Dual-Chinese ASR Hub client for Blurt's 4-stage early-exit cascade (stdlib-only).

Architecture:
  - Consults Homelab OS MCP `voice_dictation` route (`homelab_route.route`) to confirm M4a
    `dual-asr-18090` is the active primary node.
  - Probes LAN (`http://192.168.101.202:18090/health`) first, then Tailscale
    (`http://100.94.112.1:18090/health`) with a 20 s negative circuit breaker so offline/firewall-
    blocked states cost 0 ms on subsequent takes and fall back seamlessly to local M5 MLX ASR.
  - Sends raw 16 kHz WAV bytes to `POST /v1/asr/dual` with ontology-ranked hotwords, receiving
    hardware-parallel Track A (`Qwen3-ASR-1.7B-4bit`, M4 Metal GPU) + Track B
    (`Fun-ASR-Nano-2512-int8`, M4 CPU 6t).
  - Never uses system HTTP proxy (`ProxyHandler({})`).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_LAN_BASE = "http://192.168.101.202:18090"
DEFAULT_TS_BASE = "http://100.94.112.1:18090"

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_HEALTH_LOCK = threading.Lock()
_HEALTH_CACHE: dict[str, Any] = {"base": None, "ok": False, "ts": 0.0, "silicon_pool": None, "ane_vision": None, "rss_mb": None}
_OK_TTL_S = 15.0
_FAIL_TTL_S = 20.0

_LANG_MAP = {
    "auto": "Chinese",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-hans": "Chinese",
    "zh-tw": "Chinese",
    "en": "English",
    "ja": "Japanese",
}


def is_enabled() -> bool:
    if (os.environ.get("BLURT_M4A_DUAL_ASR") or "").strip().lower() in ("0", "false", "off", "no"):
        return False
    cfg_path = Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt")) / "config.json"
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        val = ((doc.get("record") or {}).get("dictation") or {}).get("m4a_stage1_enabled")
        if val is False:
            return False
    except (OSError, ValueError, AttributeError):
        pass
    return True


def _candidate_bases(route_endpoint: str | None = None) -> list[str]:
    out: list[str] = []
    if env := (os.environ.get("BLURT_M4A_ASR_URL") or "").strip():
        out.append(env.rstrip("/"))
    out.append(DEFAULT_LAN_BASE)
    if route_endpoint:
        u = urllib.parse.urlsplit(route_endpoint)
        if u.scheme and u.netloc:
            base = f"{u.scheme}://{u.netloc}"
            if base not in out:
                out.append(base)
    if DEFAULT_TS_BASE not in out:
        out.append(DEFAULT_TS_BASE)
    return out


def _probe_base(base: str, timeout: float) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(f"{base.rstrip('/')}/health", method="GET")
        with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(data, dict) and data.get("ok") and data.get("loaded", True):
                return data
            return None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def reset_cache() -> None:
    with _HEALTH_LOCK:
        _HEALTH_CACHE.update(base=None, ok=False, ts=0.0, silicon_pool=None, ane_vision=None, rss_mb=None)


def health_snapshot() -> dict[str, Any]:
    """Return latest cached M4a health + Silicon Pool budget snapshot."""
    with _HEALTH_LOCK:
        return dict(_HEALTH_CACHE)


def resolve_healthy_base(
    route_endpoint: str | None = None,
    *,
    force: bool = False,
    lan_timeout: float = 0.25,
    ts_timeout: float = 0.35,
) -> str | None:
    """Return a healthy M4a base URL (LAN first, Tailscale fallback) or None via circuit breaker."""
    now = time.monotonic()
    with _HEALTH_LOCK:
        if not force and _HEALTH_CACHE["ts"] > 0:
            ttl = _OK_TTL_S if _HEALTH_CACHE["ok"] else _FAIL_TTL_S
            if now - _HEALTH_CACHE["ts"] < ttl:
                return _HEALTH_CACHE["base"] if _HEALTH_CACHE["ok"] else None

    for idx, base in enumerate(_candidate_bases(route_endpoint)):
        t = lan_timeout if idx == 0 else ts_timeout
        info = _probe_base(base, timeout=t)
        if info is not None:
            with _HEALTH_LOCK:
                _HEALTH_CACHE.update(
                    base=base,
                    ok=True,
                    ts=time.monotonic(),
                    silicon_pool=info.get("silicon_pool") if isinstance(info.get("silicon_pool"), dict) else None,
                    ane_vision=info.get("ane_vision") if isinstance(info.get("ane_vision"), dict) else None,
                    rss_mb=info.get("rss_mb"),
                )
            return base

    with _HEALTH_LOCK:
        _HEALTH_CACHE.update(base=None, ok=False, ts=time.monotonic(), silicon_pool=None, ane_vision=None, rss_mb=None)
    return None


def _mark_unhealthy() -> None:
    with _HEALTH_LOCK:
        _HEALTH_CACHE.update(base=None, ok=False, ts=time.monotonic(), silicon_pool=None, ane_vision=None, rss_mb=None)


def _estimated_audio_sec(wav_path: str | Path) -> float:
    try:
        nbytes = Path(wav_path).stat().st_size
    except OSError:
        return 0.0
    # 16 kHz 16-bit mono PCM ≈ 32,000 bytes/s (plus 44-byte WAV header)
    return max(0.0, (nbytes - 44) / 32000.0)


def _hotword_limit_for_wav(wav_path: str | Path, default_limit: int = 12) -> int:
    """Keep compact ontology-ranked hotwords for M4a Track A (Track B uses silence-valley chunking on M4a)."""
    est_sec = _estimated_audio_sec(wav_path)
    if est_sec > 25.0:
        return min(8, default_limit)
    return default_limit


def _format_hotwords(vocab: Any, prior: str = "", hint: str = "", app: str = "", limit: int = 12) -> str:
    """Select compact ontology-ranked hotwords for M4a Fun-ASR-Nano track.

    When `hint` / `app` are present and > `limit` candidates exist, reads Flash's 512 MB RAM semantic
    cache (`blurt:ctx_terms`, <= 50 ms budget) and warms `/v1/rerank` asynchronously in the background
    so repeated dictations in the same app/window receive cross-encoder reranked hotwords at 0 ms cost.
    """
    if limit <= 0:
        return ""
    pool_limit = max(limit * 3, 24)
    terms: list[str] = []
    if vocab is True:
        try:
            import dictation_vocab
            ranked = dictation_vocab.ranked(dictation_vocab.load(), raw=prior or "", context=hint or "", limit=pool_limit, app=app or "")
            terms = [t["term"] for t in ranked if t.get("term")]
        except Exception:
            terms = []
    elif isinstance(vocab, list):
        try:
            import dictation_vocab
            norm = dictation_vocab.normalize(vocab)
            ranked = dictation_vocab.ranked(norm, raw=prior or "", context=hint or "", limit=pool_limit, app=app or "")
            terms = [t["term"] for t in ranked if t.get("term")]
        except Exception:
            terms = [
                str(x.get("term") if isinstance(x, dict) else x).strip()
                for x in vocab[:pool_limit]
                if str(x.get("term") if isinstance(x, dict) else x).strip()
            ]
    if len(terms) > limit and (app or hint):
        try:
            import homelab_offload
            cached = homelab_offload.ctx_terms_cached_or_warm(app or "", hint or prior or "", terms, limit=limit)
            if cached:
                return "\n".join(cached[:limit])
        except Exception:
            pass
    return "\n".join(terms[:limit])


def transcribe_dual(
    wav_path: str | Path,
    *,
    base_url: str,
    language: str | None = "zh",
    hotwords: str = "",
    track: str = "both",
    timeout: float = 12.0,
) -> dict[str, Any]:
    """POST raw WAV bytes to M4a `/v1/asr/dual` and return parsed JSON."""
    wav = Path(wav_path)
    raw_bytes = wav.read_bytes()
    lang_norm = _LANG_MAP.get((language or "zh").strip().lower(), language or "Chinese")
    params: dict[str, str] = {"language": lang_norm, "track": track}
    if hotwords.strip():
        params["hotwords"] = hotwords.strip()
    url = f"{base_url.rstrip('/')}/v1/asr/dual?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        data=raw_bytes,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(data, dict) or not data.get("ok"):
        raise RuntimeError(f"M4a dual-ASR error: {data}")
    data["client_ms"] = int((time.perf_counter() - t0) * 1000)
    data["endpoint_base"] = base_url.rstrip("/")
    return data


_SILENCE_TOKEN_RE = re.compile(r"(?i)(?:(?<![A-Za-z0-9_])/sil(?![A-Za-z0-9_])|<\|?sil\|?>|<\|?nospeech\|?>|<\|?endoftext\|?>)")

# Scale-invariant Consensus Guardrails (H13: prevent long-sentence similarity dilution)
CONSENSUS_MAX_DIFFS: int = 2
CONSENSUS_MAX_SPAN_CHARS: int = 3


def has_local_burst(dual_res: dict[str, Any] | None) -> bool:
    """True when `dual_res` contains too many diffs (> CONSENSUS_MAX_DIFFS) or any single localized
    garbled span (> CONSENSUS_MAX_SPAN_CHARS chars) that would be diluted by a long sentence denominator."""
    if not isinstance(dual_res, dict):
        return False
    diffs = dual_res.get("diffs") or []
    if len(diffs) > CONSENSUS_MAX_DIFFS:
        return True
    for d in diffs:
        if not isinstance(d, dict):
            continue
        p = str(d.get("primary") or "")
        s = str(d.get("secondary") or "")
        if max(len(p), len(s)) > CONSENSUS_MAX_SPAN_CHARS:
            return True
    return False


def _clean_asr_text(text: str) -> str:
    s = _SILENCE_TOKEN_RE.sub("", text or "")
    return re.sub(r"\s+", " ", s).strip()


def try_stage1(
    wav_path: str | Path,
    *,
    language: str | None = "zh",
    vocab: Any = True,
    prior: str | None = None,
    hint: str | None = None,
    app: str | None = None,
    timeout: float = 12.0,
    route_override: dict[str, Any] | None = None,
    unit_wav_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Attempt Stage-1 dual-Chinese ASR on M4a `:18090`.

    Returns a Blurt-compatible `note()` response dict (and publishes Stage-1 consensus/divergence
    to `cloud_privacy_gate` for downstream Stage-2/Stage-3 early-exit), OR returns `None` to fall
    back seamlessly to local M5 MLX ASR.
    """
    if not is_enabled():
        return None

    route_endpoint: str | None = None
    route_meta: dict[str, Any] | None = None
    if route_override is not None:
        r = route_override
    else:
        try:
            import homelab_route
            r = homelab_route.route("voice_dictation", caller="blurt", allow_cloud=True)
            route_meta = homelab_route.compact_meta(r) if r.get("source") != "disabled" else None
        except Exception:
            r = {}

    sel = r.get("selected") if isinstance(r.get("selected"), dict) else {}
    # Only route to M4a when Homelab OS recommends M4a OR BLURT_M4A_ASR_URL is explicitly forced
    if not (os.environ.get("BLURT_M4A_ASR_URL") or "").strip():
        if sel.get("nodeId") != "m4a" or r.get("decision") not in ("local_direct", None):
            return None
    route_endpoint = str(sel.get("endpoint") or "") or None

    base = resolve_healthy_base(route_endpoint)
    if not base:
        return None

    est_sec = _estimated_audio_sec(wav_path)
    eff_timeout = max(timeout, min(30.0, est_sec * 0.45 + 6.0))
    hw_limit = _hotword_limit_for_wav(wav_path)
    hw = _format_hotwords(vocab, prior=prior or "", hint=hint or "", app=app or "", limit=hw_limit)
    try:
        res = transcribe_dual(wav_path, base_url=base, language=language, hotwords=hw, timeout=eff_timeout)
    except Exception:
        _mark_unhealthy()
        return None

    ta = _clean_asr_text(str((res.get("track_a") or {}).get("text") or ""))
    tb = _clean_asr_text(str((res.get("track_b") or {}).get("text") or ""))
    best = _clean_asr_text(str(res.get("best_text") or "")) or ta or tb
    if not best:
        # Legitimate silence (e.g. <1s noise or /sil stripped): return clean empty transcript instead of falling back
        if res.get("silence") or (res.get("track_a") is not None and res.get("track_b") is not None):
            return {
                "ok": True,
                "text": "",
                "language": language or "zh",
                "ms": int(res.get("client_ms") or res.get("total_ms") or 0),
                "model": "m4a-dual-asr",
                "audio_seconds": round(float(res.get("audio_sec") or 0.0), 2),
                "load_ms": 0,
                "biased": False,
                "m4a_dual": {"node": res.get("node") or "m4a", "endpoint": base, "similarity": 1.0, "consensus": True, "silence": True},
            }
        return None

    import cloud_privacy_gate
    import dual_asr

    dual_res = dual_asr.compare(ta or best, tb, vocab=vocab if isinstance(vocab, list) else None, model="fun-asr-nano-m4a") if tb else None
    sim = float(res.get("similarity") or (dual_res.get("similarity") if isinstance(dual_res, dict) else 0.0) or 0.0)
    threshold = float(res.get("threshold") or 0.92)
    latin_diff = cloud_privacy_gate.has_latin_divergence(dual_res)
    numeric_diff = cloud_privacy_gate.has_numeric_divergence(dual_res)
    local_burst = has_local_burst(dual_res)
    m4a_consensus = (
        bool(res.get("consensus"))
        and sim >= threshold
        and bool(tb)
        and bool(dual_res and dual_res.get("second_accepted"))
        and not latin_diff
        and not numeric_diff
        and not local_burst
    )

    # Publish Stage-1 dual result so Stage-2 MiniCPM-o & Stage-3 Cloud can early-exit on consensus!
    cloud_privacy_gate.record_stage1_dual(
        unit_wav_path or wav_path,
        track_a=ta or best,
        track_b=tb,
        best_text=best,
        similarity=sim,
        consensus=m4a_consensus,
        dual=dual_res,
        node=str(res.get("node") or "m4a"),
        total_ms=int(res.get("total_ms") or res.get("client_ms") or 0),
    )

    # Async best-effort L0_realtime telemetry push to N100 (0 ms hot-path overhead, zero transcript text)
    try:
        import homelab_route
        sp = health_snapshot().get("silicon_pool") or {}
        stage_summary = (
            f"Stage1 早停命中 (sim={sim:.2f}, 0B上云)"
            if m4a_consensus
            else f"Stage1 升级复听 (sim={sim:.2f}, latin={int(latin_diff)}, num={int(numeric_diff)}, burst={int(local_burst)})"
        )
        homelab_route.emit_workqueue_event_async(
            lane="L0_realtime",
            app="blurt",
            kind="dictation.cascade",
            node_id=str(res.get("node") or "m4a"),
            backend="m4a-asr-dual",
            latency_ms=float(res.get("total_ms") or res.get("client_ms") or 0.0),
            ok=True,
            summary=stage_summary,
            payload={
                "stageExit": 1 if m4a_consensus else 2,
                "sim": round(sim, 3),
                "latinDiff": bool(latin_diff),
                "numericDiff": bool(numeric_diff),
                "localBurst": bool(local_burst),
                "audioSec": round(float(res.get("audio_sec") or 0.0), 2),
                "m4aColdBudgetMb": sp.get("coldBudgetMb"),
            },
        )
    except Exception:
        pass

    out: dict[str, Any] = {
        "ok": True,
        "text": best,
        "language": language or "zh",
        "ms": int(res.get("client_ms") or res.get("total_ms") or 0),
        "model": "m4a-dual-asr",
        "audio_seconds": round(float(res.get("audio_sec") or 0.0), 2),
        "load_ms": 0,
        "biased": bool(hw),
        "m4a_dual": {
            "node": res.get("node") or "m4a",
            "endpoint": base,
            "similarity": round(sim, 4),
            "consensus": m4a_consensus,
            "latin_diff": latin_diff,
            "numeric_diff": numeric_diff,
            "local_burst": local_burst,
            "track_a_ms": (res.get("track_a") or {}).get("latency_ms"),
            "track_b_ms": (res.get("track_b") or {}).get("latency_ms"),
            "total_ms": res.get("total_ms"),
        },
    }
    if route_meta:
        out["homelab_route"] = route_meta
    return out
