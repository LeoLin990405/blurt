# /// script
# requires-python = ">=3.10"
# ///
"""Stdlib-only client for Homelab OS `/mcp` (`homelab_models_route`) + local `sa-gpu-lease`.

Designed specifically for Blurt's latency-sensitive interactive dictation pipeline:
  - Fast direct JSON-RPC 2.0 POST to N100 `/mcp` (`homelab_models_route`), bypassing system HTTP
    proxies so Tailscale/LAN calls finish in ~30 ms and never stall on an overseas VPN.
  - Strict timeout ceiling (default 500 ms) + thread-safe in-process TTL cache (default 10 s), so
    repeated calls within a dictation session add 0 ms overhead.
  - Zero-block fallback: if N100 `/mcp` is unreachable or times out, seamlessly falls back to local
    `local_direct` defaults (`source="fallback_local"`) without ever blocking speech-to-text.
  - Non-blocking local GPU lease (`~/bin/sa-gpu-lease acquire --wait-ms 0` + guaranteed `release`)
    for M5 heavy slots (`requireLease == true`), so interactive dictation never queues behind batch
    jobs — if the slot is busy, it returns `busy` immediately for graceful downgrade.
  - Clean no-op when Homelab OS auth is absent (other machines, CI, unit tests) or explicitly
    disabled (`BLURT_HOMELAB_ROUTE=0` or `record.dictation.homelab_route: false`).
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

DEFAULT_MCP_URL = "https://leo-rt-n100.tail47c47e.ts.net:8443/mcp"
DEFAULT_MCP_FALLBACK_URL = "https://192.168.101.1:4443/mcp"
DEFAULT_SYSTEMONE_URL = "http://127.0.0.1:8095/v1/systemone"
DEFAULT_TIMEOUT_S = 0.5
DEFAULT_CACHE_TTL_S = 10.0
DEFAULT_LEASE_DIR = Path.home() / ".conductor" / "run" / "gpu-leases"
_LOCK_FILENAME = ".arbiter.lock"
_QUEUE_DIRNAME = ".queue"
_LOCK_STALE_S = 5.0
_DEFAULT_PRIORITIES = {"decision": 100, "interactive": 80, "embed": 50, "batch_distill": 20}

_DIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPSHandler(context=ssl._create_unverified_context()),
)

_cache_lock = threading.Lock()
_cache: dict[tuple[str, str, bool], tuple[float, dict[str, Any]]] = {}
_log_lock = threading.Lock()


def clear_cache() -> None:
    """Clear the in-process routing cache (used in tests or after manual config switches)."""
    with _cache_lock:
        _cache.clear()


def _blurt_home() -> Path:
    return Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt"))


def _dictation_cfg() -> dict[str, Any]:
    cfg_path = _blurt_home() / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        d = (cfg.get("record") or {}).get("dictation")
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _load_auth_header() -> str:
    for p in (
        os.environ.get("HOMELAB_AUTH_FILE", ""),
        os.path.expanduser("~/.config/homelab-os/mcp-auth.hdr"),
        os.path.expanduser("~/.config/homelab/mcp-auth.hdr"),
    ):
        if p and os.path.isfile(p):
            try:
                raw = Path(p).read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            if not raw:
                continue
            if raw.lower().startswith("authorization:"):
                return raw.split(":", 1)[1].strip()
            return raw if raw.startswith("Bearer ") else f"Bearer {raw}"
    return ""


def _timeout_s() -> float:
    raw = os.environ.get("BLURT_HOMELAB_ROUTE_TIMEOUT_MS")
    if raw:
        try:
            return max(0.05, min(3.0, float(raw) / 1000.0))
        except ValueError:
            pass
    cfg = _dictation_cfg()
    val = cfg.get("homelab_route_timeout_ms")
    if isinstance(val, (int, float)) and val > 0:
        return max(0.05, min(3.0, float(val) / 1000.0))
    return DEFAULT_TIMEOUT_S


def _cache_ttl_s() -> float:
    raw = os.environ.get("BLURT_HOMELAB_ROUTE_TTL_S")
    if raw:
        try:
            return max(0.0, min(120.0, float(raw)))
        except ValueError:
            pass
    return DEFAULT_CACHE_TTL_S


def _mcp_urls() -> list[str]:
    primary = (os.environ.get("HOMELAB_MCP_URL") or "").strip()
    if not primary:
        base = (os.environ.get("HOMELAB_URL") or "").strip()
        primary = (base.rstrip("/") + "/mcp") if base else DEFAULT_MCP_URL
    fallback = (os.environ.get("HOMELAB_MCP_FALLBACK_URL") or "").strip()
    if not fallback:
        fbase = (os.environ.get("HOMELAB_FALLBACK_URL") or "").strip()
        fallback = (fbase.rstrip("/") + "/mcp") if fbase else DEFAULT_MCP_FALLBACK_URL
    urls = [primary]
    if fallback and fallback != primary:
        urls.append(fallback)
    return urls


def is_enabled() -> bool:
    """True when Homelab OS routing is opted-in (auth present and not disabled via env/config)."""
    env = (os.environ.get("BLURT_HOMELAB_ROUTE") or "").strip().lower()
    if env in ("0", "false", "off", "no"):
        return False
    if env in ("1", "true", "on", "yes"):
        return True
    # Avoid hitting a live N100 control plane during unrelated unit tests unless explicitly opted in.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    cfg = _dictation_cfg()
    if cfg.get("homelab_route") is False:
        return False
    return bool(_load_auth_header())


def _parse_mcp_result(data: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the JSON route object from a JSON-RPC 2.0 `tools/call` response."""
    if not isinstance(data, dict) or data.get("error"):
        return None
    result = data.get("result")
    if not isinstance(result, dict):
        return None
    if result.get("isError"):
        return None
    # Support structuredContent if present, else parse content[0].text JSON
    sc = result.get("structuredContent")
    if isinstance(sc, dict) and sc.get("decision"):
        return sc
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                txt = item.get("text") or ""
                try:
                    parsed = json.loads(txt)
                    if isinstance(parsed, dict) and parsed.get("decision"):
                        return parsed
                except ValueError:
                    continue
    return None


def _call_mcp_route(
    lane: str,
    caller: str,
    allow_cloud: bool,
    timeout: float,
    auth: str,
) -> dict[str, Any] | None:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "homelab_models_route",
            "arguments": {
                "lane": lane,
                "callerApp": caller,
                "allowCloudFallback": allow_cloud,
            },
        },
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if auth:
        headers["Authorization"] = auth

    deadline = time.monotonic() + timeout
    for url in _mcp_urls():
        rem = deadline - time.monotonic()
        if rem < 0.05:
            break
        try:
            req = urllib.request.Request(url, data=body, method="POST", headers=headers)
            with _DIRECT_OPENER.open(req, timeout=rem) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            parsed = _parse_mcp_result(raw)
            if parsed is not None:
                return parsed
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return None


def audit_event(event: dict[str, Any]) -> None:
    """Append one compact structured JSONL line to `$BLURT_HOME/logs/homelab_route.jsonl` (best-effort)."""
    try:
        log_dir = _blurt_home() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "homelab_route.jsonl"
        rec = {"ts": round(time.time(), 3), **event}
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with _log_lock:
            # Keep the log bounded (~256 KB) without blocking
            if path.exists() and path.stat().st_size > 262_144:
                tail = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-400:]
                path.write_text("\n".join(tail) + "\n", encoding="utf-8")
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
    except OSError:
        pass


def compact_meta(dec: dict[str, Any]) -> dict[str, Any]:
    """Strip verbose candidate arrays into a small metadata dict suitable for Blurt response payloads."""
    sel = dec.get("selected") if isinstance(dec.get("selected"), dict) else {}
    return {
        "lane": dec.get("lane"),
        "source": dec.get("source"),
        "decision": dec.get("decision"),
        "node": sel.get("nodeId"),
        "engine": sel.get("engineId"),
        "model": sel.get("model"),
        "endpoint": sel.get("endpoint"),
        "require_lease": bool(sel.get("requireLease")),
        "ms": dec.get("ms", 0),
        "reason": dec.get("reason"),
    }


def route(
    lane: str,
    caller: str = "blurt",
    allow_cloud: bool = True,
    timeout: float | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Query Homelab OS `/mcp` (`homelab_models_route`) with short timeout, TTL cache, and local fallback."""
    if not is_enabled():
        return {
            "ok": True,
            "source": "disabled",
            "lane": lane,
            "decision": "local_direct",
            "selected": None,
            "reason": "homelab routing disabled or no auth",
            "ms": 0,
        }

    key = (lane, caller, allow_cloud)
    now = time.monotonic()
    ttl = _cache_ttl_s()
    if use_cache and ttl > 0:
        with _cache_lock:
            hit = _cache.get(key)
            if hit and (now - hit[0]) <= ttl:
                cached = dict(hit[1])
                cached["source"] = "cache"
                cached["ms"] = 0
                return cached

    t0 = time.perf_counter()
    auth = _load_auth_header()
    eff_timeout = _timeout_s() if timeout is None else max(0.05, float(timeout))
    raw = _call_mcp_route(lane, caller, allow_cloud, eff_timeout, auth)
    ms = int((time.perf_counter() - t0) * 1000)

    if raw is not None:
        out = {
            "ok": bool(raw.get("ok", True)),
            "source": "mcp",
            "lane": raw.get("lane") or lane,
            "decision": str(raw.get("decision") or "local_direct"),
            "selected": raw.get("selected") if isinstance(raw.get("selected"), dict) else None,
            "candidates": raw.get("candidates") if isinstance(raw.get("candidates"), list) else [],
            "reason": str(raw.get("reason") or ""),
            "ms": ms,
        }
        if use_cache and ttl > 0:
            with _cache_lock:
                _cache[key] = (time.monotonic(), dict(out))
        audit_event(compact_meta(out))
        return out

    # N100 unreachable or timed out: fail-open to Blurt's own local default, cache briefly (5 s) to avoid
    # hammering a dead control plane on every window.
    fb = {
        "ok": False,
        "source": "fallback_local",
        "lane": lane,
        "decision": "local_direct",
        "selected": None,
        "candidates": [],
        "reason": "mcp_unreachable_or_timeout",
        "ms": ms,
    }
    if use_cache and ttl > 0:
        with _cache_lock:
            _cache[key] = (time.monotonic() - max(0.0, ttl - 5.0), dict(fb))
    audit_event(compact_meta(fb))
    return fb


def _lease_dir() -> Path:
    if env := (os.environ.get("BLURT_GPU_LEASE_DIR") or "").strip():
        return Path(os.path.expanduser(env))
    return DEFAULT_LEASE_DIR


def _max_vram_gb() -> float:
    if env := (os.environ.get("BLURT_GPU_MAX_VRAM_GB") or "").strip():
        try:
            return max(4.0, float(env))
        except ValueError:
            pass
    # Match Conductor/M5 unified-memory compute budget (48 GB dynamic pool on >= 64 GB Macs, else 32 GB)
    try:
        mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if mem_bytes >= 64 * (1024 ** 3):
            return 48.0
    except (OSError, ValueError, AttributeError):
        pass
    return 32.0


def _pid_alive(pid: Any) -> bool:
    try:
        n = int(pid)
    except (TypeError, ValueError):
        return False
    if n <= 1:
        return False
    try:
        os.kill(n, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


@contextlib.contextmanager
def _dir_lock(lease_dir: Path, timeout_s: float = 2.0) -> Iterator[None]:
    lease_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    (lease_dir / _QUEUE_DIRNAME).mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = lease_dir / _LOCK_FILENAME
    deadline = time.monotonic() + timeout_s
    fd: int | None = None
    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, json.dumps({"pid": os.getpid(), "at": int(time.time() * 1000)}).encode("utf-8"))
        except FileExistsError:
            try:
                st = os.lstat(lock_path)
                stale = (time.time() - st.st_mtime) > _LOCK_STALE_S
                if not stale:
                    try:
                        info = json.loads(lock_path.read_text(encoding="utf-8", errors="ignore"))
                        if info.get("pid") and not _pid_alive(info.get("pid")):
                            stale = True
                    except (OSError, ValueError):
                        pass
                if stale:
                    with contextlib.suppress(OSError):
                        lock_path.unlink()
                    continue
            except OSError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError("gpu_arbiter_lock_timeout")
            time.sleep(0.015)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            lock_path.unlink()


def _read_live_entries(dir_path: Path, now_ms: int) -> list[dict[str, Any]]:
    live: list[dict[str, Any]] = []
    if not dir_path.is_dir():
        return live
    for entry in dir_path.iterdir():
        if not entry.name.endswith(".json"):
            continue
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            data = json.loads(entry.read_text(encoding="utf-8"))
            expired = int(data.get("expiresAt") or 0) <= now_ms
            dead = data.get("checkPid") is not False and data.get("pid") and not _pid_alive(data.get("pid"))
            if expired or dead:
                with contextlib.suppress(OSError):
                    entry.unlink()
                continue
            live.append(data)
        except (OSError, ValueError, TypeError):
            with contextlib.suppress(OSError):
                entry.unlink()
    return live


@contextlib.contextmanager
def acquire_gpu_lease(
    model: str,
    estimated_vram_gb: int | float = 20,
    owner: str = "blurt",
    workload: str = "interactive",
    ttl_ms: int = 30_000,
    wait_ms: int = 0,
    lease_dir: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Acquire a pure-Python wire-compatible M5 GPU lease (`~/.conductor/run/gpu-leases/`) in <2 ms.

    Byte-for-byte compatible with Conductor/Orca's `gpu-arbiter.mjs` (`sa-gpu-lease`) without paying the
    ~236 ms Node.js CLI startup penalty on interactive dictation. Always removes its `lease-<id>.json`
    file on exit (with PID + TTL liveness fallback if the process crashes).
    """
    ldir = Path(os.path.expanduser(str(lease_dir))) if lease_dir else _lease_dir()
    clean_wl = (workload or "interactive").strip().lower()
    vram_needed = max(0.0, float(estimated_vram_gb or 18))
    is_heavy = clean_wl in ("batch_distill", "interactive") or vram_needed >= 12.0
    prio = _DEFAULT_PRIORITIES.get(clean_wl, 20)
    max_vram = _max_vram_gb()
    deadline = time.monotonic() + max(0.0, float(wait_ms) / 1000.0)

    lease_id: str | None = None
    lease_path: Path | None = None
    try:
        while True:
            now_ms = int(time.time() * 1000)
            try:
                with _dir_lock(ldir):
                    leases = _read_live_entries(ldir, now_ms)
                    waiters = _read_live_entries(ldir / _QUEUE_DIRNAME, now_ms)
                    active_vram = round(sum(float(l.get("estimatedVramGb") or 0) for l in leases), 1)
                    active_heavy = sum(1 for l in leases if l.get("heavy") is not False)
                    busy_reason: str | None = None
                    if is_heavy and active_heavy >= 1:
                        busy_reason = "heavy_slot_busy"
                    elif active_vram + vram_needed > max_vram:
                        busy_reason = "vram_budget_exceeded"
                    elif any(int(w.get("priority") or 0) > prio for w in waiters):
                        busy_reason = "higher_priority_waiting"

                    if not busy_reason:
                        lease_id = os.urandom(6).hex()
                        lease_obj = {
                            "id": lease_id,
                            "owner": str(owner or "blurt")[:64],
                            "workload": clean_wl,
                            "model": str(model or "")[:80],
                            "estimatedVramGb": vram_needed,
                            "heavy": is_heavy,
                            "priority": prio,
                            "pid": os.getpid(),
                            "checkPid": True,
                            "leaseDir": str(ldir),
                            "acquiredAt": now_ms,
                            "expiresAt": now_ms + max(1000, int(ttl_ms)),
                        }
                        lease_path = ldir / f"lease-{lease_id}.json"
                        fd = os.open(str(lease_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                        try:
                            os.write(fd, json.dumps(lease_obj, ensure_ascii=False).encode("utf-8"))
                        finally:
                            os.close(fd)
                        break
            except (OSError, TimeoutError) as e:
                yield {"acquired": False, "busy": False, "id": None, "skipped": True, "reason": f"lease_err_{type(e).__name__}"}
                return

            if time.monotonic() >= deadline:
                audit_event({"lane": "heavy_reasoning", "action": "lease_busy", "model": model, "reason": busy_reason})
                yield {"acquired": False, "busy": True, "id": None, "skipped": False, "reason": busy_reason}
                return
            time.sleep(0.05)

        yield {"acquired": True, "busy": False, "id": lease_id, "skipped": False, "reason": None}
    finally:
        if lease_path is not None:
            with contextlib.suppress(OSError, TimeoutError):
                with _dir_lock(ldir, timeout_s=1.0):
                    if lease_path.exists():
                        lease_path.unlink()


def decide_systemone(
    state: str,
    questions: dict[str, Any],
    timeout: float = 2.0,
    endpoint: str | None = None,
) -> dict[str, Any] | None:
    """Query local SenseNova-Decision-4B (`/v1/systemone`) for async background classification.

    Intended strictly for asynchronous/background gates (e.g. Auto-Learn `names` pre-filter, nocturnal
    `memfw` distillation triage) — never put in series on the interactive dictation hot path where PyTorch
    MPS would contend with MLX GPU. Returns the parsed JSON response or None on failure/offline.
    """
    ep = (endpoint or os.environ.get("BLURT_DECISION_URL") or "").strip()
    if not ep:
        dec = route("decision", caller="blurt", allow_cloud=False)
        sel = dec.get("selected") if isinstance(dec.get("selected"), dict) else {}
        routed = (sel.get("endpoint") or "").strip()
        ep = routed if routed.startswith(("http://", "https://")) else DEFAULT_SYSTEMONE_URL
    body = json.dumps({"state": state, "questions": questions}, ensure_ascii=False).encode("utf-8")
    try:
        req = urllib.request.Request(ep, data=body, method="POST", headers={"Content-Type": "application/json"})
        with _DIRECT_OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) and isinstance(data.get("answers"), dict) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


# ---------------------------------------------------------------------------
# HomeLab OS v2 Real-Time Telemetry (`L0_realtime`) & 5-Lane WorkQueue Client
# ---------------------------------------------------------------------------

_FORBIDDEN_TELEMETRY_KEYS = frozenset({
    "raw", "text", "transcript", "track_a", "track_b", "second", "third",
    "before", "after", "selection", "hint", "prompt", "key", "token", "secret", "password",
})
_TELEMETRY_SECRET_RE = __import__("re").compile(
    r"(?i)(?:sk-[a-z0-9_-]{12,}|ghp_[a-z0-9]{16,}|AIza[a-z0-9_-]{16,}|Bearer\s+\S+|\b\d{6}\b|\b\d{16,19}\b)"
)


def _workqueue_base_urls() -> list[str]:
    bases: list[str] = []
    for u in _mcp_urls():
        b = u[:-4] if u.endswith("/mcp") else u.rstrip("/")
        if b and b not in bases:
            bases.append(b)
    return bases


def sanitize_telemetry_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Strict privacy scrubber for N100 telemetry: strips any text/secret keys and sensitive strings."""
    if not isinstance(payload, dict):
        return {}
    clean: dict[str, Any] = {}
    for k, v in payload.items():
        kl = str(k).strip().lower()
        if not kl or kl in _FORBIDDEN_TELEMETRY_KEYS:
            continue
        if isinstance(v, (bool, int, float)) or v is None:
            clean[str(k)] = v
        elif isinstance(v, str):
            s = v.strip()[:120]
            if not _TELEMETRY_SECRET_RE.search(s):
                clean[str(k)] = s
    return clean


def _post_n100_json(path: str, body_obj: dict[str, Any], *, timeout: float = 0.30, method: str = "POST") -> dict[str, Any] | None:
    if not is_enabled():
        return None
    auth = _load_auth_header()
    if not auth:
        return None
    headers = {"Authorization": auth, "Accept": "application/json"}
    data: bytes | None = None
    if method != "GET":
        headers["Content-Type"] = "application/json"
        data = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
    deadline = time.monotonic() + max(0.05, float(timeout))
    for base in _workqueue_base_urls():
        rem = deadline - time.monotonic()
        if rem < 0.04:
            break
        try:
            req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
            with _DIRECT_OPENER.open(req, timeout=rem) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(parsed, dict):
                return parsed
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return None


def emit_workqueue_event(
    *,
    kind: str,
    node_id: str,
    backend: str,
    latency_ms: float,
    ok: bool = True,
    summary: str = "",
    payload: dict[str, Any] | None = None,
    lane: str = "L0_realtime",
    app: str = "blurt",
    error: str = "",
    timeout: float = 0.30,
) -> dict[str, Any] | None:
    """Synchronously POST one privacy-scrubbed event to N100 `/api/v2/workqueue/events` (<= 300ms)."""
    safe_summary = (summary or "").strip()[:160]
    if _TELEMETRY_SECRET_RE.search(safe_summary):
        safe_summary = "[redacted]"
    safe_payload = sanitize_telemetry_payload(payload)
    body: dict[str, Any] = {
        "lane": lane,
        "app": app,
        "kind": kind,
        "nodeId": node_id,
        "backend": backend,
        "latencyMs": round(max(0.0, float(latency_ms or 0.0)), 2),
        "ok": bool(ok),
        "summary": safe_summary,
        "payloadJson": json.dumps(safe_payload, ensure_ascii=False, separators=(",", ":")),
    }
    if error:
        safe_err = str(error).strip()[:160]
        if not _TELEMETRY_SECRET_RE.search(safe_err):
            body["error"] = safe_err
    return _post_n100_json("/api/v2/workqueue/events", body, timeout=timeout, method="POST")


def emit_workqueue_event_async(**kwargs: Any) -> None:
    """Fire-and-forget daemon telemetry push to N100 `L0_realtime` (0 ms hot-path overhead, fail-silent)."""
    if not is_enabled():
        return
    t = threading.Thread(target=emit_workqueue_event, kwargs=kwargs, daemon=True, name="blurt-wq-event")
    try:
        t.start()
    except RuntimeError:
        pass


_POWER_CACHE_LOCK = threading.Lock()
_POWER_CACHE: dict[str, Any] = {"mode": None, "ts": 0.0}
_POWER_CACHE_TTL_S = 30.0


def power_mode(timeout: float = 0.35, use_cache: bool = True) -> str | None:
    """Query N100 `/api/v2/overview` for optional `powerMode` (e.g. 'low-power' | 'normal'), cached 30 s."""
    if not is_enabled():
        return None
    now = time.monotonic()
    if use_cache:
        with _POWER_CACHE_LOCK:
            if _POWER_CACHE["ts"] > 0 and (now - _POWER_CACHE["ts"]) <= _POWER_CACHE_TTL_S:
                return _POWER_CACHE["mode"]
    res = _post_n100_json("/api/v2/overview", {}, timeout=timeout, method="GET")
    mode = str(res.get("powerMode") or "").strip().lower() if isinstance(res, dict) and res.get("powerMode") else None
    with _POWER_CACHE_LOCK:
        _POWER_CACHE.update(mode=mode, ts=time.monotonic())
    return mode


def wq_status(timeout: float = 1.5) -> dict[str, Any] | None:
    """GET N100 `/api/v2/workqueue?limit=5` (videoBoost state, breakers, lanes)."""
    return _post_n100_json("/api/v2/workqueue?limit=5", {}, timeout=timeout, method="GET")


def wq_enqueue(
    *,
    idempotency_key: str,
    kind: str,
    lane: str = "L4_background",
    app: str = "blurt",
    payload: dict[str, Any] | None = None,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    body = {
        "idempotencyKey": idempotency_key,
        "lane": lane,
        "app": app,
        "kind": kind,
        "payloadJson": json.dumps(sanitize_telemetry_payload(payload), ensure_ascii=False, separators=(",", ":")),
    }
    return _post_n100_json("/api/v2/workqueue/jobs/enqueue", body, timeout=timeout, method="POST")


def wq_claim(
    *,
    worker_id: str,
    allowed_lanes: list[str] | None = None,
    lease_ttl_ms: int = 300_000,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    body = {
        "workerId": worker_id,
        "leaseTtlMs": int(lease_ttl_ms),
        "allowedLanes": allowed_lanes or ["L4_background", "L3_batch"],
    }
    return _post_n100_json("/api/v2/workqueue/jobs/claim", body, timeout=timeout, method="POST")


def wq_complete(
    *,
    job_id: str,
    fence_token: int,
    result: dict[str, Any] | None = None,
    latency_ms: float = 0.0,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    body = {
        "jobId": job_id,
        "fenceToken": int(fence_token),
        "resultJson": json.dumps(sanitize_telemetry_payload(result), ensure_ascii=False, separators=(",", ":")),
        "latencyMs": round(max(0.0, float(latency_ms)), 2),
    }
    return _post_n100_json("/api/v2/workqueue/jobs/complete", body, timeout=timeout, method="POST")


def wq_fail(
    *,
    job_id: str,
    fence_token: int,
    error: str,
    timeout: float = 2.0,
) -> dict[str, Any] | None:
    safe_err = str(error or "failed").strip()[:240]
    if _TELEMETRY_SECRET_RE.search(safe_err):
        safe_err = "[redacted]"
    body = {"jobId": job_id, "fenceToken": int(fence_token), "error": safe_err}
    return _post_n100_json("/api/v2/workqueue/jobs/fail", body, timeout=timeout, method="POST")
