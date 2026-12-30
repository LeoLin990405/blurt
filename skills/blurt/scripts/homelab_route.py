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
DEFAULT_TIMEOUT_S = 0.5
DEFAULT_CACHE_TTL_S = 10.0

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
        "reason": "mcp_unreachable_or_timeout",
        "ms": ms,
    }
    if use_cache and ttl > 0:
        with _cache_lock:
            _cache[key] = (time.monotonic() - max(0.0, ttl - 5.0), dict(fb))
    audit_event(compact_meta(fb))
    return fb


def _lease_bin() -> str | None:
    if env := (os.environ.get("BLURT_GPU_LEASE_BIN") or "").strip():
        return env if os.path.isfile(env) else None
    found = shutil.which("sa-gpu-lease")
    if found:
        return found
    home_bin = os.path.expanduser("~/bin/sa-gpu-lease")
    return home_bin if os.path.isfile(home_bin) else None


@contextlib.contextmanager
def acquire_gpu_lease(
    model: str,
    estimated_vram_gb: int | float = 20,
    owner: str = "blurt",
    workload: str = "interactive",
    ttl_ms: int = 30_000,
    wait_ms: int = 0,
) -> Iterator[dict[str, Any]]:
    """Acquire a non-blocking M5 GPU lease via `~/bin/sa-gpu-lease` and always release it on exit.

    Yields `{"acquired": bool, "busy": bool, "id": str | None, "skipped": bool, "reason": str | None}`.
    Interactive dictation passes `wait_ms=0` so it NEVER stalls in a GPU queue; if busy (exit 75),
    `yield` returns `{"acquired": False, "busy": True, ...}` and the caller immediately downgrades.
    """
    bin_path = _lease_bin()
    if not bin_path:
        yield {"acquired": False, "busy": False, "id": None, "skipped": True, "reason": "lease_bin_missing"}
        return

    lease_id: str | None = None
    try:
        cmd = [
            bin_path,
            "acquire",
            "--owner", owner,
            "--workload", workload,
            "--model", model or "unknown",
            "--vram", str(int(round(float(estimated_vram_gb or 18)))),
            "--ttl-ms", str(int(ttl_ms)),
            "--wait-ms", str(int(wait_ms)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0)
        info: dict[str, Any] = {}
        try:
            info = json.loads(proc.stdout or "{}")
        except ValueError:
            pass
        if proc.returncode == 0 and info.get("ok"):
            lease = info.get("lease") if isinstance(info.get("lease"), dict) else {}
            lease_id = lease.get("id") or info.get("id")
            yield {"acquired": True, "busy": False, "id": lease_id, "skipped": False, "reason": None}
        elif proc.returncode == 75:
            audit_event({"lane": "heavy_reasoning", "action": "lease_busy", "model": model, "reason": info.get("reason")})
            yield {"acquired": False, "busy": True, "id": None, "skipped": False, "reason": str(info.get("reason") or "lease_busy")}
        else:
            # Unexpected CLI error: fail-open rather than breaking dictation
            yield {"acquired": False, "busy": False, "id": None, "skipped": True, "reason": f"lease_rc_{proc.returncode}"}
    except (OSError, subprocess.SubprocessError) as e:
        yield {"acquired": False, "busy": False, "id": None, "skipped": True, "reason": f"lease_err_{type(e).__name__}"}
    finally:
        if lease_id:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run([bin_path, "release", "--id", str(lease_id)], capture_output=True, timeout=2.0)
