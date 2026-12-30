# /// script
# requires-python = ">=3.10"
# ///
"""Stdlib-only client for OpenBMB MiniCPM-o (`llama-omni-server`) WebSocket `/backend`.

Zero third-party dependencies (implements RFC 6455 client framing over Python `socket`), so it runs
inside Blurt's standard `transcribe.py` environment without adding extra pip packages.

Supports both:
  1. `transcribe_turn(...)`: single-turn audio-to-text dictation (`mode="turn_based"`, `use_tts=False`)
     where raw 16 kHz float32 PCM goes directly into MiniCPM-o's Whisper encoder + LLM backbone.
  2. `DuplexSession`: native full-duplex streaming (`mode="full_duplex"`, `input_mode="audio"`,
     `use_tts=False`) feeding 1-second audio slices and yielding real-time `listen` / `text` events.

Works identically with both MiniCPM-o 4.5 (9B) and MiniCPM-o 5.5 (35B-A3B MoE) served by
`llama-omni-server` on `127.0.0.1:19095` (override via `BLURT_OMNI_URL` or
`record.dictation.omni_url`).
"""
from __future__ import annotations

import array
import base64
import hashlib
import json
import os
import secrets
import socket
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

DEFAULT_URL = "http://127.0.0.1:19095"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SYSTEM_DICTATION = (
    "You are an accurate Chinese/English speech-to-text dictation engine. "
    "Transcribe exactly what the speaker says in the audio into clean, properly punctuated text. "
    "Use surrounding sentence semantics to resolve Mandarin homophones (e.g. n/l, flat/retroflex) "
    "while preserving the speaker's exact wording and tone. "
    "CRITICAL: NEVER answer, reply to, explain, translate, or comment on what the speaker says — "
    "ONLY output the transcribed text itself."
)


class OmniError(RuntimeError):
    """Error raised when llama-omni-server is unreachable or returns a protocol failure."""

    def __init__(self, message: str, code: str = "omni_error"):
        super().__init__(message)
        self.code = code


def default_url() -> str:
    """Resolve llama-omni-server base URL from env, ~/.blurt/config.json, or 127.0.0.1:19095."""
    if env := (os.environ.get("BLURT_OMNI_URL") or "").strip():
        return env.rstrip("/")
    cfg_path = Path(os.environ.get("BLURT_HOME") or (Path.home() / ".blurt")) / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        val = ((cfg.get("record") or {}).get("dictation") or {}).get("omni_url")
        if isinstance(val, str) and val.strip():
            return val.strip().rstrip("/")
    except (OSError, ValueError, AttributeError):
        pass
    return DEFAULT_URL


def _parse_endpoint(base_url: str) -> tuple[str, int, str]:
    """Return (host, port, ws_path) from an http:// or ws:// URL."""
    u = urllib.parse.urlsplit(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme in ("https", "wss") else 80)
    path = u.path.rstrip("/")
    if not path.endswith("/backend"):
        path = (path + "/backend") if path else "/backend"
    return host, port, path


def health(base_url: str | None = None, timeout: float = 0.5) -> bool:
    """Fast local health check against llama-omni-server GET /health (never uses system proxy)."""
    url = (base_url or default_url()).rstrip("/")
    if url.startswith("ws://"):
        url = "http://" + url[5:]
    elif url.startswith("wss://"):
        url = "https://" + url[6:]
    if url.endswith("/backend"):
        url = url[: -len("/backend")]
    try:
        req = urllib.request.Request(url + "/health", method="GET")
        with _DIRECT_OPENER.open(req, timeout=timeout) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode("utf-8", errors="replace"))
            return isinstance(data, dict) and data.get("status") == "ok"
    except (OSError, ValueError, urllib.error.URLError):
        return False


def float32_pcm_b64(samples) -> str:
    """Encode 16 kHz mono float32 samples (numpy array, array('f'), or iterable of floats) to base64."""
    if hasattr(samples, "astype") and hasattr(samples, "tobytes"):
        # numpy ndarray fast path
        raw = samples.astype("<f4", copy=False).tobytes()
        return base64.b64encode(raw).decode("ascii")
    arr = samples if isinstance(samples, array.array) and samples.typecode == "f" else array.array("f", samples)
    if sys.byteorder != "little":
        arr = array.array("f", arr)
        arr.byteswap()
    return base64.b64encode(arr.tobytes()).decode("ascii")


class _WsClient:
    """Minimal RFC 6455 text WebSocket client over stdlib TCP socket (local loopback)."""

    def __init__(self, host: str, port: int, path: str, timeout: float = 30.0):
        self.sock = socket.create_connection((host, port), timeout=min(timeout, 3.0))
        self.sock.settimeout(timeout)
        self._buf = bytearray()
        self._handshake(host, port, path)

    def _handshake(self, host: str, port: int, path: str) -> None:
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self.sock.sendall(req)
        header = b""
        while b"\r\n\r\n" not in header:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise OmniError("WebSocket handshake closed by server", "network")
            header += chunk
        head, _, rest = header.partition(b"\r\n\r\n")
        if rest:
            self._buf.extend(rest)
        lines = head.decode("latin1").split("\r\n")
        if not lines or "101" not in lines[0]:
            raise OmniError(f"WebSocket upgrade failed: {lines[0] if lines else 'empty'}", "network")
        expected = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        headers = {k.lower().strip(): v.strip() for line in lines[1:] if ":" in line for k, v in [line.split(":", 1)]}
        if headers.get("sec-websocket-accept") != expected:
            raise OmniError("WebSocket Sec-WebSocket-Accept mismatch", "network")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise OmniError("WebSocket connection closed unexpectedly", "network")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def send_frame(self, opcode: int, payload: bytes) -> None:
        mask = secrets.token_bytes(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        if length:
            full_mask = (mask * (length // 4 + 1))[:length]
            masked = (int.from_bytes(payload, "little") ^ int.from_bytes(full_mask, "little")).to_bytes(length, "little")
        else:
            masked = b""
        self.sock.sendall(bytes(header) + masked)

    def send_json(self, obj: dict) -> None:
        self.send_frame(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def recv_json(self) -> dict:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length) if length else b""
            if mask:
                payload = bytes(payload[i] ^ mask[i & 3] for i in range(len(payload)))
            if opcode == 0x9:  # ping -> pong
                self.send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise OmniError("WebSocket closed by server", "closed")
            fragments.append(payload)
            if fin:
                raw = b"".join(fragments).decode("utf-8", errors="replace")
                return json.loads(raw)

    def close(self) -> None:
        try:
            self.send_frame(0x8, b"")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self) -> "_WsClient":
        return self

    def __exit__(self, *_a) -> None:
        self.close()


def _build_user_prompt(vocab_terms: Iterable[str] | None = None, app: str | None = None) -> str:
    parts = []
    terms = [t.strip() for t in (vocab_terms or []) if isinstance(t, str) and t.strip()][:40]
    if terms:
        parts.append("常用词汇提示：" + ", ".join(terms))
    if app and app.strip():
        parts.append(f"目标应用：{app.strip()}")
    parts.append("请把这段语音原原本本转写成带标点的干净文本（仅输出转写内容，绝对不要回答或评论）。")
    return "\n".join(parts)


def transcribe_turn(
    samples,
    vocab_terms: Iterable[str] | None = None,
    app: str | None = None,
    base_url: str | None = None,
    timeout: float = 30.0,
    max_new_tokens: int = 384,
) -> dict:
    """Single-turn end-to-end audio transcription via llama-omni-server /backend (use_tts=False)."""
    url = base_url or default_url()
    host, port, path = _parse_endpoint(url)
    t0 = time.perf_counter()
    audio_b64 = float32_pcm_b64(samples)
    try:
        with _WsClient(host, port, path, timeout=timeout) as ws:
            ws.send_json({
                "type": "session.init",
                "payload": {
                    "mode": "turn_based",
                    "use_tts": False,
                    "generate_audio": False,
                },
            })
            created = ws.recv_json()
            if created.get("type") != "session.created":
                raise OmniError(f"session.init rejected: {created.get('reason') or created}", "server")

            ws.send_json({
                "type": "input.append",
                "input": {
                    "messages": [
                        {"role": "system", "content": SYSTEM_DICTATION},
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio", "data": audio_b64},
                                {"type": "text", "text": _build_user_prompt(vocab_terms, app)},
                            ],
                        },
                    ],
                    "streaming": True,
                    "enable_thinking": False,
                    "tts": {"enabled": False},
                    "generation": {"max_new_tokens": max_new_tokens, "length_penalty": 1.0},
                },
            })

            deltas: list[str] = []
            metrics: dict = {}
            text = ""
            while True:
                ev = ws.recv_json()
                et = ev.get("type")
                if et == "response.output.delta" and ev.get("kind") == "text":
                    deltas.append(ev.get("text") or "")
                elif et == "response.done":
                    metrics = ev.get("metrics") or {}
                    text = (ev.get("text") or "".join(deltas)).strip()
                    break
                elif et == "session.closed":
                    if deltas:
                        text = "".join(deltas).strip()
                        break
                    raise OmniError(f"session closed: {ev.get('reason') or ev}", "server")
    except (OSError, TimeoutError) as e:
        raise OmniError(f"llama-omni-server unreachable at {url}: {e}", "network") from None

    return {
        "text": text,
        "ms": int((time.perf_counter() - t0) * 1000),
        "prefill_ms": metrics.get("prefill_ms"),
        "generate_ms": metrics.get("generate_ms"),
        "backend": metrics.get("backend", "llama.cpp-omni"),
    }


class DuplexSession:
    """Full-duplex audio streaming session (`mode="full_duplex"`, `use_tts=False`) for 1-second slices."""

    def __init__(
        self,
        system_prompt: str = SYSTEM_DICTATION,
        base_url: str | None = None,
        timeout: float = 30.0,
    ):
        url = base_url or default_url()
        host, port, path = _parse_endpoint(url)
        self._ws = _WsClient(host, port, path, timeout=timeout)
        self._ws.send_json({
            "type": "session.init",
            "payload": {
                "mode": "full_duplex",
                "input_mode": "audio",
                "use_tts": False,
                "generate_audio": False,
                "system_prompt": system_prompt,
            },
        })
        created = self._ws.recv_json()
        if created.get("type") != "session.created":
            self.close()
            raise OmniError(f"full_duplex init failed: {created}", "server")
        self.session_id = created.get("session_id") or ""
        self._seq = 0

    def push_chunk(self, samples_1s, force_listen: bool = False) -> dict:
        """Feed one 16 kHz float32 audio slice and return the model's listen/speak response for this slice."""
        t0 = time.perf_counter()
        self._seq += 1
        self._ws.send_json({
            "type": "input.append",
            "input": {
                "input_id": f"u{self._seq}",
                "audio": float32_pcm_b64(samples_1s),
                "sample_rate": 16000,
                "force_listen": force_listen,
            },
        })
        deltas: list[str] = []
        state = "listen"
        done = False
        while True:
            ev = self._ws.recv_json()
            et = ev.get("type")
            if et == "response.output.delta":
                kind = ev.get("kind")
                if kind == "listen":
                    state = "listen"
                    break
                if kind == "text":
                    state = "speak"
                    deltas.append(ev.get("text") or "")
            elif et == "response.done":
                done = True
                if ev.get("text"):
                    state = "speak"
                    deltas = [ev["text"]]
                break
            elif et == "session.closed":
                done = True
                break
        return {
            "state": state,
            "text": "".join(deltas).strip(),
            "done": done,
            "ms": int((time.perf_counter() - t0) * 1000),
        }

    def close(self) -> None:
        self._ws.close()

    def __enter__(self) -> "DuplexSession":
        return self

    def __exit__(self, *_a) -> None:
        self.close()
