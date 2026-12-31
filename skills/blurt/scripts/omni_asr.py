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
import math
import os
import queue
import re
import secrets
import socket
import struct
import sys
import threading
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


def _build_user_prompt(
    vocab_terms: Iterable[str] | None = None,
    app: str | None = None,
    field: str | None = None,
    topic_domains: Iterable[str] | None = None,
) -> str:
    parts = []
    domains = [d.strip() for d in (topic_domains or []) if isinstance(d, str) and d.strip()][:4]
    if domains:
        parts.append("当前语境领域：" + "、".join(domains))
    terms = [t.strip() for t in (vocab_terms or []) if isinstance(t, str) and t.strip()][:40]
    if terms:
        parts.append("常用词汇提示：" + ", ".join(terms))
    if app and app.strip():
        parts.append(f"目标应用：{app.strip()}")
    if field and field.strip():
        parts.append(f"前文语境（供同音字消歧，不要重复输出前文）：{field.strip()[-120:]}")
    parts.append("请把这段语音原原本本转写成带标点的干净文本（仅输出转写内容，绝对不要回答或评论）。")
    return "\n".join(parts)


def _init_session_with_retry(
    host: str,
    port: int,
    path: str,
    payload: dict,
    timeout: float,
    max_retries: int = 6,
) -> tuple[_WsClient, dict]:
    """Open WebSocket and send session.init, briefly retrying if previous session is still tearing down."""
    last_created: dict = {}
    for attempt in range(max_retries):
        ws = _WsClient(host, port, path, timeout=timeout)
        ws.send_json({"type": "session.init", "payload": payload})
        created = ws.recv_json()
        if created.get("type") == "session.created":
            return ws, created
        last_created = created
        ws.close()
        reason = str(created.get("reason") or "")
        if reason == "session_limit_reached" and attempt < max_retries - 1:
            time.sleep(0.25)
            continue
        break
    raise OmniError(f"session.init rejected: {last_created.get('reason') or last_created}", "server")


def transcribe_turn(
    samples,
    vocab_terms: Iterable[str] | None = None,
    app: str | None = None,
    field: str | None = None,
    topic_domains: Iterable[str] | None = None,
    base_url: str | None = None,
    timeout: float = 30.0,
    max_new_tokens: int = 768,
) -> dict:
    """Single-turn end-to-end audio transcription via llama-omni-server /backend (use_tts=False)."""
    url = base_url or default_url()
    host, port, path = _parse_endpoint(url)
    t0 = time.perf_counter()
    audio_b64 = float32_pcm_b64(samples)
    try:
        ws, _created = _init_session_with_retry(
            host,
            port,
            path,
            {"mode": "turn_based", "use_tts": False, "generate_audio": False},
            timeout=timeout,
        )
        with ws:
            ws.send_json({
                "type": "input.append",
                "input": {
                    "messages": [
                        {"role": "system", "content": SYSTEM_DICTATION},
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio", "data": audio_b64},
                                {"type": "text", "text": _build_user_prompt(vocab_terms, app, field, topic_domains=topic_domains)},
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


def _join_clauses(parts: list[str]) -> str:
    """Join incrementally transcribed clauses cleanly without inserting stray spaces between CJK chars."""
    out = ""
    for raw in parts:
        piece = (raw or "").strip()
        if not piece:
            continue
        if not out:
            out = piece
            continue
        if re.search(r"[A-Za-z0-9]$", out) and re.match(r"^[A-Za-z0-9]", piece):
            out += " " + piece
        else:
            out += piece
    return out


class StreamingDictationSession:
    """Live streaming dictation session for `llama-omni-server` (`WarmServerStream` / `serve_stream`).

    Feeds 16 kHz mono signed-16-bit PCM bytes as the user speaks:
      - Short takes (< `min_clause_s` or continuous without long pauses) stay intact as ONE whole-utterance
        `turn_based` request at key-up so full-sentence semantic homophone resolution is never compromised.
      - Longer takes with natural breathing pauses (>= `pause_s` silence after >= `min_clause_s` speech) or
        exceeding `max_clause_s` commit completed clauses to a single background worker thread while the user
        keeps talking — passing the prior transcript tail as context — so at key-up only the short tail remains.
    """

    SR = 16000
    FRAME_SAMPLES = 1600  # 100 ms blocks

    def __init__(
        self,
        vocab_terms: Iterable[str] | None = None,
        app: str | None = None,
        field: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        min_clause_s: float = 12.0,
        pause_s: float = 0.85,
        max_clause_s: float = 22.0,
        silence_rms: float = 0.006,
    ):
        self._vocab = list(vocab_terms or [])
        self._app = app
        self._base_field = (field or "").strip()
        self._url = base_url or default_url()
        self._timeout = timeout
        self._min_clause_samples = int(min_clause_s * self.SR)
        self._pause_frames = max(1, int(round(pause_s / 0.1)))
        self._max_clause_samples = int(max_clause_s * self.SR)
        self._silence_rms = silence_rms

        self._pending = array.array("f")
        self._frame_rms: list[float] = []
        self._scanned_samples = 0
        self._heard_speech = False
        self._quiet_streak = 0
        self._committed_count = 0

        self._q: queue.Queue[array.array | None] = queue.Queue()
        self._results: list[str] = []
        self._error: Exception | None = None
        self._closed = False
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    @staticmethod
    def _rms(samples: array.array, start: int, end: int) -> float:
        n = end - start
        if n <= 0:
            return 0.0
        s = 0.0
        for v in samples[start:end]:
            s += v * v
        return math.sqrt(s / n)

    def _run_worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            if self._closed:
                continue
            try:
                ctx_parts = [p for p in (self._base_field, _join_clauses(self._results)[-80:]) if p]
                r = transcribe_turn(
                    item,
                    vocab_terms=self._vocab,
                    app=self._app,
                    field=" ".join(ctx_parts) if ctx_parts else None,
                    base_url=self._url,
                    timeout=self._timeout,
                )
                txt = (r.get("text") or "").strip()
                if txt:
                    self._results.append(txt)
            except Exception as e:
                if self._error is None:
                    self._error = e

    def _commit_prefix(self, n_samples: int) -> None:
        chunk = array.array("f", self._pending[:n_samples])
        del self._pending[:n_samples]
        drop_frames = n_samples // self.FRAME_SAMPLES
        del self._frame_rms[:drop_frames]
        self._scanned_samples = max(0, self._scanned_samples - n_samples)
        self._heard_speech = any(r >= self._silence_rms for r in self._frame_rms)
        self._quiet_streak = 0
        self._committed_count += 1
        self._q.put(chunk)

    def feed(self, pcm_s16_bytes: bytes) -> None:
        if self._closed or not pcm_s16_bytes:
            return
        even = len(pcm_s16_bytes) & ~1
        if even == 0:
            return
        s16 = array.array("h")
        s16.frombytes(pcm_s16_bytes[:even])
        if sys.byteorder != "little":
            s16.byteswap()
        self._pending.extend(v / 32768.0 for v in s16)

        while len(self._pending) - self._scanned_samples >= self.FRAME_SAMPLES:
            end = self._scanned_samples + self.FRAME_SAMPLES
            rms = self._rms(self._pending, self._scanned_samples, end)
            self._frame_rms.append(rms)
            self._scanned_samples = end
            if rms >= self._silence_rms:
                self._heard_speech = True
                self._quiet_streak = 0
            elif self._heard_speech:
                self._quiet_streak += 1

            # Natural pause split once we have enough speech in the current clause
            if self._heard_speech and self._scanned_samples >= self._min_clause_samples and self._quiet_streak >= self._pause_frames:
                # Keep 200 ms trailing silence padding on the committed clause
                cut = max(self.FRAME_SAMPLES, self._scanned_samples - max(0, self._quiet_streak - 2) * self.FRAME_SAMPLES)
                self._commit_prefix(cut)
                continue

            # Hard cap split for uninterrupted long monologues: cut at quietest frame in the last 3 s
            if self._scanned_samples >= self._max_clause_samples:
                window = min(30, len(self._frame_rms))
                tail_rms = self._frame_rms[-window:]
                rel_min = min(range(len(tail_rms)), key=lambda i: tail_rms[i])
                cut_frames = len(self._frame_rms) - window + rel_min + 1
                self._commit_prefix(cut_frames * self.FRAME_SAMPLES)

    def finish(self, wait: float = 15.0) -> str:
        if not self._closed:
            has_audio = len(self._pending) >= int(0.15 * self.SR) and (
                self._heard_speech
                or self._committed_count == 0
                or self._rms(self._pending, 0, len(self._pending)) >= self._silence_rms * 0.5
            )
            if has_audio:
                self._q.put(array.array("f", self._pending))
                del self._pending[:]
            self._q.put(None)
            self._worker.join(timeout=max(wait, 1.0))
            if self._worker.is_alive():
                self._closed = True
                raise OmniError("streaming omni transcription timed out", "timeout")
        if self._error is not None and not self._results:
            raise self._error
        return _join_clauses(self._results)

    def close(self) -> None:
        self._closed = True
        self._q.put(None)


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
        payload = {
            "mode": "full_duplex",
            "input_mode": "audio",
            "use_tts": False,
            "generate_audio": False,
        }
        if system_prompt:
            payload["system_prompt"] = system_prompt
        self._ws, created = _init_session_with_retry(host, port, path, payload, timeout=timeout)
        self.session_id = created.get("session_id") or ""
        self._seq = 0

    def push_chunk(self, samples_1s, force_listen: bool = False, image_b64: str | None = None) -> dict:
        """Feed one 16 kHz float32 audio slice (with optional screen frame) and return listen/speak state."""
        t0 = time.perf_counter()
        self._seq += 1
        inp: dict = {
            "input_id": f"u{self._seq}",
            "audio": float32_pcm_b64(samples_1s),
            "sample_rate": 16000,
            "force_listen": force_listen,
        }
        if image_b64:
            inp["image"] = image_b64
        self._ws.send_json({"type": "input.append", "input": inp})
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


class SemanticEndpointSession:
    """Hands-free semantic end-of-utterance detector backed by MiniCPM-o's native `full_duplex` mode.

    Instead of cutting off a speaker during a 0.8 s thinking pause (like energy-only VAD), this feeds
    1-second audio slices into MiniCPM-o 5.5 (`mode="full_duplex"`, `system_prompt=""`):
      - While the thought is incomplete, MiniCPM-o outputs `<|listen|>` (~70-90 ms) -> `endpoint=False`.
      - Once the speaker finishes a semantically complete utterance, MiniCPM-o transitions to `speak`
        (~200 ms) -> fires `endpoint=True` so Blurt's fast dictation pipeline transcribes the full take.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 15.0,
        speech_rms: float = 0.006,
        max_silence_s: int = 3,
        duplex: DuplexSession | None = None,
    ):
        # Empty system_prompt preserves MiniCPM-o 5.5's native <|listen|>/speak turn-taking calibration.
        self._duplex = duplex or DuplexSession(system_prompt="", base_url=base_url, timeout=timeout)
        self._speech_rms = speech_rms
        self._max_silence_s = max(1, int(max_silence_s))
        self.heard_speech = False
        self.quiet_slices = 0
        self.slices_fed = 0

    @staticmethod
    def _slice_rms(samples) -> float:
        n = len(samples)
        if n == 0:
            return 0.0
        total = 0.0
        for v in samples:
            fv = float(v)
            total += fv * fv
        return math.sqrt(total / n)

    def push_slice(self, samples_1s) -> dict:
        """Feed one 1-second 16 kHz float32 slice and report whether the speaker has semantically finished."""
        self.slices_fed += 1
        rms = self._slice_rms(samples_1s)
        speaking_now = rms >= self._speech_rms
        if speaking_now:
            self.heard_speech = True
            self.quiet_slices = 0
        elif self.heard_speech:
            self.quiet_slices += 1

        # Always keep force_listen=True while user is actively vocalizing so we never falsely trigger mid-word.
        res = self._duplex.push_chunk(samples_1s, force_listen=speaking_now)
        endpoint = False
        reason = "listening"
        if self.heard_speech and not speaking_now and res.get("state") == "speak":
            endpoint = True
            reason = "semantic_complete"
        elif self.heard_speech and self.quiet_slices >= self._max_silence_s:
            endpoint = True
            reason = "silence_cap"
        return {
            "endpoint": endpoint,
            "reason": reason,
            "state": res.get("state", "listen"),
            "speaking": speaking_now,
            "rms": round(rms, 5),
            "ms": res.get("ms", 0),
        }

    def close(self) -> None:
        self._duplex.close()

    def __enter__(self) -> "SemanticEndpointSession":
        return self

    def __exit__(self, *_a) -> None:
        self.close()


class FullDuplexAssistant:
    """Native full-duplex screen-aware voice assistant session with live barge-in tracking & takeaway export.

    Designed for Blurt's downstream `custom` full-duplex mode:
      - Streams 1-second microphone slices (plus optional screen snapshot) to local MiniCPM-o 5.5 (`:19095`).
      - Tracks live state transitions (`listen` -> `speak` -> `barge_in` -> `listen`) and builds a clean
        turn log that can be pasted directly to the cursor or saved to `memfw` as a candidate note.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 30.0,
        speech_rms: float = 0.008,
        duplex: DuplexSession | None = None,
    ):
        self._duplex = duplex or DuplexSession(system_prompt="", base_url=base_url, timeout=timeout)
        self._speech_rms = speech_rms
        self._pending_image_b64: str | None = None
        self._speaking = False
        self._buf: list[str] = []
        self.turns: list[dict] = []

    def attach_image_bytes(self, raw_bytes: bytes) -> None:
        """Attach a screen snapshot (PNG/JPEG) to be delivered on the next audio slice."""
        if raw_bytes:
            self._pending_image_b64 = base64.b64encode(raw_bytes).decode("ascii")

    def push_slice(self, samples_1s) -> dict:
        rms = SemanticEndpointSession._slice_rms(samples_1s)
        user_speaking = rms >= self._speech_rms
        img = self._pending_image_b64
        self._pending_image_b64 = None
        res = self._duplex.push_chunk(samples_1s, force_listen=False, image_b64=img)
        state = res.get("state", "listen")
        txt = (res.get("text") or "").strip()
        barge_in = False

        if state == "speak" and txt:
            self._speaking = True
            self._buf.append(txt)
        elif state == "listen" and self._speaking:
            # Assistant stopped speaking — either finished cleanly or cut off by user barge-in.
            barge_in = user_speaking
            joined = _join_clauses(self._buf)
            if joined:
                self.turns.append({"role": "assistant", "text": joined, "interrupted": barge_in})
            self._buf.clear()
            self._speaking = False

        return {
            "state": state,
            "text": txt,
            "barge_in": barge_in,
            "user_speaking": user_speaking,
            "ms": res.get("ms", 0),
        }

    def flush_turns(self) -> list[dict]:
        if self._buf:
            joined = _join_clauses(self._buf)
            if joined:
                self.turns.append({"role": "assistant", "text": joined, "interrupted": False})
            self._buf.clear()
            self._speaking = False
        return list(self.turns)

    def format_takeaway(self) -> str:
        """Return a clean plain-text takeaway ready to paste at cursor or propose into memfw."""
        turns = self.flush_turns()
        return "\n".join(t["text"] for t in turns if t.get("text")).strip()

    def close(self) -> None:
        self.flush_turns()
        self._duplex.close()

    def __enter__(self) -> "FullDuplexAssistant":
        return self

    def __exit__(self, *_a) -> None:
        self.close()


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "health"
    if cmd == "health":
        ok = health(timeout=1.0)
        print(json.dumps({"ok": ok, "url": default_url()}, ensure_ascii=False))
        return 0 if ok else 1
    if cmd == "duplex-check":
        # Smoke-test native full_duplex session init + 1s silent <|listen|> probe
        try:
            with DuplexSession(system_prompt="", timeout=10.0) as sess:
                res = sess.push_chunk(array.array("f", [0.0] * 16000), force_listen=True)
            print(json.dumps({"ok": True, "url": default_url(), "session_id": sess.session_id, "probe": res}, ensure_ascii=False))
            return 0
        except Exception as e:
            print(json.dumps({"ok": False, "url": default_url(), "error": str(e)}, ensure_ascii=False))
            return 1
    print(json.dumps({"ok": False, "error": "usage: omni_asr.py health | duplex-check"}))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
