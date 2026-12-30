"""Tests for stdlib MiniCPM-o (`llama-omni-server`) WebSocket client and transcribe backend.

Uses an in-process RFC 6455 loopback server on 127.0.0.1:0 — zero network, zero external packages.

  uv run --with pytest pytest tests/test_omni_asr.py -q
"""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "blurt" / "scripts"))
import omni_asr as O  # noqa: E402

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class FakeOmniServer:
    """Minimal loopback server speaking llama-omni-server's GET /health and WS /backend."""

    def __init__(self, reply_text: str = "你既然怀疑老子用 AI，我就明确告诉你。"):
        self.reply_text = reply_text
        self.seen: list[dict] = []
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.sock.listen(4)
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        self.sock.settimeout(0.2)
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _recv_exact(conn: socket.socket, buf: bytearray, n: int) -> bytes:
        while len(buf) < n:
            ch = conn.recv(65536)
            if not ch:
                raise EOFError
            buf.extend(ch)
        out = bytes(buf[:n])
        del buf[:n]
        return out

    @classmethod
    def _recv_ws(cls, conn: socket.socket, buf: bytearray) -> dict | None:
        b1, b2 = cls._recv_exact(conn, buf, 2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", cls._recv_exact(conn, buf, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", cls._recv_exact(conn, buf, 8))[0]
        mask = cls._recv_exact(conn, buf, 4) if masked else None
        payload = cls._recv_exact(conn, buf, length) if length else b""
        if mask:
            payload = bytes(payload[i] ^ mask[i & 3] for i in range(len(payload)))
        if opcode == 0x8:
            return None
        return json.loads(payload.decode("utf-8"))

    @staticmethod
    def _send_ws(conn: socket.socket, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        hdr = bytearray([0x81])
        n = len(data)
        if n < 126:
            hdr.append(n)
        elif n < (1 << 16):
            hdr.append(126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(127)
            hdr.extend(struct.pack("!Q", n))
        conn.sendall(bytes(hdr) + data)

    def _handle(self, conn: socket.socket):
        with conn:
            conn.settimeout(5)
            raw = b""
            while b"\r\n\r\n" not in raw:
                ch = conn.recv(4096)
                if not ch:
                    return
                raw += ch
            head, _, rest = raw.partition(b"\r\n\r\n")
            lines = head.decode("latin1").split("\r\n")
            req_line = lines[0]
            if req_line.startswith("GET /health "):
                body = b'{"engine":"comni","status":"ok"}'
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
                return
            hdrs = {k.lower().strip(): v.strip() for l in lines[1:] if ":" in l for k, v in [l.split(":", 1)]}
            accept = base64.b64encode(hashlib.sha1((hdrs["sec-websocket-key"] + _WS_GUID).encode()).digest()).decode()
            conn.sendall(
                f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n".encode("ascii")
            )
            buf = bytearray(rest)
            mode = "turn_based"
            duplex_count = 0
            try:
                while True:
                    msg = self._recv_ws(conn, buf)
                    if msg is None:
                        break
                    self.seen.append(msg)
                    mtype = msg.get("type")
                    if mtype == "session.init":
                        mode = (msg.get("payload") or {}).get("mode", "turn_based")
                        self._send_ws(conn, {"type": "session.created", "session_id": "s1", "mode": mode})
                    elif mtype == "input.append":
                        if mode == "turn_based":
                            self._send_ws(conn, {"type": "response.output.delta", "kind": "text", "text": self.reply_text[:6]})
                            self._send_ws(conn, {"type": "response.output.delta", "kind": "text", "text": self.reply_text[6:]})
                            self._send_ws(conn, {
                                "type": "response.done",
                                "text": self.reply_text,
                                "metrics": {"backend": "llama.cpp-omni", "prefill_ms": 120.0, "generate_ms": 340.0},
                            })
                        else:
                            duplex_count += 1
                            if duplex_count < 3:
                                self._send_ws(conn, {"type": "response.output.delta", "kind": "listen"})
                            else:
                                self._send_ws(conn, {"type": "response.output.delta", "kind": "text", "text": self.reply_text})
                                self._send_ws(conn, {"type": "response.done", "text": self.reply_text})
            except (EOFError, OSError):
                pass

    def close(self):
        self._stop = True
        self.sock.close()


@pytest.fixture()
def fake_omni():
    srv = FakeOmniServer()
    yield srv
    srv.close()


def test_health_and_turn_based_large_pcm_payload(fake_omni):
    assert O.health(fake_omni.url) is True
    assert O.health("http://127.0.0.1:1") is False

    # 2 seconds of 16kHz float32 audio = 128 KB raw -> >170 KB base64 (exercises 64-bit WS frame length)
    samples = [0.01 * (i % 10) for i in range(32000)]
    r = O.transcribe_turn(samples, vocab_terms=["ORCA", "MEMFW"], app="Antigravity", base_url=fake_omni.url)
    assert r["text"] == fake_omni.reply_text
    assert r["prefill_ms"] == 120.0 and r["generate_ms"] == 340.0

    init_msg = fake_omni.seen[0]
    assert init_msg["payload"]["mode"] == "turn_based" and init_msg["payload"]["use_tts"] is False
    append_msg = fake_omni.seen[1]
    parts = append_msg["input"]["messages"][1]["content"]
    assert parts[0]["type"] == "audio" and len(base64.b64decode(parts[0]["data"])) == 32000 * 4
    assert "ORCA, MEMFW" in parts[1]["text"] and "Antigravity" in parts[1]["text"]


def test_full_duplex_session_handles_listen_and_speak_slices(fake_omni):
    chunk = [0.0] * 16000
    with O.DuplexSession(base_url=fake_omni.url) as sess:
        assert sess.session_id == "s1"
        r1 = sess.push_chunk(chunk)
        r2 = sess.push_chunk(chunk)
        r3 = sess.push_chunk(chunk)
    assert r1["state"] == "listen" and r1["text"] == ""
    assert r2["state"] == "listen" and r2["text"] == ""
    assert r3["state"] == "speak" and r3["done"] is True and r3["text"] == fake_omni.reply_text


def test_transcribe_minicpm_omni_backend(fake_omni, monkeypatch):
    import argparse
    import numpy as np
    import transcribe as T

    monkeypatch.setenv("BLURT_OMNI_URL", fake_omni.url)
    m = T.entry("minicpm-o-omni")
    assert m is not None and T.installed(m) is True
    backend = T.MiniCpmOmni(argparse.Namespace(language=None, model=None))
    backend.set_vocab([{"term": "ORCA"}, {"term": "MEMFW"}])
    segs = backend.transcribe(np.zeros(16000, dtype=np.float32))
    assert len(segs) == 1 and segs[0][2] == fake_omni.reply_text and segs[0][3] == "zh"
