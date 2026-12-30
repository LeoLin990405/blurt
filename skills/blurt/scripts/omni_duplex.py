# /// script
# requires-python = ">=3.10"
# ///
"""Live Full-Duplex Screen-Aware Voice Assistant & Semantic-VAD runner for Blurt (`custom` branch).

Uses macOS `ffmpeg` (`avfoundation`) + `screencapture` + local `MiniCPM-o 5.5` (`:19095`, `mode="full_duplex"`)
with zero third-party Python dependencies.

Modes:
  1. `assistant`    — True telephone-feel full-duplex voice conversation (220ms speak / 103ms barge-in),
                      optional live screen frame (`--screen`), optional `memfw` recall brief (`--recall`),
                      copies clean takeaway to clipboard (`pbcopy`) and optionally stages into `_candidates/blurt/`.
  2. `semantic-vad` — Hands-free dictation: uses MiniCPM-o 5.5 `<|listen|>`/`speak` transitions as a
                      semantic end-of-utterance detector so thinking pauses don't cut you off.
"""
from __future__ import annotations

import argparse
import array
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import homelab_route
import memfw_bridge
import omni_asr

SR = 16000
SLICE_BYTES = SR * 2  # 1 second of 16 kHz mono s16le PCM

_VIRTUAL_MIC_RE = re.compile(r"(?:crossdesk|blackhole|soundflower|teams|zoom|virtual|loopback|iphone|ipad)", re.I)
_BUILTIN_MIC_RE = re.compile(r"(?:macbook|built-?in|内置麦克风|mac\s+mini|imac|studio\s+display)", re.I)
_AVF_DEV_RE = re.compile(r"\[(\d+)\]\s+(.+)$")


def list_avfoundation_audio_devices() -> list[tuple[int, str]]:
    """List `(index, name)` audio input devices reported by ffmpeg avfoundation."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not os.path.isfile(ffmpeg):
        return []
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    devices: list[tuple[int, str]] = []
    in_audio = False
    for line in (proc.stderr or "").splitlines():
        if "AVFoundation audio devices:" in line:
            in_audio = True
            continue
        if in_audio:
            m = _AVF_DEV_RE.search(line)
            if m:
                devices.append((int(m.group(1)), m.group(2).strip()))
            elif "Error opening" in line or "AVFoundation video" in line:
                break
    return devices


def resolve_audio_device(device: str = "auto") -> tuple[str, str]:
    """Resolve `"auto"` to the built-in Mac microphone (skipping virtual devices like CrossDesk/iPhone)."""
    raw = (device or "auto").strip()
    if raw and raw.lower() != "auto":
        return raw, raw
    devs = list_avfoundation_audio_devices()
    if not devs:
        return ":0", "default (:0)"
    for idx, name in devs:
        if _BUILTIN_MIC_RE.search(name) and not _VIRTUAL_MIC_RE.search(name):
            return f":{idx}", f"{name} (:{idx})"
    for idx, name in devs:
        if not _VIRTUAL_MIC_RE.search(name):
            return f":{idx}", f"{name} (:{idx})"
    idx, name = devs[0]
    return f":{idx}", f"{name} (:{idx})"


def pcm_s16_to_f32(raw: bytes) -> array.array:
    even = len(raw) & ~1
    s16 = array.array("h")
    s16.frombytes(raw[:even])
    if sys.byteorder != "little":
        s16.byteswap()
    return array.array("f", (v / 32768.0 for v in s16))


def capture_screen_jpeg() -> bytes | None:
    """Capture a lightweight JPEG snapshot of the main display (best-effort, never raises)."""
    if not shutil.which("screencapture"):
        return None
    tmp = Path(tempfile.mkstemp(prefix="blurt-duplex-", suffix=".jpg")[1])
    try:
        proc = subprocess.run(["screencapture", "-x", "-t", "jpg", str(tmp)], capture_output=True, timeout=3.0)
        if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            return tmp.read_bytes()
    except (OSError, subprocess.SubprocessError):
        pass
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return None


def copy_to_clipboard(text: str) -> bool:
    if not text or not shutil.which("pbcopy"):
        return False
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=2.0)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _resolve_omni_url() -> str:
    dec = homelab_route.route("omni_realtime", caller="blurt-duplex", allow_cloud=False)
    if dec.get("decision") in ("blocked", "local_queued"):
        raise omni_asr.OmniError(f"Homelab route {dec['decision']}: {dec.get('reason')}", "homelab_busy")
    sel = dec.get("selected") if isinstance(dec.get("selected"), dict) else {}
    ep = (sel.get("endpoint") or "").strip()
    if ep.startswith(("http://", "https://", "ws://", "wss://")):
        return ep
    return omni_asr.default_url()


def _open_mic_stream(device: str = "auto") -> tuple[subprocess.Popen, str]:
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not os.path.isfile(ffmpeg):
        raise RuntimeError("ffmpeg not found (required for live microphone capture)")
    spec, label = resolve_audio_device(device)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-f", "avfoundation",
        "-i", spec,
        "-ac", "1",
        "-ar", str(SR),
        "-f", "s16le",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE), label


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def run_assistant(
    device: str = "auto",
    with_screen: bool = False,
    recall_query: str = "",
    max_seconds: int = 120,
    copy_clip: bool = True,
    save_memory: bool = False,
) -> dict:
    url = _resolve_omni_url()
    if recall_query:
        hits = memfw_bridge.recall(recall_query, limit=3)
        if hits:
            print(f"[memfw 召回 {len(hits)} 条关联记忆]")
            for h in hits:
                print(f"  - {h['title']}: {h['snippet'][:80]}")

    img = capture_screen_jpeg() if with_screen else None
    if with_screen:
        print(f"[看屏模式] {'已附带当前屏幕帧' if img else '截屏不可用，仅语音模式'}")

    mic, mic_label = _open_mic_stream(device)
    print(f"[MiniCPM-o 5.5 全双工已就绪] {url} · 麦克风={mic_label} · 直接开口说话，可随时插话打断，Ctrl+C 结束")
    try:
        with omni_asr.FullDuplexAssistant(base_url=url, timeout=30.0) as asst:
            if img:
                asst.attach_image_bytes(img)
            for sec in range(max_seconds):
                raw = _read_exact(mic.stdout, SLICE_BYTES)
                if len(raw) < SLICE_BYTES:
                    break
                ev = asst.push_slice(pcm_s16_to_f32(raw))
                if ev["barge_in"]:
                    print(f"\n[⚡ 打断切回静听 · {ev['ms']}ms]", flush=True)
                elif ev["state"] == "speak" and ev["text"]:
                    print(ev["text"], end="", flush=True)
                elif sec % 5 == 0:
                    print(".", end="", flush=True)
            takeaway = asst.format_takeaway()
            turns = list(asst.turns)
    except KeyboardInterrupt:
        takeaway = ""
        turns = []
    finally:
        mic.terminate()
        try:
            mic.wait(timeout=2.0)
        except subprocess.SubprocessError:
            mic.kill()

    copied = copy_to_clipboard(takeaway) if (copy_clip and takeaway) else False
    staged = None
    if save_memory and takeaway:
        staged = memfw_bridge.stage_candidate(
            title=takeaway.splitlines()[0][:24],
            body=takeaway,
            kind="idea_or_todo",
            tags=["full-duplex"],
            source_app="blurt-duplex",
        )
    print(f"\n[会话结束] 轮次={len(turns)} · 已复制剪贴板={copied}")
    return {"ok": True, "turns": turns, "takeaway": takeaway, "copied": copied, "staged": staged}


def _blurt_warm_call(sock_name: str, req: dict, timeout: float = 20.0) -> dict | None:
    p = memfw_bridge.blurt_home() / "run" / f"{sock_name}.json"
    if not p.is_file():
        return None
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
        with socket.create_connection(("127.0.0.1", int(info["port"])), timeout=1.0) as s:
            s.settimeout(timeout)
            s.sendall((json.dumps({**req, "token": info.get("token")}, ensure_ascii=False) + "\n").encode("utf-8"))
            buf = b""
            while not buf.endswith(b"\n"):
                ch = s.recv(65536)
                if not ch:
                    break
                buf += ch
        return json.loads(buf.decode("utf-8", errors="replace")) if buf else None
    except (OSError, ValueError):
        return None


def _transcribe_and_polish_wav(wav_path: Path) -> dict:
    """Hand recorded WAV to Blurt's warm asr-serve (Qwen3 + Whisper) + polish-serve (oMLX/local)."""
    pri = _blurt_warm_call("asr-serve", {"cmd": "note", "wav": str(wav_path), "purpose": "dictation", "no_download": True}, timeout=20.0)
    raw = str((pri or {}).get("text") or "").strip()
    if not raw:
        return {"raw": "", "second": "", "text": ""}
    sec = _blurt_warm_call("asr-serve", {"cmd": "second", "wav": str(wav_path), "primary": raw, "no_download": True}, timeout=20.0)
    sec_txt = str((sec or {}).get("text") or "").strip() if (sec or {}).get("ok") else ""
    ctx = {"second": sec_txt} if sec_txt else None
    pol = _blurt_warm_call("polish-serve", {"cmd": "polish", "text": raw, "context": ctx}, timeout=15.0)
    final_txt = str((pol or {}).get("text") or raw).strip() if (pol or {}).get("ok") else raw
    return {"raw": raw, "second": sec_txt, "text": final_txt, "polish_model": (pol or {}).get("model")}


def run_semantic_vad(
    device: str = "auto",
    max_seconds: int = 45,
    out_wav: str | None = None,
    transcribe: bool = True,
    copy_clip: bool = True,
) -> dict:
    """Record hands-free until MiniCPM-o 5.5 signals semantic completion (`<|listen|>` -> `speak`),
    then optionally transcribe + polish via Blurt's warm servers and copy to clipboard."""
    url = _resolve_omni_url()
    mic, mic_label = _open_mic_stream(device)
    print(f"[语义 VAD 免手听写] {url} · 麦克风={mic_label} · 开口说话，思考停顿不会截断，说完自动停止…", flush=True)
    pcm_all = bytearray()
    stop_reason = "max_seconds"
    try:
        with omni_asr.SemanticEndpointSession(base_url=url, timeout=15.0) as ep:
            for sec in range(max_seconds):
                raw = _read_exact(mic.stdout, SLICE_BYTES)
                if len(raw) < SLICE_BYTES:
                    stop_reason = "eof"
                    break
                pcm_all.extend(raw)
                ev = ep.push_slice(pcm_s16_to_f32(raw))
                if ev["endpoint"]:
                    stop_reason = ev["reason"]
                    print(f"\n[语义断句触发: {stop_reason} @ {sec+1}s ({ev['ms']}ms)]", flush=True)
                    break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        mic.terminate()
        try:
            mic.wait(timeout=2.0)
        except subprocess.SubprocessError:
            mic.kill()

    wav_path = Path(out_wav) if out_wav else Path(tempfile.mkstemp(prefix="blurt-svad-", suffix=".wav")[1])
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(bytes(pcm_all))
    out: dict = {"ok": True, "wav": str(wav_path), "mic": mic_label, "seconds": round(len(pcm_all) / SLICE_BYTES, 2), "reason": stop_reason}
    if transcribe and len(pcm_all) >= SR:
        tp = _transcribe_and_polish_wav(wav_path)
        out.update(tp)
        if copy_clip and tp.get("text"):
            out["copied"] = copy_to_clipboard(tp["text"])
    return out


def run_serve(
    device: str = "auto",
    with_screen: bool = False,
    recall_query: str = "",
    max_seconds: int = 300,
) -> int:
    """Structured JSON-line streaming server mode for Blurt.app's native Full-Duplex HUD.

    Emits JSON lines to stdout: ready | state | snapped | done | error.
    Reads optional JSON commands from stdin: {"cmd": "snap"} | {"cmd": "stop"}.
    """
    import threading

    def emit(obj: dict) -> None:
        print(json.dumps(obj, ensure_ascii=False), flush=True)

    stop_ev = threading.Event()
    snap_ev = threading.Event()

    def _stdin_loop() -> None:
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            try:
                msg = json.loads(s)
            except ValueError:
                continue
            cmd = str(msg.get("cmd") or "").lower()
            if cmd == "stop":
                stop_ev.set()
                break
            if cmd == "snap":
                snap_ev.set()

    threading.Thread(target=_stdin_loop, daemon=True).start()

    try:
        url = _resolve_omni_url()
    except Exception as e:
        emit({"event": "error", "error": str(e)})
        return 1

    hits = memfw_bridge.recall(recall_query, limit=3) if recall_query else []
    img = capture_screen_jpeg() if with_screen else None
    try:
        mic, mic_label = _open_mic_stream(device)
    except Exception as e:
        emit({"event": "error", "error": str(e)})
        return 1
    emit({"event": "ready", "url": url, "mic": mic_label, "screen": bool(img), "recall": hits})

    takeaway = ""
    turns: list[dict] = []
    try:
        with omni_asr.FullDuplexAssistant(base_url=url, timeout=30.0) as asst:
            if img:
                asst.attach_image_bytes(img)
            for _sec in range(max_seconds):
                if stop_ev.is_set():
                    break
                if snap_ev.is_set():
                    snap_ev.clear()
                    fresh = capture_screen_jpeg()
                    if fresh:
                        asst.attach_image_bytes(fresh)
                    emit({"event": "snapped", "ok": bool(fresh)})
                raw = _read_exact(mic.stdout, SLICE_BYTES)
                if len(raw) < SLICE_BYTES or stop_ev.is_set():
                    break
                ev = asst.push_slice(pcm_s16_to_f32(raw))
                emit({"event": "state", **ev})
            takeaway = asst.format_takeaway()
            turns = list(asst.turns)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        emit({"event": "error", "error": str(e)})
        return 1
    finally:
        mic.terminate()
        try:
            mic.wait(timeout=2.0)
        except subprocess.SubprocessError:
            mic.kill()

    emit({"event": "done", "takeaway": takeaway, "turns": turns})
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Blurt Full-Duplex Voice Assistant & Semantic-VAD CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_asst = sub.add_parser("assistant", help="Start live full-duplex voice conversation with MiniCPM-o 5.5")
    p_asst.add_argument("--device", default="auto", help="avfoundation audio device (default auto -> built-in Mac mic)")
    p_asst.add_argument("--screen", action="store_true", help="Attach current screen snapshot")
    p_asst.add_argument("--recall", default="", help="Preload memfw recall snippets for a topic")
    p_asst.add_argument("--max-seconds", type=int, default=120)
    p_asst.add_argument("--no-copy", action="store_true")
    p_asst.add_argument("--save-memory", action="store_true", help="Stage takeaway into memfw _candidates/blurt/")

    p_serve = sub.add_parser("serve", help="JSON-line full-duplex server for Blurt.app native HUD")
    p_serve.add_argument("--device", default="auto")
    p_serve.add_argument("--screen", action="store_true")
    p_serve.add_argument("--recall", default="")
    p_serve.add_argument("--max-seconds", type=int, default=300)

    p_svad = sub.add_parser("semantic-vad", help="Hands-free recording stopped by MiniCPM-o 5.5 semantic endpointing")
    p_svad.add_argument("--device", default="auto")
    p_svad.add_argument("--max-seconds", type=int, default=45)
    p_svad.add_argument("--out", default=None)
    p_svad.add_argument("--no-transcribe", action="store_true", help="Only save WAV without running Blurt ASR+polish")
    p_svad.add_argument("--no-copy", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "serve":
        return run_serve(
            device=args.device,
            with_screen=args.screen,
            recall_query=args.recall,
            max_seconds=args.max_seconds,
        )
    if args.cmd == "assistant":
        res = run_assistant(
            device=args.device,
            with_screen=args.screen,
            recall_query=args.recall,
            max_seconds=args.max_seconds,
            copy_clip=not args.no_copy,
            save_memory=args.save_memory,
        )
    else:
        res = run_semantic_vad(
            device=args.device,
            max_seconds=args.max_seconds,
            out_wav=args.out,
            transcribe=not args.no_transcribe,
            copy_clip=not args.no_copy,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
