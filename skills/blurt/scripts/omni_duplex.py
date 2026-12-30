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
import shutil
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


def _open_mic_stream(device: str = ":0") -> subprocess.Popen:
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not os.path.isfile(ffmpeg):
        raise RuntimeError("ffmpeg not found (required for live microphone capture)")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-f", "avfoundation",
        "-i", device,
        "-ac", "1",
        "-ar", str(SR),
        "-f", "s16le",
        "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def run_assistant(
    device: str = ":0",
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

    print(f"[MiniCPM-o 5.5 全双工已就绪] {url} · 直接开口说话，可随时插话打断，Ctrl+C 结束并复制结论")
    mic = _open_mic_stream(device)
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


def run_semantic_vad(device: str = ":0", max_seconds: int = 45, out_wav: str | None = None) -> dict:
    """Record hands-free until MiniCPM-o 5.5 signals semantic completion (`<|listen|>` -> `speak`)."""
    url = _resolve_omni_url()
    print(f"[语义 VAD 免手听写] {url} · 开口说话，思考停顿不会截断，说完自动停止…", flush=True)
    mic = _open_mic_stream(device)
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
    return {"ok": True, "wav": str(wav_path), "seconds": round(len(pcm_all) / SLICE_BYTES, 2), "reason": stop_reason}


def run_serve(
    device: str = ":0",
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
    emit({"event": "ready", "url": url, "screen": bool(img), "recall": hits})

    try:
        mic = _open_mic_stream(device)
    except Exception as e:
        emit({"event": "error", "error": str(e)})
        return 1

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
    p_asst.add_argument("--device", default=":0", help="avfoundation audio device (default :0)")
    p_asst.add_argument("--screen", action="store_true", help="Attach current screen snapshot")
    p_asst.add_argument("--recall", default="", help="Preload memfw recall snippets for a topic")
    p_asst.add_argument("--max-seconds", type=int, default=120)
    p_asst.add_argument("--no-copy", action="store_true")
    p_asst.add_argument("--save-memory", action="store_true", help="Stage takeaway into memfw _candidates/blurt/")

    p_serve = sub.add_parser("serve", help="JSON-line full-duplex server for Blurt.app native HUD")
    p_serve.add_argument("--device", default=":0")
    p_serve.add_argument("--screen", action="store_true")
    p_serve.add_argument("--recall", default="")
    p_serve.add_argument("--max-seconds", type=int, default=300)

    p_svad = sub.add_parser("semantic-vad", help="Hands-free recording stopped by MiniCPM-o 5.5 semantic endpointing")
    p_svad.add_argument("--device", default=":0")
    p_svad.add_argument("--max-seconds", type=int, default=45)
    p_svad.add_argument("--out", default=None)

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
        res = run_semantic_vad(device=args.device, max_seconds=args.max_seconds, out_wav=args.out)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
