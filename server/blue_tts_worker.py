#!/usr/bin/env python3
"""Persistent BlueTTS V3 worker: one JSON request per stdin line."""

from __future__ import annotations

import base64
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# Protocol replies go to the original stdout; library chatter goes to stderr.
_PROTOCOL_OUT = sys.stdout
sys.stdout = sys.stderr
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

from blue_onnx import BlueTTS

ROOT = Path(__file__).resolve().parents[1] / "vendor" / "BlueTTS"
BUNDLE = ROOT / "bluev3_onnx"
DEFAULT_VOICE = BUNDLE / "voices" / "noa.json"


def emit(payload: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTOCOL_OUT.flush()


def main() -> None:
    voice_path = DEFAULT_VOICE
    tts = BlueTTS(onnx_dir=str(BUNDLE / "onnx"), style_json=str(voice_path))
    loaded_voice = voice_path.stem
    emit({"ok": True, "event": "ready", "voice": loaded_voice})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "ping":
                emit({"ok": True, "event": "pong"})
                continue

            text = (req.get("text") or "").strip()
            lang = req.get("lang") or "he"
            voice = req.get("voice") or "noa"
            speed = float(req.get("speed") or 1.0)

            if not text:
                raise ValueError("empty text")

            voice_file = BUNDLE / "voices" / f"{voice}.json"
            if not voice_file.exists():
                voice_file = DEFAULT_VOICE
                voice = DEFAULT_VOICE.stem
            if voice != loaded_voice:
                tts = BlueTTS(onnx_dir=str(BUNDLE / "onnx"), style_json=str(voice_file))
                loaded_voice = voice

            started = time.perf_counter()
            samples, sr = tts.synthesize(text, lang=lang, speed=speed)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            audio = np.asarray(samples, dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, audio, int(sr), format="WAV")
            payload = base64.b64encode(buf.getvalue()).decode("ascii")
            emit(
                {
                    "ok": True,
                    "event": "audio",
                    "voice": loaded_voice,
                    "lang": lang,
                    "sample_rate": int(sr),
                    "audio_seconds": float(len(audio) / sr) if sr else 0.0,
                    "processing_ms": round(elapsed_ms, 1),
                    "wav_b64": payload,
                }
            )
        except Exception as exc:  # noqa: BLE001 - worker must stay alive
            emit({"ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
