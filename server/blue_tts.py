"""Local BlueTTS V3 bridge via a persistent Python 3.12 worker."""

from __future__ import annotations

import base64
import json
import logging
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from server.config import ROOT

logger = logging.getLogger(__name__)

BLUE_ROOT = ROOT / "vendor" / "BlueTTS"
BLUE_PYTHON = BLUE_ROOT / ".venv" / "bin" / "python"
BLUE_WORKER = ROOT / "server" / "blue_tts_worker.py"
BLUE_VOICES_DIR = BLUE_ROOT / "bluev3_onnx" / "voices"

DEFAULT_VOICE = "noa"


def blue_available() -> bool:
    return (
        BLUE_PYTHON.exists()
        and BLUE_WORKER.exists()
        and (BLUE_ROOT / "bluev3_onnx" / "onnx").exists()
        and BLUE_VOICES_DIR.exists()
    )


def list_blue_voices() -> list[str]:
    if not BLUE_VOICES_DIR.exists():
        return []
    return sorted(p.stem for p in BLUE_VOICES_DIR.glob("*.json"))


class BlueTTSClient:
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            self._ensure_locked()

    def close(self) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None

    def _ensure_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not blue_available():
            raise RuntimeError("BlueTTS V3 is not installed under vendor/BlueTTS")
        logger.info("starting BlueTTS V3 worker…")
        self._proc = subprocess.Popen(
            [str(BLUE_PYTHON), str(BLUE_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(BLUE_ROOT),
            bufsize=1,
        )
        assert self._proc.stdout is not None
        payload = self._read_json_line(timeout_s=90.0)
        if not payload.get("ok"):
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read()
            raise RuntimeError(f"BlueTTS worker failed to start: {payload} {err}")
        logger.info("BlueTTS V3 worker ready (%s)", payload.get("voice"))

    def _read_json_line(self, timeout_s: float = 60.0) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                err = ""
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read()
                raise RuntimeError(f"BlueTTS worker exited unexpectedly: {err}")
            stripped = line.strip()
            if not stripped or not stripped.startswith("{"):
                logger.debug("blue worker non-json: %s", stripped[:200])
                continue
            return json.loads(stripped)
        raise TimeoutError("BlueTTS worker response timed out")

    def synthesize(
        self,
        text: str,
        *,
        language: str = "he",
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        timeout_s: float = 60.0,
    ) -> tuple[bytes, dict]:
        with self._lock:
            self._ensure_locked()
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            req = {
                "text": text,
                "lang": language,
                "voice": voice or DEFAULT_VOICE,
                "speed": speed,
            }
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            while True:
                payload = self._read_json_line(timeout_s=timeout_s)
                if payload.get("event") == "ready":
                    continue
                if not payload.get("ok"):
                    raise RuntimeError(payload.get("error") or "BlueTTS synthesis failed")
                wav = base64.b64decode(payload["wav_b64"])
                return wav, payload


_client: Optional[BlueTTSClient] = None
_client_lock = threading.Lock()


def get_blue_client() -> BlueTTSClient:
    global _client
    with _client_lock:
        if _client is None:
            _client = BlueTTSClient()
        return _client
