"""Audio buffering and pseudo-streaming transcription with mlx_whisper."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from server.config import (
    DEFAULT_LANGUAGE,
    MAX_BUFFER_S,
    MIN_RMS,
    MODEL,
    SAMPLE_RATE,
    TRANSCRIBE_INTERVAL_S,
    WINDOW_S,
)
from server.performance import PerformanceMeter, Timer

logger = logging.getLogger(__name__)

TranscribeFn = Callable[..., dict]


@dataclass
class TranscriptUpdate:
    text: str
    is_final: bool
    processing_ms: float
    audio_seconds: float
    realtime_factor: float
    rms: float


class StreamingSession:
    """Accumulate PCM audio and emit rolling Whisper transcripts."""

    def __init__(
        self,
        *,
        language: str = DEFAULT_LANGUAGE,
        model: str = MODEL,
        sample_rate: int = SAMPLE_RATE,
        interval_s: float = TRANSCRIBE_INTERVAL_S,
        window_s: float = WINDOW_S,
        min_rms: float = MIN_RMS,
        max_buffer_s: float = MAX_BUFFER_S,
        transcribe_fn: Optional[TranscribeFn] = None,
        meter: Optional[PerformanceMeter] = None,
    ) -> None:
        self.language = language
        self.model = model
        self.sample_rate = sample_rate
        self.interval_samples = int(interval_s * sample_rate)
        self.window_samples = int(window_s * sample_rate)
        self.min_rms = min_rms
        self.max_buffer_samples = int(max_buffer_s * sample_rate)
        self._transcribe_fn = transcribe_fn
        self.meter = meter or PerformanceMeter()

        self._buffer = np.zeros(0, dtype=np.float32)
        self._samples_since_pass = 0
        self.last_text = ""
        self.last_rms = 0.0
        self.busy = False

    @property
    def buffered_seconds(self) -> float:
        return float(len(self._buffer)) / self.sample_rate

    def append_pcm16(self, data: bytes) -> float:
        """Append little-endian int16 PCM. Returns current buffer RMS."""
        if not data:
            return self.last_rms
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        return self.append_audio(audio)

    def append_audio(self, audio: np.ndarray) -> float:
        if audio.size == 0:
            return self.last_rms

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        self._buffer = np.concatenate([self._buffer, audio])
        if len(self._buffer) > self.max_buffer_samples:
            self._buffer = self._buffer[-self.max_buffer_samples :]

        self._samples_since_pass += audio.size
        self.last_rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        return self.last_rms

    def ready_for_partial(self) -> bool:
        return (
            not self.busy
            and self._samples_since_pass >= self.interval_samples
            and len(self._buffer) >= self.interval_samples
        )

    def finalize(self) -> Optional[TranscriptUpdate]:
        """Force a final transcription of whatever remains in the buffer."""
        if self._buffer.size == 0:
            return None
        return self.transcribe(is_final=True)

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._samples_since_pass = 0
        self.last_text = ""
        self.last_rms = 0.0
        self.busy = False

    def _window(self) -> np.ndarray:
        if len(self._buffer) <= self.window_samples:
            return self._buffer.copy()
        return self._buffer[-self.window_samples :].copy()

    @staticmethod
    def _normalize(window: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(window))) if window.size else 0.0
        if peak < 1e-6:
            return window
        # Boost quiet mic levels toward a comfortable peak without clipping.
        target = 0.8
        if peak < target:
            return np.clip(window * (target / peak), -1.0, 1.0).astype(np.float32)
        return window

    def transcribe(self, *, is_final: bool) -> Optional[TranscriptUpdate]:
        window = self._window()
        rms = float(np.sqrt(np.mean(np.square(window)))) if window.size else 0.0
        self.last_rms = rms

        if rms < self.min_rms and not is_final:
            self._samples_since_pass = 0
            logger.info("skip partial: rms=%.5f < min_rms=%.5f", rms, self.min_rms)
            return None

        audio_seconds = float(window.size) / self.sample_rate
        fn = self._transcribe_fn or _default_transcribe
        normalized = self._normalize(window)

        self.busy = True
        try:
            with Timer() as timer:
                result = fn(
                    normalized,
                    path_or_hf_repo=self.model,
                    language=self.language,
                    task="transcribe",
                    verbose=False,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                )
        finally:
            self.busy = False
            self._samples_since_pass = 0

        text = (result.get("text") or "").strip()
        sample = self.meter.record(audio_seconds, timer.elapsed_ms, text_chars=len(text))
        if text:
            self.last_text = text

        logger.info(
            "transcribe final=%s audio=%.2fs rms=%.5f processing=%.0fms rtf=%.3f chars=%d text=%r",
            is_final,
            audio_seconds,
            rms,
            sample.processing_ms,
            sample.realtime_factor,
            len(text),
            text[:80],
        )

        return TranscriptUpdate(
            text=text or self.last_text,
            is_final=is_final,
            processing_ms=sample.processing_ms,
            audio_seconds=sample.audio_seconds,
            realtime_factor=sample.realtime_factor,
            rms=rms,
        )


def warmup_model(model: str = MODEL, language: str = DEFAULT_LANGUAGE) -> None:
    """Load weights once so the first live request is not a cold start."""
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    _default_transcribe(
        silence,
        path_or_hf_repo=model,
        language=language,
        task="transcribe",
        verbose=False,
        temperature=0.0,
    )
    logger.info("model warmup complete: %s", model)


def _default_transcribe(audio: np.ndarray, **kwargs) -> dict:
    import mlx_whisper

    return mlx_whisper.transcribe(audio, **kwargs)
