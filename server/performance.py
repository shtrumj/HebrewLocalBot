"""Lightweight performance metering for transcription calls."""

from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque


@dataclass
class TimingSample:
    audio_seconds: float
    processing_ms: float
    realtime_factor: float
    text_chars: int
    timestamp: float


class PerformanceMeter:
    """Thread-safe rolling meter for ASR latency and realtime factor."""

    def __init__(self, maxlen: int = 200) -> None:
        self._samples: Deque[TimingSample] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, audio_seconds: float, processing_ms: float, text_chars: int = 0) -> TimingSample:
        rtf = (processing_ms / 1000.0) / audio_seconds if audio_seconds > 0 else 0.0
        sample = TimingSample(
            audio_seconds=round(audio_seconds, 3),
            processing_ms=round(processing_ms, 2),
            realtime_factor=round(rtf, 3),
            text_chars=text_chars,
            timestamp=time.time(),
        )
        with self._lock:
            self._samples.append(sample)
        return sample

    def summary(self) -> dict:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {
                "count": 0,
                "avg_processing_ms": 0.0,
                "p95_processing_ms": 0.0,
                "avg_realtime_factor": 0.0,
                "last": None,
            }

        processing = [s.processing_ms for s in samples]
        rtfs = [s.realtime_factor for s in samples]
        p95 = statistics.quantiles(processing, n=20)[18] if len(processing) >= 20 else max(processing)
        return {
            "count": len(samples),
            "avg_processing_ms": round(statistics.fmean(processing), 2),
            "p95_processing_ms": round(p95, 2),
            "avg_realtime_factor": round(statistics.fmean(rtfs), 3),
            "last": asdict(samples[-1]),
        }

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()


class Timer:
    """Context manager that returns elapsed milliseconds."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
