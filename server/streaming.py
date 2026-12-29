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

# Commit older audio before it falls out of the rolling window so long calls
# keep a full transcript instead of only the last ~WINDOW_S seconds.
COMMIT_S = 8.0
COMMIT_OVERLAP_S = 1.5


@dataclass
class TranscriptUpdate:
    text: str
    is_final: bool
    processing_ms: float
    audio_seconds: float
    realtime_factor: float
    rms: float
    committed_delta: str = ""
    hypothesis: str = ""
    # Where this text starts in the saved recording, in seconds.
    audio_origin_s: float = 0.0


def added_text(previous: str, updated: str) -> str:
    """Return only the words updated adds beyond previous."""
    previous = (previous or "").strip()
    updated = (updated or "").strip()
    if not updated or updated == previous:
        return ""
    if previous and updated.startswith(previous):
        return updated[len(previous) :].strip()
    if previous and previous in updated:
        return updated[updated.rfind(previous) + len(previous) :].strip()
    return updated


def merge_overlap_text(committed: str, hypothesis: str) -> str:
    """Stitch a rolling hypothesis onto committed text using suffix/prefix overlap."""
    committed = (committed or "").strip()
    hypothesis = (hypothesis or "").strip()
    if not hypothesis:
        return committed
    if not committed:
        return hypothesis
    if hypothesis in committed:
        return committed
    if committed in hypothesis:
        return hypothesis

    c_tokens = committed.split()
    h_tokens = hypothesis.split()
    max_k = min(len(c_tokens), len(h_tokens), 24)
    best = 0
    for k in range(max_k, 0, -1):
        if c_tokens[-k:] == h_tokens[:k]:
            best = k
            break
    if best:
        return (" ".join(c_tokens + h_tokens[best:])).strip()

    # Character-level fallback for short Hebrew fragments.
    max_c = min(len(committed), len(hypothesis), 80)
    for k in range(max_c, 8, -1):
        if committed[-k:] == hypothesis[:k]:
            return (committed + hypothesis[k:]).strip()
    return f"{committed} {hypothesis}".strip()


class StreamingSession:
    """Accumulate PCM audio and emit cumulative Whisper transcripts."""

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
        commit_s: float = COMMIT_S,
        commit_overlap_s: float = COMMIT_OVERLAP_S,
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
        self.commit_samples = int(commit_s * sample_rate)
        self.commit_overlap_samples = int(commit_overlap_s * sample_rate)
        self._transcribe_fn = transcribe_fn
        self.meter = meter or PerformanceMeter()

        self._buffer = np.zeros(0, dtype=np.float32)
        self._origin_samples = 0
        self._samples_since_pass = 0
        self.committed_text = ""
        self.last_text = ""
        self.last_rms = 0.0
        self.busy = False
        self.initial_prompt = ""
        self.party_name = ""
        self.party_company = ""
        self.condition_on_previous_text = True
        self.use_bert_polish = False
        self.known_terms: list[str] = []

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
        # Soft cap only — commits should drain buffer before this matters.
        if len(self._buffer) > self.max_buffer_samples:
            overflow = len(self._buffer) - self.max_buffer_samples
            logger.warning(
                "ASR buffer overflow dropping %.1fs without commit",
                overflow / self.sample_rate,
            )
            self._origin_samples += overflow
            self._buffer = self._buffer[-self.max_buffer_samples :]

        self._samples_since_pass += audio.size
        self.last_rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        return self.last_rms

    def needs_commit(self) -> bool:
        return (
            not self.busy
            and len(self._buffer)
            >= self.commit_samples + self.commit_overlap_samples
        )

    def ready_for_partial(self) -> bool:
        return (
            not self.busy
            and self._samples_since_pass >= self.interval_samples
            and len(self._buffer) >= self.interval_samples
        )

    def finalize(self) -> Optional[TranscriptUpdate]:
        """Force a final transcription of whatever remains in the buffer."""
        if self._buffer.size == 0 and not self.committed_text:
            return None
        return self.transcribe(is_final=True)

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._origin_samples = 0
        self._samples_since_pass = 0
        self.committed_text = ""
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

    def _run_whisper(self, window: np.ndarray) -> tuple[str, float]:
        fn = self._transcribe_fn or _default_transcribe
        normalized = self._normalize(window)
        kwargs = {
            "path_or_hf_repo": self.model,
            "language": self.language,
            "task": "transcribe",
            "verbose": False,
            # Retry ladder when compression/logprob checks fail.
            "temperature": (0.0, 0.2, 0.4),
            "condition_on_previous_text": self.condition_on_previous_text,
            # mlx default is 0.6; 0.45 over-transcribes noise tails into junk Hebrew.
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -0.8,
            # beam_size unsupported in mlx_whisper (NotImplementedError).
        }
        from server.asr_enhance import build_initial_prompt

        previous = ""
        if self.condition_on_previous_text:
            previous = self.committed_text or self.last_text or ""
        prompt = build_initial_prompt(
            language=self.language,
            previous_text=previous,
            known_terms=self.known_terms,
        )
        if self.initial_prompt:
            # Keep the short bias prompt only. Appending the running transcript
            # makes every later window open by repeating the first line.
            prompt = self.initial_prompt[:224]
        if prompt:
            kwargs["initial_prompt"] = prompt
        with Timer() as timer:
            result = fn(normalized, **kwargs)
        text = (result.get("text") or "").strip()
        if text:
            try:
                from server.asr_enhance import enhance_transcript

                text = enhance_transcript(
                    text,
                    language=self.language,
                    use_bert=self.use_bert_polish,
                    lexicon=self.known_terms or None,
                    context_before=(self.committed_text or "")[-160:],
                )
                from server.asr_enhance import repair_known_intro

                text = repair_known_intro(
                    text,
                    name=getattr(self, "party_name", ""),
                    company=getattr(self, "party_company", ""),
                )
            except Exception:
                logger.debug("transcript enhance failed", exc_info=True)
        return text, timer.elapsed_ms

    def commit_ready(self) -> Optional[TranscriptUpdate]:
        """Commit oldest audio chunk so long calls retain full text."""
        if not self.needs_commit():
            return None
        keep = self.commit_overlap_samples
        cut = len(self._buffer) - keep
        # Commit a stable prefix, leave overlap for continuity.
        commit_audio = self._buffer[: min(self.commit_samples, cut)].copy()
        if commit_audio.size < self.sample_rate:  # <1s — wait
            return None
        rms = (
            float(np.sqrt(np.mean(np.square(commit_audio))))
            if commit_audio.size
            else 0.0
        )
        self.busy = True
        try:
            text, elapsed_ms = self._run_whisper(commit_audio)
            # A loud window that comes back empty is a missed sentence, not silence.
            if not (text or "").strip() and rms >= 0.02:
                retry, retry_ms = self._run_whisper(commit_audio)
                elapsed_ms += retry_ms
                if (retry or "").strip():
                    text = retry
        finally:
            self.busy = False
            self._samples_since_pass = 0

        drop = commit_audio.size
        origin_s = self._origin_samples / self.sample_rate
        self._origin_samples += drop
        self._buffer = self._buffer[drop:]
        audio_seconds = float(drop) / self.sample_rate
        sample = self.meter.record(
            audio_seconds, elapsed_ms, text_chars=len(text or "")
        )
        before = (self.committed_text or "").strip()
        delta = text.strip()
        if delta:
            self.committed_text = merge_overlap_text(before, delta)
            self.last_text = self.committed_text
        full = self.committed_text
        novel = added_text(before, full)
        logger.info(
            "transcribe commit audio=%.2fs processing=%.0fms chars=%d text=%r",
            audio_seconds,
            sample.processing_ms,
            len(novel),
            novel[:80],
        )
        return TranscriptUpdate(
            text=full,
            is_final=False,
            processing_ms=sample.processing_ms,
            audio_seconds=sample.audio_seconds,
            realtime_factor=sample.realtime_factor,
            rms=rms,
            committed_delta=novel,
            hypothesis="",
            audio_origin_s=origin_s,
        )

    def transcribe(self, *, is_final: bool) -> Optional[TranscriptUpdate]:
        # Drain commits first on final so remaining buffer is short.
        if is_final:
            last_commit: Optional[TranscriptUpdate] = None
            while self.needs_commit():
                last_commit = self.commit_ready()
            if self._buffer.size == 0:
                if not self.committed_text and last_commit is None:
                    return None
                return TranscriptUpdate(
                    text=self.committed_text,
                    is_final=True,
                    processing_ms=last_commit.processing_ms if last_commit else 0.0,
                    audio_seconds=last_commit.audio_seconds if last_commit else 0.0,
                    realtime_factor=last_commit.realtime_factor if last_commit else 0.0,
                    rms=last_commit.rms if last_commit else 0.0,
                    committed_delta=last_commit.committed_delta if last_commit else "",
                    audio_origin_s=last_commit.audio_origin_s if last_commit else 0.0,
                )

        window = self._window() if not is_final else self._buffer.copy()
        rms = float(np.sqrt(np.mean(np.square(window)))) if window.size else 0.0
        self.last_rms = rms

        if window.size == 0:
            return (
                TranscriptUpdate(
                    text=self.committed_text,
                    is_final=True,
                    processing_ms=0.0,
                    audio_seconds=0.0,
                    realtime_factor=0.0,
                    rms=0.0,
                )
                if is_final and self.committed_text
                else None
            )

        if rms < self.min_rms and not is_final:
            self._samples_since_pass = 0
            logger.info("skip partial: rms=%.5f < min_rms=%.5f", rms, self.min_rms)
            return None

        if is_final:
            origin_s = self._origin_samples / self.sample_rate
        else:
            origin_s = (
                self._origin_samples + len(self._buffer) - len(window)
            ) / self.sample_rate
        audio_seconds = float(window.size) / self.sample_rate
        self.busy = True
        try:
            text, elapsed_ms = self._run_whisper(window)
        finally:
            self.busy = False
            self._samples_since_pass = 0

        sample = self.meter.record(audio_seconds, elapsed_ms, text_chars=len(text))
        hyp = text.strip()
        if is_final:
            before = (self.committed_text or "").strip()
            if hyp:
                self.committed_text = merge_overlap_text(before, hyp)
            self._origin_samples += len(self._buffer)
            self._buffer = np.zeros(0, dtype=np.float32)
            full = self.committed_text
            self.last_text = full
            delta = added_text(before, full)
            hyp_out = ""
        else:
            full = merge_overlap_text(self.committed_text, hyp) if hyp else self.committed_text
            self.last_text = full or self.last_text
            delta = ""
            hyp_out = hyp

        logger.info(
            "transcribe final=%s audio=%.2fs rms=%.5f processing=%.0fms rtf=%.3f chars=%d text=%r",
            is_final,
            audio_seconds,
            rms,
            sample.processing_ms,
            sample.realtime_factor,
            len(full or ""),
            (full or "")[:80],
        )

        return TranscriptUpdate(
            text=full or self.last_text,
            is_final=is_final,
            processing_ms=sample.processing_ms,
            audio_seconds=sample.audio_seconds,
            realtime_factor=sample.realtime_factor,
            rms=rms,
            committed_delta=delta,
            hypothesis=hyp_out,
            audio_origin_s=origin_s,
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
    from server.asr_train.inference import transcribe_with_active_model

    return transcribe_with_active_model(audio, **kwargs)
