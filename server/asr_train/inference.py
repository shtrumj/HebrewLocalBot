"""Load the active LoRA adapter when present; otherwise use stock mlx-whisper."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from server.config import MODEL, ROOT

logger = logging.getLogger(__name__)

_adapter_model = None
_adapter_path: Optional[str] = None


def active_adapter_path() -> str:
    try:
        from server.settings_store import get_setting

        value = str(get_setting("asr_active_adapter", "") or "").strip()
    except Exception:
        value = ""
    if not value:
        return ""
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path) if path.exists() else ""


def set_active_adapter(path: str) -> str:
    from server.settings_store import update_settings

    rel = path
    try:
        rel = str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        rel = str(path)
    update_settings({"asr_active_adapter": rel})
    global _adapter_model, _adapter_path
    _adapter_model = None
    _adapter_path = None
    return rel


def clear_active_adapter() -> None:
    from server.settings_store import update_settings

    update_settings({"asr_active_adapter": ""})
    global _adapter_model, _adapter_path
    _adapter_model = None
    _adapter_path = None


def _load_adapter(path: str):
    global _adapter_model, _adapter_path
    if _adapter_model is not None and _adapter_path == path:
        return _adapter_model
    try:
        from mlx_tune import FastSTTModel
    except Exception as exc:
        raise RuntimeError(
            "mlx-tune is required to load an ASR adapter. "
            "Install with: pip install 'mlx-tune[audio]'"
        ) from exc
    model, _processor = FastSTTModel.from_pretrained(path)
    FastSTTModel.for_inference(model)
    _adapter_model = model
    _adapter_path = path
    return model


def _as_float_audio(audio: Any, sample_rate: int = 16_000) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        import wave

        with wave.open(str(audio), "rb") as handle:
            rate = handle.getframerate() or sample_rate
            channels = handle.getnchannels() or 1
            raw = handle.readframes(handle.getnframes())
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        samples = samples / 32768.0
        if rate != sample_rate and samples.size:
            # Lightweight resample via linear indices.
            duration = samples.size / float(rate)
            new_n = max(1, int(duration * sample_rate))
            x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_n, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)
        return samples
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size and float(np.max(np.abs(arr))) > 1.5:
        arr = arr / 32768.0
    return arr


def transcribe_with_active_model(
    audio: Any,
    *,
    language: str = "he",
    path_or_hf_repo: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Transcribe with the active LoRA adapter, or fall back to mlx_whisper."""
    adapter = active_adapter_path()
    if adapter:
        try:
            model = _load_adapter(adapter)
            samples = _as_float_audio(audio)
            text = model.transcribe(samples, language=language if language != "auto" else None)
            return {
                "text": (text or "").strip(),
                "segments": [],
                "language": language,
                "adapter": adapter,
            }
        except Exception:
            logger.exception("adapter decode failed; falling back to stock mlx_whisper")

    import mlx_whisper

    model_id = path_or_hf_repo or MODEL
    return mlx_whisper.transcribe(
        audio if not isinstance(audio, Path) else str(audio),
        path_or_hf_repo=model_id,
        language=language if language != "auto" else None,
        **{k: v for k, v in kwargs.items() if k != "path_or_hf_repo"},
    )
