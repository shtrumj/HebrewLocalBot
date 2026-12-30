"""Load the active LoRA adapter when present; otherwise use stock mlx-whisper."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from server.config import MODEL, ROOT

logger = logging.getLogger(__name__)

_adapter_model = None
_adapter_path: Optional[str] = None
_adapter_failed_path: Optional[str] = None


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
    global _adapter_model, _adapter_path, _adapter_failed_path
    _adapter_model = None
    _adapter_path = None
    _adapter_failed_path = None
    return rel


def clear_active_adapter() -> None:
    from server.settings_store import update_settings

    update_settings({"asr_active_adapter": ""})
    global _adapter_model, _adapter_path, _adapter_failed_path
    _adapter_model = None
    _adapter_path = None
    _adapter_failed_path = None


def resolve_adapter_weights_dir(path: str | Path) -> Path:
    """Return the directory that contains adapters.safetensors + adapter_config.json.

    mlx_tune's STT trainer writes ``<job>/adapters/``; our job root also keeps a
    README. Either the job root or the nested adapters folder is accepted.
    """
    root = Path(path)
    candidates = [root, root / "adapters"]
    for candidate in candidates:
        if (candidate / "adapters.safetensors").exists() and (
            candidate / "adapter_config.json"
        ).exists():
            return candidate
    raise FileNotFoundError(
        f"No adapters.safetensors + adapter_config.json under {path}"
    )


def adapter_meta(path: str | Path) -> dict[str, Any]:
    root = Path(path)
    for folder in (root, root.parent):
        meta = folder / "train_meta.json"
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                return {}
            return data if isinstance(data, dict) else {}
    return {}


def decode_options(path: str | Path) -> dict[str, Any]:
    """Decode in the same format the adapter was trained on."""
    if path and adapter_meta(path).get("decode_format") == "notimestamps":
        return {"return_timestamps": False}
    return {}


def _load_adapter(path: str):
    global _adapter_model, _adapter_path
    if _adapter_model is not None and _adapter_path == path:
        return _adapter_model
    model = build_decoder(path)
    _adapter_model = model
    _adapter_path = path
    return model


class EvalDecoder:
    """A private decoder for measuring one adapter, or the base model."""

    def __init__(self, path: str = "") -> None:
        self.path = path
        self.model = None
        self.options = decode_options(path)

    def __call__(self, audio: Any) -> str:
        if self.model is None:
            if self.path and _adapter_model is not None and _adapter_path == self.path:
                self.model = _adapter_model
            else:
                self.model = build_decoder(self.path)
        text = self.model.transcribe(_as_float_audio(audio), language="he", **self.options)
        return (text or "").strip()


def build_decoder(path: str):
    if not path:
        from mlx_tune import FastSTTModel

        model, _processor = FastSTTModel.from_pretrained(MODEL)
        FastSTTModel.for_inference(model)
        return model
    try:
        from mlx_tune import FastSTTModel
    except Exception as exc:
        raise RuntimeError(
            "mlx-tune is required to load an ASR adapter. "
            "Install with: pip install 'mlx-tune[audio]'"
        ) from exc

    weights_dir = resolve_adapter_weights_dir(path)
    config: dict[str, Any] = {}
    try:
        config = json.loads(
            (weights_dir / "adapter_config.json").read_text(encoding="utf-8")
        )
    except Exception:
        logger.debug("adapter_config read failed for %s", weights_dir, exc_info=True)
    base = str(config.get("model_name") or MODEL).strip() or MODEL

    # LoRA dirs are not full STT models — load the base, then inject adapters.
    model, _processor = FastSTTModel.from_pretrained(base)
    model.load_adapter(str(weights_dir))
    FastSTTModel.for_inference(model)
    logger.info("ASR LoRA adapter ready from %s (base=%s)", weights_dir, base)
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
    global _adapter_failed_path
    adapter = active_adapter_path()
    if adapter and adapter != _adapter_failed_path:
        try:
            model = _load_adapter(adapter)
            samples = _as_float_audio(audio)
            # Live streaming builds initial_prompt (טרוט שלום). The adapter
            # generate() accepts it; dropping it left desk openers unbiased.
            prompt_kwargs: dict[str, Any] = {}
            for key in (
                "initial_prompt",
                "temperature",
                "condition_on_previous_text",
                "no_speech_threshold",
                "compression_ratio_threshold",
                "logprob_threshold",
            ):
                if kwargs.get(key) is not None:
                    prompt_kwargs[key] = kwargs[key]
            prompt = str(prompt_kwargs.get("initial_prompt") or "")
            hotwords: list[str] = []
            if "טרוט" in prompt:
                hotwords.extend(["טרוט", "טרוט שלום"])
            for token in re.findall(r"[א-ת]{2,}", prompt.split("שיחת")[0]):
                if token not in {"טרוט", "שלום"} and token not in hotwords:
                    hotwords.append(token)
            if hotwords:
                prompt_kwargs["hotwords"] = hotwords[:8]
            prompt_kwargs.update(decode_options(adapter))
            text = model.transcribe(
                samples,
                language=language if language != "auto" else None,
                **prompt_kwargs,
            )
            return {
                "text": (text or "").strip(),
                "segments": [],
                "language": language,
                "adapter": adapter,
            }
        except Exception:
            _adapter_failed_path = adapter
            logger.exception(
                "adapter decode failed for %s; using stock mlx_whisper until adapter changes",
                adapter,
            )

    from server.mlx_gpu import mlx_transcribe

    model_id = path_or_hf_repo or MODEL
    return mlx_transcribe(
        audio if not isinstance(audio, Path) else str(audio),
        path_or_hf_repo=model_id,
        language=language if language != "auto" else None,
        **{k: v for k, v in kwargs.items() if k != "path_or_hf_repo"},
    )


def adapter_folder(path: str | Path) -> Path:
    """The run folder of an adapter given as a path or as a bare run name."""
    folder = Path(path)
    if folder.is_absolute():
        return folder
    if len(folder.parts) == 1:
        from server.asr_train import train

        return train.ADAPTERS_ROOT / folder
    return ROOT / folder


def trained_calls(path: str | Path) -> set[str]:
    """Calls this adapter learned from, including those that picked its best pass.

    Runs made before clip reports existed return an empty set.
    """
    if not path:
        return set()
    from server.asr_train.quality import read_json

    folder = adapter_folder(path)
    if not (folder / "clip_report.json").is_file() and folder.name == "adapters":
        folder = folder.parent
    report = read_json(folder / "clip_report.json")
    meta = read_json(folder / "train_meta.json")
    calls = {str(c.get("call_id") or "") for c in report.get("clips") or [] if isinstance(c, dict)}
    calls.update(str(c or "") for c in meta.get("validation_calls") or [])
    calls.discard("")
    return calls
