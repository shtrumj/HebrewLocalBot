"""Serialize all mlx-whisper / Metal GPU work onto one lock.

Concurrent `mlx_whisper.transcribe` calls from live ASR + hangup speaker-split
(or two hangups at once) reliably trip:

  RuntimeError: [METAL] Command buffer execution failed: … GPU Timeout
  RuntimeError: There is no Stream(gpu, N) in current thread
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_MLX_LOCK = threading.RLock()
_METAL_HINTS = (
    "METAL",
    "GPU Timeout",
    "Stream(gpu",
    "kIOGPUCommandBufferCallbackErrorTimeout",
)


def _is_metal_race(exc: BaseException) -> bool:
    msg = str(exc)
    return any(hint in msg for hint in _METAL_HINTS)


def mlx_transcribe(*args: Any, **kwargs: Any) -> Any:
    """Run mlx_whisper.transcribe under the process-wide Metal lock."""
    import mlx_whisper

    last_err: BaseException | None = None
    for attempt in range(3):
        try:
            with _MLX_LOCK:
                return mlx_whisper.transcribe(*args, **kwargs)
        except RuntimeError as exc:
            if not _is_metal_race(exc) or attempt >= 2:
                raise
            last_err = exc
            wait = 0.6 * (attempt + 1)
            logger.warning(
                "mlx Metal race (attempt %d/3); retry in %.1fs: %s",
                attempt + 1,
                wait,
                exc,
            )
            time.sleep(wait)
    assert last_err is not None
    raise last_err
