from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("WHISPER_SKIP_WARMUP", "1")

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def credentials() -> dict:
    path = ROOT / "credentials.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def sample_pcm16() -> bytes:
    """Quiet-but-audible 16-bit PCM tone-ish noise at 16 kHz for ~0.25s."""
    import numpy as np

    sr = 16_000
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    wave = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    pcm = (wave * 32767.0).astype(np.int16)
    return pcm.tobytes()


@pytest.fixture(autouse=True)
def _isolated_review_state(tmp_path_factory, monkeypatch):
    """Keep clips ignored in the real review wizard out of the tests."""
    from server import asr_review

    monkeypatch.setattr(asr_review, "REVIEW_PATH", tmp_path_factory.mktemp("review") / "review.json")
