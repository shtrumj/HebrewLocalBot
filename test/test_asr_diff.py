"""Local vs ElevenLabs delta helpers."""

from pathlib import Path

import numpy as np

from server.asr_diff import _norm_phrase, find_deltas
from server.voice_catalog import catalog_dir, save_manifest, save_segments, write_wav_pcm16


def test_norm_phrase_ignores_punctuation():
    assert _norm_phrase("מה נשמע?") == _norm_phrase("מה נשמע")


def test_find_deltas_reports_mismatch(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.asr_diff.ROOT", tmp_path)
    call_id = "diff-1"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 8, 400, dtype="<i2").tobytes()
    write_wav_pcm16(base / "mixed.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-07T09:47:52+00:00"})
    save_segments(
        call_id,
        [
            {"speaker": "agent", "text": "עוד שלום", "t0": 0.0, "t1": 1.0, "final": True},
            {"speaker": "caller", "text": "אה יושב", "t0": 1.2, "t1": 2.5, "final": True},
            {"speaker": "agent", "text": "מה נשמע?", "t0": 3.0, "t1": 4.0, "final": True},
        ],
    )

    def fake_scribe(call_id, language="he", force=False):
        return {
            "model": "scribe_v3",
            "text": "טרוט שלום היי אושר מה נשמע",
            "words": [
                {"text": "טרוט", "t0": 0.0, "t1": 0.4},
                {"text": "שלום", "t0": 0.4, "t1": 0.9},
                {"text": "היי", "t0": 1.2, "t1": 1.6},
                {"text": "אושר", "t0": 1.6, "t1": 2.3},
                {"text": "מה", "t0": 3.0, "t1": 3.3},
                {"text": "נשמע", "t0": 3.3, "t1": 3.9},
            ],
        }

    monkeypatch.setattr("server.asr_diff.transcribe_call", fake_scribe)
    result = find_deltas(call_id)
    assert result["delta_count"] >= 2
    ours = {d["ours"] for d in result["deltas"]}
    theirs = {d["theirs"] for d in result["deltas"]}
    assert "עוד שלום" in ours
    assert "טרוט שלום" in theirs
    for delta in result["deltas"]:
        assert delta["listen_t1"] - delta["t1"] >= 4.9
        assert delta["t0"] - delta["listen_t0"] >= 0
