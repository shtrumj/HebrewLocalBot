import json

from server.asr_train.progress import parse_training_log, note_train_step, train_progress_snapshot, reset_train_progress


SAMPLE = """
Loading STT model: mlx-community/ivrit-ai-whisper-large-v3-turbo-mlx
Starting STT Fine-Tuning (Whisper)
  Dataset: 186 samples
  Total steps: 200
Training:  56%|█████▌    | 112/200 [17:03<14:57, 10.20s/it, loss=2.6308, avg_loss=1.4380]
Training:  56%|█████▌    | 113/200 [17:13<14:40, 10.12s/it, loss=1.2702, avg_loss=1.4200]
"""


def test_parse_training_log_keeps_latest_step():
    parsed = parse_training_log(SAMPLE)
    assert parsed["step"] == 113
    assert parsed["total"] == 200
    assert parsed["percent"] == 56
    assert parsed["loss"] == 1.2702
    assert parsed["elapsed_s"] == 17 * 60 + 13
    assert parsed["eta_s"] == 14 * 60 + 40
    assert parsed["log"][-1].startswith("צעד 113 מתוך 200")
    assert "ממוצע 1.420" in parsed["log"][-1]


def test_parse_training_log_keeps_the_whole_run():
    lines = ["Starting STT Fine-Tuning (Whisper)", "  Total steps: 200"]
    for step in range(1, 91):
        lines.append(
            f"Training:  10%| | {step}/200 [00:10<01:00, 1.00s/it, loss=1.5000, avg_loss=2.0000]"
        )
    parsed = parse_training_log("\n".join(lines))
    steps = [line for line in parsed["log"] if line.startswith("צעד ")]
    assert steps[0].startswith("צעד 1 מתוך 200")
    assert steps[-1].startswith("צעד 90 מתוך 200")
    assert len(steps) == 90


def test_progress_snapshot_records_steps(tmp_path, monkeypatch):
    monkeypatch.setattr("server.asr_train.progress.PROGRESS_PATH", tmp_path / "progress.json")
    reset_train_progress("job-1", "טוען נתונים…")
    note_train_step(job_id="job-1", step=4, total=20, loss=0.5, avg_loss=0.8)
    snap = train_progress_snapshot()
    assert snap["step"] == 4
    assert snap["percent"] == 20
    assert snap["log"][0] == "טוען נתונים…"
    assert "צעד 4 מתוך 20" in snap["log"][-1]


def test_parse_training_log_ignores_a_later_model_load():
    text = SAMPLE + "\nStarted server process [9]\nLoading STT model: whisper\n"
    parsed = parse_training_log(text)
    assert parsed["step"] == 113
    assert parsed["log"][-1].startswith("צעד 113 מתוך 200")


def test_snapshot_restores_early_steps_from_the_server_log(tmp_path, monkeypatch):
    import server.asr_train.progress as progress

    monkeypatch.setattr(progress, "PROGRESS_PATH", tmp_path / "progress.json")
    monkeypatch.setattr(progress, "LOG_PATH", tmp_path / "server.log")
    progress._state.clear()
    lines = ["Starting STT Fine-Tuning (Whisper)", "  Total steps: 6"]
    for step in range(1, 4):
        lines.append(
            f"Training:  10%| | {step}/6 [00:10<01:00, 1.00s/it, loss=1.5000, avg_loss=2.0000]"
        )
    lines += ["Started server process [1]", "Loading STT model: whisper"]
    (tmp_path / "server.log").write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / "progress.json").write_text(
        json.dumps(
            {
                "step": 6,
                "total": 6,
                "log": [
                    "צעד 5 מתוך 6 · loss 0.400",
                    "צעד 6 מתוך 6 · loss 0.300",
                    "האימון הסתיים והאדפטר נשמר.",
                ],
            }
        ),
        encoding="utf-8",
    )
    snap = train_progress_snapshot()
    assert snap["log"][0].startswith("Starting STT Fine-Tuning")
    assert any(line.startswith("צעד 1 מתוך 6") and "ממוצע 2.000" in line for line in snap["log"])
    assert any("חסרים צעדים 4–4" in line for line in snap["log"])
    assert snap["log"][-1] == "האימון הסתיים והאדפטר נשמר."
