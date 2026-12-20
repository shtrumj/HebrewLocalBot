import json

from server.asr_train.progress import (
    archive_train_run,
    list_train_runs,
    loss_series,
    note_train_message,
    note_train_step,
    parse_step_losses,
    parse_training_log,
    pass_loss_summary,
    reset_train_progress,
    train_progress_snapshot,
)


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


def test_step_losses_and_pass_averages():
    log = [
        "מאמן LoRA · 6 קטעים · 2 מעברים · 4 צעדים.",
        "צעד 1 מתוך 4 · loss 2.000 · ממוצע 2.000",
        "loss 2.000 · ממוצע של 4 קליפים, אחד או יותר לא תואם את השמע: call «טקסט»",
        "צעד 2 מתוך 4 · loss 1.000 · ממוצע 1.500",
        "צעד 3 מתוך 4 · loss 0.500 · ממוצע 1.167",
        "צעד 4 מתוך 4 · loss 1.500 · ממוצע 1.250",
        "צעד 4 מתוך 4 · loss 1.500 · ממוצע 1.250",
    ]
    points = parse_step_losses(log)
    assert [point["step"] for point in points] == [1, 2, 3, 4]
    summary = pass_loss_summary(points, total=4, passes=2)
    assert [row["mean"] for row in summary] == [1.5, 1.0]
    assert [row["high"] for row in summary] == [1, 1]
    assert summary[0]["start"] == 1 and summary[0]["end"] == 2
    assert all(row["complete"] for row in summary)
    series = loss_series({"job_id": "job-loss", "total": 4, "log": log})
    assert series["training_clips"] == 6
    assert series["passes"] == 2
    assert len(series["points"]) == 4


def test_finished_run_is_archived(tmp_path, monkeypatch):
    import server.asr_train.progress as progress

    monkeypatch.setattr(progress, "PROGRESS_PATH", tmp_path / "progress.json")
    monkeypatch.setattr(progress, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(progress, "LOG_PATH", tmp_path / "server.log")
    progress._state.clear()
    reset_train_progress("job-archive", "טוען נתונים…")
    note_train_message("מאמן LoRA · 8 קטעים · 4 מעברים · 8 צעדים.", job_id="job-archive")
    for step in range(1, 9):
        note_train_step(job_id="job-archive", step=step, total=8, loss=2.0 - step * 0.1, avg_loss=1.5)
    assert list_train_runs() == []
    note_train_message("האימון הסתיים והאדפטר נשמר.", job_id="job-archive")
    saved = json.loads((tmp_path / "runs" / "job-archive.json").read_text(encoding="utf-8"))
    assert saved["finished"] is True
    assert len(saved["points"]) == 8
    assert saved["training_clips"] == 8
    assert [run["job_id"] for run in list_train_runs()] == ["job-archive"]
    progress._state.clear()


def test_archive_ignores_run_without_steps(tmp_path, monkeypatch):
    import server.asr_train.progress as progress

    monkeypatch.setattr(progress, "RUNS_DIR", tmp_path / "runs")
    assert archive_train_run({"job_id": "empty", "log": ["טוען נתונים…"]}) is None
    assert not (tmp_path / "runs").exists()
