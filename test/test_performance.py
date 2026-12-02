from server.performance import PerformanceMeter, Timer


def test_timer_measures_elapsed_ms():
    with Timer() as timer:
        total = sum(range(10_000))
    assert total >= 0
    assert timer.elapsed_ms >= 0


def test_performance_meter_summary(credentials):
    assert credentials["host"]
    meter = PerformanceMeter(maxlen=50)
    meter.record(audio_seconds=2.0, processing_ms=200.0, text_chars=12)
    meter.record(audio_seconds=1.0, processing_ms=150.0, text_chars=8)
    summary = meter.summary()
    assert summary["count"] == 2
    assert summary["avg_processing_ms"] == 175.0
    assert summary["last"]["text_chars"] == 8
    assert summary["avg_realtime_factor"] > 0
