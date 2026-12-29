"""Restart the API process only when no live call, training, or score run is busy."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

REASON_LIVE = "שיחה חיה"
REASON_TRAIN = "אימון רץ"
REASON_SCORE = "מדידה רצה"
REASON_DECODE = "פענוח רץ"
REASON_PENDING = "הפעלה מחדש כבר מתבצעת"
REASON_SPAWN = "לא ניתן להפעיל את התהליך החדש"

# A MixMonitor tail appends mixed.pcm every few hundred milliseconds.
PCM_FRESH_S = 4.0
RECHECK_PAUSE_S = 0.2
PORT_WAIT_TIMEOUT_S = 45.0

_pending = False
_pending_lock = threading.Lock()
_pcm_sizes: dict[str, int] = {}
_scan_lock = threading.Lock()
_scan_running = False
_last_growing = False
_last_scan_at = 0.0
SCAN_CACHE_S = 2.0
SCAN_WAIT_S = 0.25


class RestartRejected(RuntimeError):
    """Idle gate refused the restart. The current process stays up."""


def live_call_busy() -> bool:
    """True while the live-call hub still has a call starting or in progress."""
    try:
        from server.live_calls import live_hub

        calls = live_hub.list_calls() or []
    except Exception:
        logger.exception("live-call check failed; blocking restart")
        return True
    return any(str(call.get("status") or "") in {"live", "starting"} for call in calls)


def training_is_busy() -> bool:
    try:
        from server.asr_train.train import training_busy

        return bool(training_busy())
    except Exception:
        logger.exception("training check failed; blocking restart")
        return True


def score_is_busy() -> bool:
    try:
        from server.asr_score import score_busy

        return bool(score_busy())
    except Exception:
        logger.exception("score check failed; blocking restart")
        return True


def file_asr_busy() -> bool:
    """True while a file ASR (retranscribe or speaker split) holds the GPU."""
    try:
        from server.call_summary import retranscribe_busy

        if retranscribe_busy():
            return True
    except Exception:
        logger.exception("retranscribe check failed; blocking restart")
        return True
    app_mod = sys.modules.get("server.app")
    service = getattr(app_mod, "call_summary_service", None) if app_mod else None
    return bool(getattr(service, "_speaker_split_inflight", ()))


def restart_pcm_roots() -> list[Path]:
    """Catalog folders where a live MixMonitor leaves a growing mixed.pcm."""
    from server.voice_catalog import CATALOG_ROOT

    roots: list[Path] = [CATALOG_ROOT, Path("/Volumes/PBX_CALL")]
    try:
        from server.storage import get_default_target

        target = get_default_target()
        mount = str((target or {}).get("mount_path") or "").strip()
        if mount:
            roots.append(Path(mount))
    except Exception:
        logger.debug("default storage root unavailable for restart gate", exc_info=True)
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        unique.append(Path(root))
    return unique


def _iter_mixed_pcm(root: Path):
    """Yield mixed.pcm one or two levels under a catalog root."""
    try:
        children = list(root.iterdir())
    except OSError:
        return
    for child in children:
        if not child.is_dir() or child.name.startswith("."):
            continue
        direct = child / "mixed.pcm"
        if direct.is_file():
            yield direct
            continue
        try:
            nested = list(child.iterdir())
        except OSError:
            continue
        for grand in nested:
            if not grand.is_dir() or grand.name.startswith("."):
                continue
            pcm = grand / "mixed.pcm"
            if pcm.is_file():
                yield pcm


def growing_mixed_pcm(
    *,
    roots: Optional[list[Path]] = None,
    now: Optional[float] = None,
    memory: Optional[dict[str, int]] = None,
    window_s: float = PCM_FRESH_S,
) -> bool:
    """True when a mixed.pcm was written recently or grew since the last look."""
    moment = time.time() if now is None else float(now)
    store = _pcm_sizes if memory is None else memory
    scan_roots = list(restart_pcm_roots() if roots is None else roots)
    growing = False
    seen: set[str] = set()
    for root in scan_roots:
        if not root.is_dir():
            continue
        for path in _iter_mixed_pcm(root):
            try:
                st = path.stat()
            except OSError:
                continue
            key = str(path)
            seen.add(key)
            previous = store.get(key)
            fresh = (moment - float(st.st_mtime)) <= float(window_s)
            grew = previous is not None and int(st.st_size) > int(previous)
            if fresh or grew:
                growing = True
            store[key] = int(st.st_size)
    if memory is None and len(store) > 8000:
        for key in list(store):
            if key not in seen:
                store.pop(key, None)
    return growing


def _scan_growing_pcm() -> None:
    global _scan_running, _last_growing, _last_scan_at
    try:
        growing = growing_mixed_pcm()
        with _scan_lock:
            _last_growing = growing
            _last_scan_at = time.time()
    except Exception:
        logger.exception("mixed.pcm scan failed; blocking restart")
        with _scan_lock:
            _last_growing = True
            _last_scan_at = time.time()
    finally:
        with _scan_lock:
            _scan_running = False


def growing_mixed_pcm_cached(*, wait_s: float = SCAN_WAIT_S) -> bool:
    """Return the last PCM scan without waiting on a stuck archive stat.

    The admin page polls restart status every few seconds. A full walk of the
    call archive can block in stat() while file ASR is writing, and overlapping
    polls then stall the UI. One background scan updates the cache; callers
    wait briefly and otherwise keep the previous answer.
    """
    global _scan_running
    now = time.time()
    with _scan_lock:
        fresh = _last_scan_at > 0 and (now - _last_scan_at) <= SCAN_CACHE_S
        if fresh:
            return _last_growing
        if not _scan_running:
            _scan_running = True
            threading.Thread(
                target=_scan_growing_pcm, name="restart-pcm-scan", daemon=True
            ).start()
    deadline = time.time() + max(0.0, float(wait_s))
    while time.time() < deadline:
        with _scan_lock:
            if not _scan_running and _last_scan_at > 0:
                return _last_growing
        time.sleep(0.01)
    with _scan_lock:
        if _last_scan_at > 0:
            return _last_growing
    # No scan has finished yet. Refuse restart rather than guess the archive is idle.
    return True


def restart_block_reasons() -> list[str]:
    reasons: list[str] = []
    if live_call_busy() or growing_mixed_pcm_cached():
        reasons.append(REASON_LIVE)
    if file_asr_busy():
        reasons.append(REASON_DECODE)
    if training_is_busy():
        reasons.append(REASON_TRAIN)
    if score_is_busy():
        reasons.append(REASON_SCORE)
    return reasons


def restart_block_text() -> str:
    return " · ".join(restart_block_reasons())


def restart_status() -> dict[str, Any]:
    reasons = restart_block_reasons()
    return {
        "allowed": not reasons,
        "reason": " · ".join(reasons),
        "reasons": reasons,
        "pid": os.getpid(),
    }


def replacement_python() -> Path:
    from server.config import ROOT

    candidate = ROOT / "venv" / "bin" / "python"
    if candidate.is_file():
        return candidate
    return Path(sys.executable)


def spawn_replacement() -> subprocess.Popen:
    """Start a detached `python -m server.app` that waits for this process to release the port."""
    from server.config import ROOT

    python = replacement_python()
    log_path = ROOT / "data" / "logs" / "server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    env["HLB_RESTART_WAIT"] = "1"
    try:
        proc = subprocess.Popen(
            [str(python), "-m", "server.app"],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fp.close()
    logger.info("spawned replacement server pid=%s log=%s", proc.pid, log_path)
    return proc


def stop_child(proc: Any) -> None:
    """Stop only the replacement process we spawned. Never signal an unrelated pid."""
    if proc is None:
        return
    poll = getattr(proc, "poll", None)
    if callable(poll) and poll() is not None:
        return
    terminate = getattr(proc, "terminate", None)
    if not callable(terminate):
        return
    terminate()
    wait = getattr(proc, "wait", None)
    if not callable(wait):
        return
    try:
        wait(timeout=2)
    except Exception:
        if callable(poll) and poll() is None:
            try:
                terminate()
            except Exception:
                logger.debug("replacement process did not exit after terminate", exc_info=True)


def exit_current_process() -> None:
    os.kill(os.getpid(), signal.SIGTERM)


def begin_restart(*, spawn: Optional[Callable[[], Any]] = None) -> Any:
    """Spawn a replacement only when idle. Raise RestartRejected without killing this process."""
    global _pending
    reason = restart_block_text()
    if reason:
        raise RestartRejected(reason)
    with _pending_lock:
        if _pending:
            raise RestartRejected(REASON_PENDING)
        reason = restart_block_text()
        if reason:
            raise RestartRejected(reason)
        spawner = spawn or spawn_replacement
        try:
            proc = spawner()
        except Exception as exc:
            logger.exception("failed to spawn replacement server")
            raise RestartRejected(REASON_SPAWN) from exc
        reason = restart_block_text()
        if reason:
            stop_child(proc)
            raise RestartRejected(reason)
        _pending = True
        return proc


def commit_restart_exit(
    proc: Any,
    *,
    exit_process: Optional[Callable[[], None]] = None,
    pause_s: Optional[float] = None,
) -> bool:
    """Leave this process only if the server is still idle. Otherwise stop the child."""
    global _pending
    delay = RECHECK_PAUSE_S if pause_s is None else float(pause_s)
    if delay > 0:
        time.sleep(delay)
    reason = restart_block_text()
    if reason:
        stop_child(proc)
        with _pending_lock:
            _pending = False
        logger.info("restart cancelled: %s", reason)
        return False
    (exit_process or exit_current_process)()
    return True


def port_is_open(host: str, port: int) -> bool:
    import socket

    probe_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            return sock.connect_ex((probe_host, int(port))) == 0
    except OSError:
        return False


def wait_for_listen_port(
    host: str,
    port: int,
    *,
    timeout_s: float = PORT_WAIT_TIMEOUT_S,
    probe: Optional[Callable[[str, int], bool]] = None,
    pause_s: float = 0.2,
) -> bool:
    """Block until nothing is accepting on the API port, so the child can bind it."""
    check = probe or port_is_open
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if not check(host, int(port)):
            if pause_s:
                time.sleep(min(pause_s, 0.3))
            if not check(host, int(port)):
                return True
        if pause_s:
            time.sleep(pause_s)
    return False
