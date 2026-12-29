"""Call media storage targets (local staging, Volumes, SMB/NFS on macOS)."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

from server.config import ROOT
from server.db import connect, ensure_db, row_to_dict

logger = logging.getLogger(__name__)

STAGING_ROOT = ROOT / "data" / "voice_catalog"
MOUNTS_ROOT = ROOT / "data" / "mounts"
VOLUMES_ROOT = Path("/Volumes")

_remount_lock = threading.Lock()
_remount_state: dict[str, Any] = {
    "running": False,
    "last_attempt": 0.0,
    "last_warning": 0.0,
    "last_error": "",
}
_watch_started = False
REMOUNT_INTERVAL_S = 30.0
WARNING_INTERVAL_S = 60.0
SECRETS_PATH = ROOT / "data" / "storage_secrets.json"

_migrate_lock = threading.Lock()
_migrate_state: dict[str, Any] = {
    "running": False,
    "total": 0,
    "done": 0,
    "failed": 0,
    "current": "",
    "error": "",
    "target_id": "",
    "percent": 0,
    "owner": "",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_call_id(call_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in (call_id or ""))


def staging_dir(call_id: str, *, create: bool = True) -> Path:
    path = STAGING_ROOT / safe_call_id(call_id)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_call_storage_path(call_id: str, path: Path | None = None) -> str:
    cid = (call_id or "").strip()
    if not cid:
        return ""
    ensure_db(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT storage_path FROM calls WHERE id = ?", (cid,)
        ).fetchone()
    if not row:
        return ""
    return str(row["storage_path"] or "").strip()


def set_call_storage_path(
    call_id: str, storage_path: str, path: Path | None = None
) -> None:
    cid = (call_id or "").strip()
    if not cid:
        return
    ensure_db(path)
    with connect(path) as conn:
        conn.execute(
            "UPDATE calls SET storage_path = ? WHERE id = ?",
            (str(storage_path or "").strip(), cid),
        )


def resolve_call_dir(
    call_id: str,
    *,
    create: bool = True,
    storage_path: str = "",
    path: Path | None = None,
) -> Path:
    """Prefer DB/explicit storage_path; otherwise local staging."""
    explicit = (storage_path or "").strip() or get_call_storage_path(call_id, path=path)
    if explicit:
        resolved = Path(explicit)
        if resolved.is_dir() or not create:
            if create:
                resolved.mkdir(parents=True, exist_ok=True)
            return resolved
    return staging_dir(call_id, create=create)


def ensure_storage_tables(path: Path | None = None) -> None:
    ensure_db(path)
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM storage_targets").fetchone()
        if int(count["n"] or 0) == 0:
            now = _now()
            conn.execute(
                """
                INSERT INTO storage_targets(
                  id, name, kind, mount_path, share_url, is_default, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    "אחסון מקומי (staging)",
                    "local",
                    str(STAGING_ROOT.resolve()),
                    "",
                    now,
                    now,
                ),
            )


def backfill_storage_paths(path: Path | None = None) -> int:
    """Fill empty storage_path for calls that still live under staging."""
    ensure_storage_tables(path)
    updated = 0
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT id, storage_path FROM calls WHERE storage_path IS NULL OR storage_path = ''"
        ).fetchall()
    for row in rows:
        cid = str(row["id"])
        folder = STAGING_ROOT / safe_call_id(cid)
        if folder.is_dir():
            set_call_storage_path(cid, str(folder.resolve()), path=path)
            updated += 1
    return updated


def list_volumes() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [
        {
            "name": "אחסון מקומי (staging)",
            "path": str(STAGING_ROOT.resolve()),
            "kind": "local",
            "writable": os.access(STAGING_ROOT, os.W_OK),
        }
    ]
    if VOLUMES_ROOT.is_dir():
        for child in sorted(VOLUMES_ROOT.iterdir()):
            if not child.is_dir():
                continue
            # Skip system pseudo-volumes.
            if child.name.startswith("."):
                continue
            items.append(
                {
                    "name": child.name,
                    "path": str(child.resolve()),
                    "kind": "volume",
                    "writable": os.access(child, os.W_OK),
                }
            )
    return items


def list_targets(path: Path | None = None) -> list[dict[str, Any]]:
    ensure_storage_tables(path)
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT id, name, kind, mount_path, share_url, is_default, created_at, updated_at
            FROM storage_targets
            ORDER BY is_default DESC, name COLLATE NOCASE
            """
        ).fetchall()
    out = []
    for row in rows:
        item = row_to_dict(row) or {}
        mount = Path(str(item.get("mount_path") or ""))
        item["exists"] = mount.is_dir()
        item["writable"] = mount.is_dir() and os.access(mount, os.W_OK)
        item["is_default"] = bool(item.get("is_default"))
        out.append(item)
    return out


def get_default_target(path: Path | None = None) -> Optional[dict[str, Any]]:
    for row in list_targets(path):
        if row.get("is_default"):
            return row
    targets = list_targets(path)
    return targets[0] if targets else None


def default_archive_available(path: Path | None = None) -> bool:
    """True when the configured default archive target exists and is writable."""
    target = get_default_target(path)
    if not target or not target.get("mount_path"):
        return False
    root = Path(str(target["mount_path"]))
    staging = STAGING_ROOT.resolve()
    try:
        if root.resolve() == staging:
            return True
    except Exception:
        pass
    return root.is_dir() and _writable_dir(root)


def get_default_root(path: Path | None = None) -> Path:
    """Archive root when NAS/Volume is online; otherwise local staging (offline fallback)."""
    target = get_default_target(path)
    staging = STAGING_ROOT.resolve()
    if target and target.get("mount_path"):
        root = Path(str(target["mount_path"]))
        try:
            if root.resolve() == staging:
                return staging
        except Exception:
            pass
        if root.is_dir() and _writable_dir(root):
            return root
        request_default_remount(path)
        _warn_storage_offline(root)
    return staging


def _warn_storage_offline(root: Path) -> None:
    import time

    now = time.time()
    if now - float(_remount_state.get("last_warning") or 0.0) < WARNING_INTERVAL_S:
        return
    _remount_state["last_warning"] = now
    logger.warning(
        "default storage %s unavailable — using local staging until it is online",
        root,
    )


def set_default_target(target_id: str, path: Path | None = None) -> dict[str, Any]:
    ensure_storage_tables(path)
    tid = (target_id or "").strip()
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM storage_targets WHERE id = ?", (tid,)
        ).fetchone()
        if row is None:
            raise ValueError("target not found")
        now = _now()
        conn.execute("UPDATE storage_targets SET is_default = 0")
        conn.execute(
            "UPDATE storage_targets SET is_default = 1, updated_at = ? WHERE id = ?",
            (now, tid),
        )
        refreshed = conn.execute(
            "SELECT * FROM storage_targets WHERE id = ?", (tid,)
        ).fetchone()
    return row_to_dict(refreshed) or {}


def _writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".hlb_write_{uuid.uuid4().hex[:8]}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def register_target(
    *,
    name: str,
    kind: str,
    mount_path: str,
    share_url: str = "",
    make_default: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    ensure_storage_tables(path)
    root = Path(mount_path).expanduser()
    if not root.is_dir():
        raise ValueError("mount path does not exist")
    if not _writable_dir(root):
        raise ValueError("mount path is not writable")
    now = _now()
    tid = str(uuid.uuid4())
    kind_norm = (kind or "volume").strip().lower()
    if kind_norm not in {"local", "smb", "nfs", "volume"}:
        kind_norm = "volume"
    with connect(path) as conn:
        if make_default:
            conn.execute("UPDATE storage_targets SET is_default = 0")
        # Avoid duplicates on same mount_path.
        existing = conn.execute(
            "SELECT id FROM storage_targets WHERE mount_path = ?",
            (str(root.resolve()),),
        ).fetchone()
        if existing:
            tid = str(existing["id"])
            if make_default:
                conn.execute("UPDATE storage_targets SET is_default = 0")
            conn.execute(
                """
                UPDATE storage_targets
                SET name = ?, kind = ?, share_url = ?,
                    is_default = CASE WHEN ? THEN 1 ELSE is_default END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    (name or root.name).strip() or root.name,
                    kind_norm,
                    share_url or "",
                    1 if make_default else 0,
                    now,
                    tid,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO storage_targets(
                  id, name, kind, mount_path, share_url, is_default, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    (name or root.name).strip() or root.name,
                    kind_norm,
                    str(root.resolve()),
                    share_url or "",
                    1 if make_default else 0,
                    now,
                    now,
                ),
            )
        row = conn.execute(
            "SELECT * FROM storage_targets WHERE id = ?", (tid,)
        ).fetchone()
    return row_to_dict(row) or {}


def delete_target(
    target_id: str, *, unmount: bool = False, path: Path | None = None
) -> bool:
    ensure_storage_tables(path)
    tid = (target_id or "").strip()
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM storage_targets WHERE id = ?", (tid,)
        ).fetchone()
        if row is None:
            return False
        item = row_to_dict(row) or {}
        if item.get("is_default"):
            raise ValueError("cannot delete the default target")
        mount = Path(str(item.get("mount_path") or ""))
        mount_s = str(mount)
        under_volumes = mount_s.startswith(str(VOLUMES_ROOT))
        under_app_mounts = mount_s.startswith(str(MOUNTS_ROOT))
        if unmount and mount.is_dir() and (under_volumes or under_app_mounts):
            try:
                unmount_path(mount)
            except Exception:
                logger.exception("unmount failed for %s", mount)
        conn.execute("DELETE FROM storage_targets WHERE id = ?", (tid,))
    return True


def _run(cmd: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _mount_label(raw: str, fallback: str) -> str:
    label = (raw or fallback).strip() or fallback
    return re.sub(r"[^\w.\-]+", "-", label)[:48] or "share"


def _existing_volume_candidates(*names: str) -> list[Path]:
    """Prefer shares already mounted by Finder under /Volumes (no mkdir needed)."""
    found: list[Path] = []
    if not VOLUMES_ROOT.is_dir():
        return found
    wanted = {n.lower() for n in names if n}
    for child in VOLUMES_ROOT.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name.lower() in wanted and _writable_dir(child):
            found.append(child)
    return found


def _ensure_user_mount_point(label: str) -> Path:
    """Create mount dir under data/mounts — /Volumes is root-owned on macOS."""
    MOUNTS_ROOT.mkdir(parents=True, exist_ok=True)
    mount_point = MOUNTS_ROOT / label
    try:
        mount_point.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise RuntimeError(
            "אין הרשאה ליצור תיקיית mount. נסה לחבר את השיתוף ב-Finder ואז הוסף אותו מיעדי Volumes."
        ) from exc
    return mount_point


def _wait_for_volume(*names: str, timeout_s: float = 12.0) -> Optional[Path]:
    import time

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        hits = _existing_volume_candidates(*names)
        if hits:
            return hits[0]
        time.sleep(0.4)
    return None


def mount_smb(
    *,
    host: str,
    share: str,
    username: str,
    password: str,
    mount_name: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    host_s = (host or "").strip().lstrip("/")
    share_s = (share or "").strip().strip("/")
    if not host_s or not share_s:
        raise ValueError("host and share required")
    label = _mount_label(mount_name or share_s, share_s)
    share_url = f"//{host_s}/{share_s}"
    user_raw = (username or "").strip()
    pwd_raw = password or ""

    # 1) Already mounted in Finder /Volumes.
    existing = _existing_volume_candidates(label, share_s, share_s.replace(" ", "-"))
    if existing:
        row = register_target(
            name=label,
            kind="smb",
            mount_path=str(existing[0]),
            share_url=share_url,
            make_default=False,
            path=path,
        )
        _save_smb_secret(str(row.get("id") or ""), user_raw, pwd_raw)
        return row

    user = quote(user_raw, safe="")
    pwd = quote(pwd_raw, safe="")
    # 2) Ask macOS/Finder to mount (creates /Volumes entry without our mkdir).
    smb_url = f"smb://{user}:{pwd}@{host_s}/{share_s}"
    open_result = _run(["/usr/bin/open", smb_url], timeout=30)
    if open_result.returncode == 0:
        found = _wait_for_volume(label, share_s, share_s.replace(" ", "-"))
        if found and _writable_dir(found):
            row = register_target(
                name=label,
                kind="smb",
                mount_path=str(found),
                share_url=share_url,
                make_default=False,
                path=path,
            )
            _save_smb_secret(str(row.get("id") or ""), user_raw, pwd_raw)
            return row

    # 3) Fall back to mount_smbfs into app-owned data/mounts (no /Volumes permission).
    mount_point = _ensure_user_mount_point(label)
    if mount_point.exists() and any(mount_point.iterdir()):
        # Might already be mounted here from a previous attempt.
        if _writable_dir(mount_point):
            row = register_target(
                name=label,
                kind="smb",
                mount_path=str(mount_point),
                share_url=share_url,
                make_default=False,
                path=path,
            )
            _save_smb_secret(str(row.get("id") or ""), user_raw, pwd_raw)
            return row
    uri = f"//{user}:{pwd}@{host_s}/{share_s}"
    try:
        result = _run(["/sbin/mount_smbfs", uri, str(mount_point)])
    except PermissionError as exc:
        raise RuntimeError(
            "אין הרשאה לחיבור SMB. חבר ב-Finder (⌘K) ואז לחץ «הוסף כיעד» תחת Volumes."
        ) from exc
    if result.returncode != 0:
        try:
            if mount_point.is_dir() and not any(mount_point.iterdir()):
                mount_point.rmdir()
        except Exception:
            pass
        err = (result.stderr or result.stdout or "mount_smbfs failed").strip()
        raise RuntimeError(err or "חיבור SMB נכשל")
    if not _writable_dir(mount_point):
        raise RuntimeError("השיתוף חובר אך אינו ניתן לכתיבה")
    row = register_target(
        name=label,
        kind="smb",
        mount_path=str(mount_point),
        share_url=share_url,
        make_default=False,
        path=path,
    )
    _save_smb_secret(str(row.get("id") or ""), user_raw, pwd_raw)
    return row


def mount_nfs(
    *,
    server_path: str,
    mount_name: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    """Mount host:/export via NFS into data/mounts (or reuse /Volumes)."""
    export = (server_path or "").strip()
    if ":" not in export:
        raise ValueError("NFS path must look like host:/export")
    host, _, remote = export.partition(":")
    if not host or not remote:
        raise ValueError("invalid NFS path")
    label = _mount_label(
        mount_name or remote.strip("/").replace("/", "-") or host, host
    )

    existing = _existing_volume_candidates(label)
    if existing:
        return register_target(
            name=label,
            kind="nfs",
            mount_path=str(existing[0]),
            share_url=export,
            make_default=False,
            path=path,
        )

    mount_point = _ensure_user_mount_point(label)
    if mount_point.exists() and any(mount_point.iterdir()) and _writable_dir(mount_point):
        return register_target(
            name=label,
            kind="nfs",
            mount_path=str(mount_point),
            share_url=export,
            make_default=False,
            path=path,
        )
    try:
        result = _run(
            ["/sbin/mount", "-t", "nfs", f"{host}:{remote}", str(mount_point)]
        )
    except PermissionError as exc:
        raise RuntimeError(
            "אין הרשאה לחיבור NFS. חבר ב-Finder ואז הוסף את ה-Volume כיעד."
        ) from exc
    if result.returncode != 0:
        try:
            if mount_point.is_dir() and not any(mount_point.iterdir()):
                mount_point.rmdir()
        except Exception:
            pass
        err = (result.stderr or result.stdout or "mount nfs failed").strip()
        raise RuntimeError(err or "חיבור NFS נכשל")
    if not _writable_dir(mount_point):
        raise RuntimeError("השיתוף חובר אך אינו ניתן לכתיבה")
    return register_target(
        name=label,
        kind="nfs",
        mount_path=str(mount_point),
        share_url=export,
        make_default=False,
        path=path,
    )


def _secrets_file() -> Path:
    return SECRETS_PATH


def _load_secrets() -> dict[str, Any]:
    path = _secrets_file()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("could not read storage secrets", exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def _save_smb_secret(target_id: str, username: str, password: str) -> None:
    tid = (target_id or "").strip()
    if not tid or not (username or password):
        return
    data = _load_secrets()
    data[tid] = {"username": username or "", "password": password or ""}
    path = _secrets_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _smb_credentials(target: dict[str, Any]) -> tuple[str, str]:
    env_user = (os.getenv("SMB_USERNAME") or os.getenv("PBX_SMB_USER") or "").strip()
    env_pass = os.getenv("SMB_PASSWORD") or os.getenv("PBX_SMB_PASSWORD") or ""
    if env_user or env_pass:
        return env_user, env_pass
    saved = _load_secrets().get(str(target.get("id") or ""))
    if isinstance(saved, dict):
        return str(saved.get("username") or ""), str(saved.get("password") or "")
    return "", ""


def _smb_share_parts(share_url: str) -> tuple[str, str]:
    text = (share_url or "").strip()
    if text.lower().startswith("smb://"):
        text = text[6:]
    text = text.lstrip("/")
    if "@" in text:
        text = text.split("@", 1)[1]
    host, _, share = text.partition("/")
    return host.strip(), share.strip().strip("/")


def _applescript_string(value: str) -> str:
    return (value or "").replace("\\", "\\\\").replace('"', '\\"')


def _set_target_mount_path(target_id: str, mount_path: str, path: Path | None = None) -> None:
    tid = (target_id or "").strip()
    if not tid or not mount_path:
        return
    ensure_storage_tables(path)
    with connect(path) as conn:
        conn.execute(
            "UPDATE storage_targets SET mount_path = ?, updated_at = ? WHERE id = ?",
            (str(Path(mount_path).resolve()), _now(), tid),
        )


def _drop_readonly_mount(mount: Path) -> None:
    if not mount.exists():
        return
    try:
        if mount.is_dir() and _writable_dir(mount):
            return
    except Exception:
        pass
    try:
        unmount_path(mount)
    except Exception:
        logger.debug("could not unmount read-only storage %s", mount, exc_info=True)


def _remount_smb(target: dict[str, Any], path: Path | None = None) -> bool:
    host, share = _smb_share_parts(str(target.get("share_url") or ""))
    if not host or not share:
        _remount_state["last_error"] = "smb share url missing"
        return False
    username, password = _smb_credentials(target)
    if not username and not password:
        _remount_state["last_error"] = "smb credentials missing"
        logger.warning(
            "cannot remount %s: no saved SMB username or password",
            target.get("mount_path") or share,
        )
        return False

    label = _mount_label(str(target.get("name") or share), share)
    wanted = Path(str(target.get("mount_path") or ""))
    _drop_readonly_mount(wanted)

    user = quote(username, safe="")
    pwd = quote(password, safe="")
    url = f"smb://{user}:{pwd}@{host}/{share}"
    script = f'mount volume "{_applescript_string(url)}"'
    try:
        _run(["/usr/bin/osascript", "-e", script], timeout=30)
    except Exception:
        logger.debug("osascript remount failed for %s", share, exc_info=True)

    found = _wait_for_volume(label, share, wanted.name, timeout_s=8.0)
    if found and _writable_dir(found):
        _set_target_mount_path(str(target.get("id") or ""), str(found), path=path)
        logger.info("remounted default storage at %s", found)
        return True
    if found:
        _drop_readonly_mount(found)

    mount_point = _ensure_user_mount_point(label)
    uri = f"//{user}:{pwd}@{host}/{share}"
    try:
        result = _run(["/sbin/mount_smbfs", uri, str(mount_point)], timeout=30)
    except Exception as exc:
        _remount_state["last_error"] = str(exc)
        return False
    if result.returncode != 0 or not _writable_dir(mount_point):
        _remount_state["last_error"] = (result.stderr or result.stdout or "smb remount failed").strip()
        _drop_readonly_mount(mount_point)
        return False
    _set_target_mount_path(str(target.get("id") or ""), str(mount_point), path=path)
    logger.info("remounted default storage at %s", mount_point)
    return True


def _remount_nfs(target: dict[str, Any], path: Path | None = None) -> bool:
    export = str(target.get("share_url") or "").strip()
    if ":" not in export:
        _remount_state["last_error"] = "nfs share url missing"
        return False
    try:
        mount_nfs(
            server_path=export,
            mount_name=str(target.get("name") or ""),
            path=path,
        )
    except Exception as exc:
        _remount_state["last_error"] = str(exc)
        return False
    root = Path(str(target.get("mount_path") or ""))
    if root.is_dir() and _writable_dir(root):
        return True
    refreshed = get_default_target(path)
    if refreshed and refreshed.get("mount_path"):
        mounted = Path(str(refreshed["mount_path"]))
        return mounted.is_dir() and _writable_dir(mounted)
    return False


def remount_default_if_needed(path: Path | None = None) -> bool:
    """Remount the default SMB/NFS target when its folder is missing or read-only."""
    import time

    target = get_default_target(path)
    if not target:
        return False
    kind = str(target.get("kind") or "").strip().lower()
    if kind not in {"smb", "nfs"}:
        return False
    root = Path(str(target.get("mount_path") or ""))
    if root.is_dir() and _writable_dir(root):
        return True
    now = time.time()
    with _remount_lock:
        if _remount_state.get("running"):
            return False
        if now - float(_remount_state.get("last_attempt") or 0.0) < REMOUNT_INTERVAL_S:
            return False
        _remount_state["running"] = True
        _remount_state["last_attempt"] = now
    try:
        if kind == "smb":
            ok = _remount_smb(target, path=path)
        else:
            ok = _remount_nfs(target, path=path)
        if not ok:
            logger.warning(
                "automatic remount of %s failed: %s",
                target.get("mount_path") or target.get("share_url"),
                _remount_state.get("last_error") or "still offline",
            )
        return ok
    finally:
        with _remount_lock:
            _remount_state["running"] = False


def request_default_remount(path: Path | None = None) -> None:
    """Start a remount in the background. Status polls must not wait for the NAS."""
    import time

    if time.time() - float(_remount_state.get("last_attempt") or 0.0) < REMOUNT_INTERVAL_S:
        return
    if _remount_state.get("running"):
        return

    def runner() -> None:
        try:
            remount_default_if_needed(path)
        except Exception:
            logger.exception("background storage remount failed")

    threading.Thread(target=runner, name="storage-remount-once", daemon=True).start()


def start_storage_watch() -> None:
    """Keep trying to remount the default archive while the server is running."""
    global _watch_started
    if _watch_started:
        return
    _watch_started = True

    def loop() -> None:
        import time

        while True:
            try:
                remount_default_if_needed()
            except Exception:
                logger.exception("storage remount watch failed")
            time.sleep(REMOUNT_INTERVAL_S)

    threading.Thread(target=loop, name="storage-remount-watch", daemon=True).start()


def unmount_path(mount_point: Path) -> None:
    point = Path(mount_point)
    result = _run(["/usr/sbin/diskutil", "unmount", str(point)])
    if result.returncode != 0:
        result = _run(["/sbin/umount", str(point)])
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "unmount failed").strip()
        raise RuntimeError(err)


def _rewrite_manifest_audio(call_id: str, dest_dir: Path) -> dict[str, str]:
    from server.voice_catalog import load_manifest, save_manifest

    man = load_manifest(call_id) or {}
    audio: dict[str, str] = {}
    for kind in ("mixed", "caller", "agent"):
        wav = dest_dir / f"{kind}.wav"
        if wav.exists():
            try:
                audio[kind] = str(wav.relative_to(ROOT))
            except ValueError:
                audio[kind] = str(wav)
    man["audio"] = audio
    man["storage_path"] = str(dest_dir)
    # Temporarily point resolve at dest for save_manifest via storage_path already set.
    save_manifest(call_id, man)
    return audio


def migrate_call_dir(
    call_id: str,
    dest_root: Path | str,
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    """Move a call folder to dest_root/<call_id> and update DB paths."""
    from server.db import connect as db_connect

    cid = (call_id or "").strip()
    if not cid:
        raise ValueError("call_id required")
    dest_root_p = Path(dest_root)
    if not dest_root_p.is_dir():
        raise ValueError("destination root missing")
    safe = safe_call_id(cid)
    src = resolve_call_dir(cid, create=False, path=path)
    if not src.is_dir():
        raise FileNotFoundError(f"call folder missing: {cid}")
    dest = dest_root_p / safe
    if src.resolve() == dest.resolve():
        set_call_storage_path(cid, str(dest.resolve()), path=path)
        return {"call_id": cid, "storage_path": str(dest.resolve()), "moved": False}

    if dest.exists():
        # Already present at destination — prefer dest and drop empty/stale src.
        if src.resolve() != dest.resolve() and src.is_dir():
            try:
                shutil.rmtree(src)
            except Exception:
                logger.exception("failed removing leftover staging for %s", cid)
        set_call_storage_path(cid, str(dest.resolve()), path=path)
        audio = _rewrite_manifest_audio(cid, dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        set_call_storage_path(cid, str(dest.resolve()), path=path)
        audio = _rewrite_manifest_audio(cid, dest)

    with db_connect(path) as conn:
        conn.execute(
            "UPDATE calls SET storage_path = ?, audio_json = ? WHERE id = ?",
            (
                str(dest.resolve()),
                json.dumps(audio, ensure_ascii=False),
                cid,
            ),
        )
    return {
        "call_id": cid,
        "storage_path": str(dest.resolve()),
        "moved": True,
        "audio": audio,
    }


def _live_call_ids() -> set[str]:
    try:
        from server.live_calls import live_hub

        return {
            str(item.get("call_id") or item.get("id") or "")
            for item in (live_hub.list_calls() or [])
            if item.get("call_id") or item.get("id")
        }
    except Exception:
        return set()


def migrate_progress() -> dict[str, Any]:
    with _migrate_lock:
        state = dict(_migrate_state)
    total = int(state.get("total") or 0)
    finished = int(state.get("done") or 0) + int(state.get("failed") or 0)
    if total > 0:
        state["percent"] = min(100, int(round(100 * finished / total)))
    elif state.get("running"):
        state["percent"] = 0
    elif finished:
        state["percent"] = 100
    else:
        state["percent"] = 0
    return state


def prepare_migrate_dest(dest_root: Path | str) -> Path:
    dest = Path(dest_root)
    if not dest.is_dir():
        raise ValueError("יעד ההעברה לא נמצא")
    if not _writable_dir(dest):
        raise ValueError("יעד ההעברה אינו ניתן לכתיבה")
    try:
        if dest.resolve() == STAGING_ROOT.resolve():
            raise ValueError("האחסון המרוחק לא זמין. חברו את השיתוף ואז העבירו את השיחות.")
    except ValueError:
        raise
    except Exception:
        pass
    return dest


def migrate_all(
    dest_root: Path | str,
    *,
    target_id: str = "",
    path: Path | None = None,
) -> dict[str, Any]:
    """Move staging call folders to dest_root (skips live calls)."""
    dest = prepare_migrate_dest(dest_root)

    with _migrate_lock:
        already = bool(_migrate_state.get("running"))
        if already and _migrate_state.get("owner") == "direct":
            raise RuntimeError("migration already running")
        _migrate_state.update(
            {
                "running": True,
                "owner": "direct" if not already else _migrate_state.get("owner") or "direct",
                "total": 0,
                "done": 0,
                "failed": 0,
                "current": "",
                "error": "",
                "target_id": target_id,
            }
        )

    failed = 0
    done = 0
    try:
        live_ids = _live_call_ids()
        candidates: list[str] = []
        if STAGING_ROOT.is_dir():
            for child in sorted(STAGING_ROOT.iterdir()):
                if not child.is_dir():
                    continue
                if child.name in live_ids:
                    continue
                # Skip if already under destination.
                if dest.resolve() in child.resolve().parents:
                    continue
                if (dest / child.name).is_dir() and child.resolve() != (dest / child.name).resolve():
                    candidates.append(child.name)
                elif child.resolve() != (dest / child.name).resolve():
                    candidates.append(child.name)

        # Also migrate DB rows whose storage_path is still staging but folder moved oddly.
        with connect(path) as conn:
            rows = conn.execute("SELECT id, storage_path FROM calls").fetchall()
        for row in rows:
            cid = str(row["id"])
            if cid in live_ids or cid in candidates:
                continue
            stored = str(row["storage_path"] or "")
            staging = STAGING_ROOT / safe_call_id(cid)
            if staging.is_dir() and dest.resolve() not in staging.resolve().parents:
                if staging.resolve() != (dest / safe_call_id(cid)).resolve():
                    candidates.append(cid)

        # Unique preserve order
        seen: set[str] = set()
        ordered: list[str] = []
        for cid in candidates:
            if cid not in seen:
                seen.add(cid)
                ordered.append(cid)

        with _migrate_lock:
            _migrate_state["total"] = len(ordered)

        for cid in ordered:
            with _migrate_lock:
                _migrate_state["current"] = cid
            try:
                migrate_call_dir(cid, dest, path=path)
                done += 1
            except Exception as exc:
                failed += 1
                logger.exception("migrate failed for %s: %s", cid, exc)
            with _migrate_lock:
                _migrate_state["done"] = done
                _migrate_state["failed"] = failed
    except Exception as exc:
        with _migrate_lock:
            _migrate_state["error"] = str(exc)
        raise
    finally:
        with _migrate_lock:
            _migrate_state["running"] = False
            _migrate_state["owner"] = ""
            _migrate_state["current"] = ""
            if failed and not done and not _migrate_state.get("error"):
                _migrate_state["error"] = "all migrations failed"
    return migrate_progress()


def start_migrate_all_async(
    dest_root: Path | str,
    *,
    target_id: str = "",
    path: Path | None = None,
) -> None:
    dest = prepare_migrate_dest(dest_root)
    with _migrate_lock:
        if _migrate_state.get("running"):
            raise RuntimeError("migration already running")
        _migrate_state.update(
            {
                "running": True,
                "owner": "async",
                "total": 0,
                "done": 0,
                "failed": 0,
                "current": "",
                "error": "",
                "target_id": target_id,
                "percent": 0,
            }
        )

    def runner() -> None:
        try:
            migrate_all(dest, target_id=target_id, path=path)
        except Exception as exc:
            logger.exception("storage migrate failed")
            with _migrate_lock:
                _migrate_state["running"] = False
                _migrate_state["owner"] = ""
                _migrate_state["current"] = ""
                _migrate_state["error"] = str(exc)

    thread = threading.Thread(
        target=runner,
        daemon=True,
        name="hlb-storage-migrate",
    )
    thread.start()


def archive_call_after_ready(call_id: str, path: Path | None = None) -> dict[str, Any]:
    """Move a finished call from staging to the default archive root if needed.

    Live capture always writes locally. After the call is ready, this moves it to
    the default NAS/Volume when that target is online and writable. If the NAS is
    offline, the call stays on local staging until a later archive/migrate succeeds.
    """
    cid = (call_id or "").strip()
    if not cid:
        return {"moved": False, "reason": "empty"}
    if cid in _live_call_ids():
        return {"moved": False, "reason": "live"}
    staging = STAGING_ROOT.resolve()
    default_root = get_default_root(path)
    if default_root.resolve() == staging:
        folder = staging_dir(cid, create=False)
        if folder.is_dir():
            set_call_storage_path(cid, str(folder.resolve()), path=path)
        reason = (
            "default_offline_keep_local"
            if not default_archive_available(path)
            else "default_is_staging"
        )
        return {"moved": False, "reason": reason}

    folder = resolve_call_dir(cid, create=False, path=path)
    if not folder.is_dir():
        return {"moved": False, "reason": "missing_folder"}
    # Require at least segments or a wav so we don't move mid-write.
    has_media = (folder / "segments.json").exists() or (folder / "mixed.wav").exists()
    if not has_media:
        return {"moved": False, "reason": "not_ready"}
    if default_root.resolve() in folder.resolve().parents or folder.parent.resolve() == default_root.resolve():
        set_call_storage_path(cid, str(folder.resolve()), path=path)
        return {"moved": False, "reason": "already_archived"}
    try:
        result = migrate_call_dir(cid, default_root, path=path)
        return {"moved": True, **result}
    except Exception as exc:
        logger.exception("archive failed for %s — keeping local staging", cid)
        # Ensure we still point at the local folder if move did not complete.
        try:
            resolved = folder.resolve()
            under_staging = (
                staging in resolved.parents or resolved.parent == staging
            )
        except Exception:
            under_staging = False
        if folder.is_dir() and under_staging:
            set_call_storage_path(cid, str(folder.resolve()), path=path)
        return {"moved": False, "reason": str(exc)}


def storage_overview(path: Path | None = None) -> dict[str, Any]:
    ensure_storage_tables(path)
    backfilled = backfill_storage_paths(path)
    staging = STAGING_ROOT.resolve()
    usage = 0
    call_dirs = 0
    if staging.is_dir():
        for child in staging.iterdir():
            if child.is_dir():
                call_dirs += 1
                for f in child.rglob("*"):
                    if f.is_file():
                        try:
                            usage += f.stat().st_size
                        except OSError:
                            pass
    default = get_default_target(path)
    return {
        "staging_path": str(staging),
        "staging_calls": call_dirs,
        "staging_bytes": usage,
        "volumes": list_volumes(),
        "targets": list_targets(path),
        "default_target_id": (default or {}).get("id") or "",
        "default_root": str(get_default_root(path)),
        "backfilled": backfilled,
        "migrate": migrate_progress(),
        "platform": os.uname().sysname if hasattr(os, "uname") else "",
    }
