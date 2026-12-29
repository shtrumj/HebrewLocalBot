from __future__ import annotations

from pathlib import Path

from server.db import connect, ensure_db
from server.storage import (
    STAGING_ROOT,
    archive_call_after_ready,
    backfill_storage_paths,
    ensure_storage_tables,
    get_call_storage_path,
    get_default_root,
    migrate_call_dir,
    register_target,
    resolve_call_dir,
    set_default_target,
)
from server.voice_catalog import audio_path, catalog_dir, save_manifest, save_segments


def _prep_db(tmp_path: Path, monkeypatch):
    db = tmp_path / "s.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "staging")
    # Keep voice_catalog CATALOG_ROOT aligned with staging for these tests.
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "staging")
    ensure_db(db)
    ensure_storage_tables(db)
    (tmp_path / "staging").mkdir(parents=True, exist_ok=True)
    return db


def test_resolve_legacy_empty_storage_uses_staging(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    folder = catalog_dir("call-1")
    (folder / "mixed.wav").write_bytes(b"RIFF....")
    assert resolve_call_dir("call-1", path=db) == folder
    assert get_call_storage_path("call-1", path=db) == ""
    assert audio_path("call-1", "mixed") == folder / "mixed.wav"


def test_migrate_updates_storage_path_and_audio_resolve(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    cid = "call-migrate"
    src = catalog_dir(cid)
    (src / "mixed.wav").write_bytes(b"RIFF....")
    (src / "caller.wav").write_bytes(b"RIFF....")
    save_segments(cid, [{"speaker": "agent", "text": "שלום", "t0": 0, "t1": 1}])
    save_manifest(cid, {"audio": {"mixed": str(src / "mixed.wav")}})

    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO calls(
              id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at, speakers_json, audio_json, storage_path
            ) VALUES (?, 't', 't', '', '', '', '', '', '', '', '', 0, '', 'he', '[]', 't', '[]', '{}', '')
            """,
            (cid,),
        )

    dest_root = tmp_path / "archive"
    dest_root.mkdir()
    result = migrate_call_dir(cid, dest_root, path=db)
    assert result["moved"] is True
    dest = dest_root / cid
    assert dest.is_dir()
    assert not src.exists()
    assert get_call_storage_path(cid, path=db) == str(dest.resolve())
    assert resolve_call_dir(cid, path=db) == dest
    assert audio_path(cid, "mixed") == dest / "mixed.wav"


def test_archive_uses_default_target(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    cid = "call-archive"
    src = catalog_dir(cid)
    (src / "mixed.wav").write_bytes(b"RIFF....")
    save_segments(cid, [{"speaker": "agent", "text": "כן", "t0": 0, "t1": 0.2}])
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO calls(
              id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at, speakers_json, audio_json, storage_path
            ) VALUES (?, 't', 't', '', '', '', '', '', '', 'כן', '', 0, '', 'he', '[]', 't', '[]', '{}', '')
            """,
            (cid,),
        )

    archive = tmp_path / "nas"
    archive.mkdir()
    target = register_target(
        name="NAS",
        kind="volume",
        mount_path=str(archive),
        make_default=True,
        path=db,
    )
    assert target["is_default"]
    assert get_default_root(db) == archive.resolve()

    out = archive_call_after_ready(cid, path=db)
    assert out.get("moved") is True
    assert (archive / cid).is_dir()
    assert get_call_storage_path(cid, path=db) == str((archive / cid).resolve())


def test_backfill_sets_staging_paths(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    cid = "call-bf"
    folder = catalog_dir(cid)
    (folder / "mixed.wav").write_bytes(b"x")
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO calls(
              id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at, speakers_json, audio_json, storage_path
            ) VALUES (?, 't', 't', '', '', '', '', '', '', '', '', 0, '', 'he', '[]', 't', '[]', '{}', '')
            """,
            (cid,),
        )
    n = backfill_storage_paths(db)
    assert n >= 1
    assert get_call_storage_path(cid, path=db) == str(folder.resolve())


def test_cannot_delete_default_target(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    from server.storage import delete_target, list_targets

    default = next(t for t in list_targets(db) if t.get("is_default"))
    try:
        delete_target(default["id"], path=db)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_archive_stays_local_when_nas_offline(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    cid = "call-offline"
    src = catalog_dir(cid)
    (src / "mixed.wav").write_bytes(b"RIFF....")
    save_segments(cid, [{"speaker": "agent", "text": "היי", "t0": 0, "t1": 0.2}])
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO calls(
              id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at, speakers_json, audio_json, storage_path
            ) VALUES (?, 't', 't', '', '', '', '', '', '', 'היי', '', 0, '', 'he', '[]', 't', '[]', '{}', '')
            """,
            (cid,),
        )

    missing = tmp_path / "nas-offline"
    missing.mkdir()
    register_target(
        name="NAS-offline",
        kind="smb",
        mount_path=str(missing),
        make_default=True,
        path=db,
    )
    # Simulate NAS going offline after it was registered as default.
    missing.rmdir()
    assert get_default_root(db) == (tmp_path / "staging").resolve()
    out = archive_call_after_ready(cid, path=db)
    assert out.get("moved") is False
    assert out.get("reason") == "default_offline_keep_local"
    assert src.is_dir()
    assert (src / "mixed.wav").exists()


def test_remount_restores_default_root(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    missing = tmp_path / "nas-share"
    missing.mkdir()
    register_target(
        name="PBX_CALL",
        kind="smb",
        mount_path=str(missing),
        share_url="//15.12.0.13/PBX_CALL",
        make_default=True,
        path=db,
    )
    missing.rmdir()

    def fake_remount(target, path=None):
        missing.mkdir()
        return True

    monkeypatch.setattr("server.storage._remount_smb", fake_remount)
    monkeypatch.setattr("server.storage.REMOUNT_INTERVAL_S", 0)
    from server.storage import remount_default_if_needed

    assert remount_default_if_needed(db) is True
    assert get_default_root(db) == missing.resolve()


def test_migrate_all_reports_progress(tmp_path: Path, monkeypatch):
    db = _prep_db(tmp_path, monkeypatch)
    dest_root = tmp_path / "archive"
    dest_root.mkdir()
    ids = ["call-a", "call-b"]
    for cid in ids:
        src = catalog_dir(cid)
        (src / "mixed.wav").write_bytes(b"RIFF")
        save_segments(cid, [{"speaker": "agent", "text": "שלום", "t0": 0, "t1": 1}])
        with connect(db) as conn:
            conn.execute(
                """
                INSERT INTO calls(
                  id, started_at, ended_at, extension, source_phone, channel, uniqueid,
                  share_uuid, subject, transcript, summary, vibe_score, vibe_label,
                  language, tags, created_at, speakers_json, audio_json, storage_path
                ) VALUES (?, 't', 't', '', '', '', '', '', '', '', '', 0, '', 'he', '[]', 't', '[]', '{}', '')
                """,
                (cid,),
            )

    from server.storage import migrate_all, migrate_progress

    result = migrate_all(dest_root, path=db)
    assert result["running"] is False
    assert result["done"] == 2
    assert result["failed"] == 0
    assert result["total"] == 2
    assert result["percent"] == 100
    assert migrate_progress()["percent"] == 100
    for cid in ids:
        assert (dest_root / cid).is_dir()
        assert not (tmp_path / "staging" / cid).exists()


def test_migrate_refuses_local_staging(tmp_path: Path, monkeypatch):
    _prep_db(tmp_path, monkeypatch)
    from server.storage import prepare_migrate_dest

    try:
        prepare_migrate_dest(tmp_path / "staging")
        raise AssertionError("staging destination should be rejected")
    except ValueError as exc:
        assert "מרוחק" in str(exc)
