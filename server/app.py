"""FastAPI app: static UI + WebSocket streaming transcription."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from server.assistant import generate_reply, reply_meter, resolve_llm_config
from server.asterisk_ami import CallSummaryService
from server.call_summary import list_summaries, process_recording, summarize_transcript
from server.config import (
    DEFAULT_LANGUAGE,
    MIN_RMS,
    MODEL,
    load_asterisk_config,
    load_credentials,
    load_dotenv,
)
from server.crm import (
    create_customer,
    dashboard_stats,
    get_call,
    list_customers,
    list_insights,
    list_problems,
    search_calls,
    update_customer,
)
from server.lexicon_store import (
    add_term,
    delete_term,
    ensure_lexicon_table,
    list_terms,
    update_term,
)
from server.corrections import (
    apply_correction,
    correction_stats,
    ensure_corrections_table,
    latest_train_job,
    list_corrections,
    update_train_job,
)
from server.db import ensure_db
from server.live_calls import live_hub
from server.voice_catalog import audio_path, list_catalog_calls, load_manifest, load_segments
from server.history import list_turns, save_turn, update_turn
from server.performance import PerformanceMeter
from server.settings_store import get_all_settings, seed_settings, settings_meta, update_settings
from server.streaming import StreamingSession, TranscriptUpdate, warmup_model
from server.blue_tts import blue_available, get_blue_client, list_blue_voices
from server.tts import default_voice_for_language, resolve_engine, synthesize_speech

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"

load_dotenv()

meter = PerformanceMeter()
executor = ThreadPoolExecutor(max_workers=1)
reply_executor = ThreadPoolExecutor(max_workers=2)
call_summary_service = CallSummaryService()

app = FastAPI(title="LineNote", version="0.1.0")


def _auth_is_public(path: str) -> bool:
    """Only login plumbing, static assets, and anonymous share links stay open."""
    if path in {
        "/login",
        "/favicon.ico",
        "/api/auth/login",
        "/api/auth/logout",
        "/api/auth/me",
        "/api/system-status",
    }:
        return True
    if path.startswith("/static/"):
        return True
    # Public share pages: /calls/<uuid> and their API/audio.
    if path.startswith("/calls/"):
        return True
    if path.startswith("/api/calls/share/"):
        return True
    if path == "/api/tika/bot":
        return True
    return False


def _loopback_canonical_redirect(request: Request) -> RedirectResponse | None:
    """Keep cookies on one host: localhost and 127.0.0.1 do not share cookies."""
    if request.method.upper() not in {"GET", "HEAD"}:
        return None
    path = request.url.path
    if path.startswith("/api/") or path.startswith("/ws/") or path.startswith("/static/"):
        return None
    host = (request.headers.get("host") or "").strip()
    if not host:
        return None
    hostname, _, port = host.partition(":")
    if hostname.lower() != "localhost":
        return None
    target = f"127.0.0.1:{port}" if port else "127.0.0.1"
    return RedirectResponse(
        url=str(request.url.replace(netloc=target)),
        status_code=307,
    )


def _auth_needs_admin(path: str, method: str) -> bool:
    m = method.upper()
    if path.startswith("/api/admin/users"):
        return True
    if path.startswith("/api/admin/extensions") and m != "GET":
        return True
    if path == "/api/admin/settings" and m != "GET":
        return True
    if path == "/api/admin/settings" and m == "GET":
        # Secrets live here — admins only.
        return True
    if path.startswith("/api/admin/customers") and m in {"POST", "PATCH", "PUT", "DELETE"}:
        return True
    if path.startswith("/api/admin/lexicon") and m in {"POST", "PATCH", "PUT", "DELETE"}:
        return True
    if path.startswith("/api/admin/asr") and m != "GET":
        return True
    if path.startswith("/api/admin/storage") and m != "GET":
        return True
    if path.startswith("/api/admin/calls") and m != "GET":
        return True
    if path == "/api/admin/call-intake" and m != "GET":
        return True
    if path.startswith("/api/admin/server"):
        return True
    if m == "POST" and path.startswith("/api/calls/"):
        # retranscribe / corrections / context / eleven / deltas / summarize
        return True
    return False


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        method = request.method.upper()
        loopback = _loopback_canonical_redirect(request)
        if loopback is not None:
            return loopback
        if method == "OPTIONS" or _auth_is_public(path):
            return await call_next(request)

        from server.auth import (
            COOKIE_NAME,
            ROLE_ADMIN,
            request_user,
            role_at_least,
            set_session_cookie,
        )

        token = request.cookies.get(COOKIE_NAME) or ""
        user = request_user(request)
        if not user:
            if path.startswith("/api/") or path.startswith("/ws/"):
                return JSONResponse({"detail": "login required"}, status_code=401)
            nxt = path if path.startswith("/") else "/admin"
            return RedirectResponse(url=f"/login?next={nxt}", status_code=302)

        request.state.user = user
        if _auth_needs_admin(path, method) and not role_at_least(
            str(user.get("role") or ""), ROLE_ADMIN
        ):
            return JSONResponse({"detail": "forbidden"}, status_code=403)
        response = await call_next(request)
        # Slide browser cookie max-age whenever the session is still valid.
        if token:
            set_session_cookie(response, token)
        return response


async def _websocket_require_login(websocket: WebSocket) -> bool:
    """WebSockets skip HTTP middleware — enforce the same cookie session here."""
    from server.auth import COOKIE_NAME, session_user

    token = websocket.cookies.get(COOKIE_NAME) or ""
    user = session_user(token)
    if not user:
        return False
    websocket.state.user = user
    return True


app.add_middleware(AuthMiddleware)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
async def on_startup() -> None:
    ensure_db()
    from server.auth import ensure_auth_tables, purge_expired_sessions, seed_admin_from_env

    ensure_auth_tables()
    purge_expired_sessions()
    seed_admin_from_env()
    ensure_lexicon_table()
    ensure_corrections_table()
    seed_settings()
    try:
        from server.extension_aliases import (
            ensure_extension_alias_table,
            repair_extension_customer_links,
        )

        ensure_extension_alias_table()
        stats = repair_extension_customer_links()
        logger.info(
            "extension customer repair contacts=%s relinked=%s cleared=%s",
            stats.get("contacts_removed"),
            stats.get("relinked"),
            stats.get("cleared"),
        )
    except Exception:
        logger.exception("extension customer repair failed")
    try:
        from server.share_ids import backfill_share_uuids

        stats = backfill_share_uuids()
        logger.info(
            "share uuid backfill scanned=%s db=%s catalog=%s",
            stats.get("scanned"),
            stats.get("db_updated"),
            stats.get("catalog_updated"),
        )
    except Exception:
        logger.exception("share uuid backfill failed")
    try:
        from server.storage import backfill_storage_paths, ensure_storage_tables, start_storage_watch

        ensure_storage_tables()
        filled = backfill_storage_paths()
        logger.info("storage path backfill updated=%s", filled)
        start_storage_watch()
    except Exception:
        logger.exception("storage path backfill failed")
    await call_summary_service.start()
    from server.tika_bot import bot_bridge

    bot_bridge.start()
    if os.getenv("WHISPER_SKIP_WARMUP") == "1":
        logger.info("skipping model warmup")
        return
    creds = load_credentials()
    loop = asyncio.get_running_loop()
    logger.info("warming up whisper model…")
    await loop.run_in_executor(
        executor,
        warmup_model,
        creds.get("model", MODEL),
        creds.get("language", DEFAULT_LANGUAGE),
    )
    if blue_available() and resolve_engine() in {"blue", "bluev3", "bluetts", "auto"}:
        logger.info("warming up BlueTTS V3…")
        await loop.run_in_executor(reply_executor, get_blue_client().start)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    from server.tika_bot import bot_bridge

    await bot_bridge.stop()
    await call_summary_service.stop()


@app.post("/api/tika/bot")
async def tika_bot_inbound(request: Request) -> dict:
    """Tika → bot commands (ticket.opened) when the WebSocket is not mounted.

    Tika sends this only if HEBREW_PBX_BOT_WEBHOOK_URL points here.
    The contacts key must arrive in X-API-Key.
    """
    from server.tika_bot import bot_bridge
    from server.tika_contacts import contacts_api_key

    expected = contacts_api_key()
    sent = (request.headers.get("x-api-key") or "").strip()
    if not expected or sent != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        message = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Expected JSON") from exc
    if not isinstance(message, dict):
        raise HTTPException(status_code=400, detail="Expected an object")
    bot_bridge.handle_message(message)
    return {"ok": True, "type": str(message.get("type") or "")}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon() -> FileResponse:
    path = STATIC_DIR / "favicon.ico"
    if not path.exists():
        path = STATIC_DIR / "favicon-32.png"
    return FileResponse(path, media_type="image/x-icon")


@app.get("/admin")
async def admin() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "admin.html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/login")
async def login_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "login.html")


class LoginRequest(BaseModel):
    username: str = ""
    password: str = ""


@app.post("/api/auth/login")
async def auth_login(body: LoginRequest, response: Response) -> dict:
    from server.auth import login as do_login, set_session_cookie

    try:
        user, token = do_login(body.username, body.password)
    except ValueError:
        raise HTTPException(status_code=401, detail="שם משתמש או סיסמה שגויים")
    set_session_cookie(response, token)
    return {"ok": True, "user": user}


@app.post("/api/auth/logout")
async def auth_logout(request: Request, response: Response) -> dict:
    from server.auth import COOKIE_NAME, clear_session_cookie, delete_session

    token = request.cookies.get(COOKIE_NAME) or ""
    delete_session(token)
    clear_session_cookie(response)
    return {"ok": True}


@app.get("/api/auth/me")
async def auth_me(request: Request, response: Response) -> dict:
    from server.auth import public_user, renew_session_cookie, request_user

    user = request_user(request)
    if not user:
        return {"authenticated": False, "user": None}
    renew_session_cookie(response, request)
    return {"authenticated": True, "user": public_user(user)}


@app.post("/api/auth/refresh")
async def auth_refresh(request: Request, response: Response) -> dict:
    """Explicit keep-alive: slide DB expiry and rewrite cookie max-age."""
    from server.auth import public_user, renew_session_cookie, request_user

    user = request_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="login required")
    renew_session_cookie(response, request)
    return {"authenticated": True, "user": public_user(user)}


class UserCreateRequest(BaseModel):
    username: str = ""
    password: str = ""
    role: str = "read"


class UserUpdateRequest(BaseModel):
    role: Optional[str] = None
    password: Optional[str] = None
    is_active: Optional[bool] = None


class ExtensionAliasRequest(BaseModel):
    extension: str = ""
    display_name: str = ""


@app.get("/api/admin/extensions")
async def admin_extensions_list() -> dict:
    from server.extension_aliases import list_aliases

    rows = list_aliases()
    return {"count": len(rows), "items": rows}


@app.put("/api/admin/extensions")
async def admin_extensions_upsert(body: ExtensionAliasRequest) -> dict:
    from server.extension_aliases import upsert_alias

    try:
        row = upsert_alias(body.extension, body.display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "item": row}


@app.delete("/api/admin/extensions/{extension}")
async def admin_extensions_delete(extension: str) -> dict:
    from server.extension_aliases import delete_alias

    ok = delete_alias(extension)
    if not ok:
        raise HTTPException(status_code=404, detail="extension not found")
    return {"ok": True}


class StorageTargetRequest(BaseModel):
    name: str = ""
    kind: str = "volume"
    mount_path: str = ""
    share_url: str = ""
    make_default: bool = False


class StorageDefaultRequest(BaseModel):
    target_id: str = ""


class StorageMountSmbRequest(BaseModel):
    host: str = ""
    share: str = ""
    username: str = ""
    password: str = ""
    mount_name: str = ""
    make_default: bool = False


class StorageMountNfsRequest(BaseModel):
    server_path: str = ""
    mount_name: str = ""
    make_default: bool = False


class StorageMigrateRequest(BaseModel):
    target_id: str = ""


class SummarizeAllRequest(BaseModel):
    only_missing: bool = True


@app.get("/api/admin/storage")
async def admin_storage_overview() -> dict:
    from server.storage import storage_overview

    return storage_overview()


@app.post("/api/admin/storage/targets")
async def admin_storage_register(body: StorageTargetRequest) -> dict:
    from server.storage import register_target

    try:
        row = register_target(
            name=body.name,
            kind=body.kind,
            mount_path=body.mount_path,
            share_url=body.share_url,
            make_default=bool(body.make_default),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "item": row}


@app.post("/api/admin/storage/default")
async def admin_storage_set_default(body: StorageDefaultRequest) -> dict:
    from server.storage import set_default_target

    try:
        row = set_default_target(body.target_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "item": row}


@app.delete("/api/admin/storage/targets/{target_id}")
async def admin_storage_delete(target_id: str, unmount: bool = False) -> dict:
    from server.storage import delete_target

    try:
        ok = delete_target(target_id, unmount=unmount)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="target not found")
    return {"ok": True}


@app.post("/api/admin/storage/mount/smb")
async def admin_storage_mount_smb(body: StorageMountSmbRequest) -> dict:
    from server.storage import mount_smb, set_default_target

    try:
        row = mount_smb(
            host=body.host,
            share=body.share,
            username=body.username,
            password=body.password,
            mount_name=body.mount_name,
        )
        if body.make_default and row.get("id"):
            row = set_default_target(str(row["id"]))
    except (ValueError, RuntimeError, OSError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "item": row}


@app.post("/api/admin/storage/mount/nfs")
async def admin_storage_mount_nfs(body: StorageMountNfsRequest) -> dict:
    from server.storage import mount_nfs, set_default_target

    try:
        row = mount_nfs(server_path=body.server_path, mount_name=body.mount_name)
        if body.make_default and row.get("id"):
            row = set_default_target(str(row["id"]))
    except (ValueError, RuntimeError, OSError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "item": row}


@app.post("/api/admin/storage/migrate")
async def admin_storage_migrate(body: StorageMigrateRequest) -> dict:
    from server.storage import (
        get_default_root,
        list_targets,
        migrate_progress,
        start_migrate_all_async,
    )

    progress = migrate_progress()
    if progress.get("running"):
        raise HTTPException(status_code=409, detail="migration already running")
    dest = ""
    tid = (body.target_id or "").strip()
    if tid:
        match = next((t for t in list_targets() if t.get("id") == tid), None)
        if not match:
            raise HTTPException(status_code=404, detail="target not found")
        dest = str(match.get("mount_path") or "")
    else:
        dest = str(get_default_root())
    if not dest:
        raise HTTPException(status_code=400, detail="no destination")
    try:
        start_migrate_all_async(dest, target_id=tid)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "migrate": migrate_progress()}


@app.get("/api/admin/storage/migrate/progress")
async def admin_storage_migrate_progress() -> dict:
    from server.storage import migrate_progress

    return migrate_progress()


@app.get("/api/admin/users")
async def admin_users_list() -> dict:
    from server.auth import list_users

    rows = list_users()
    return {"count": len(rows), "items": rows}


@app.post("/api/admin/users")
async def admin_users_create(body: UserCreateRequest) -> dict:
    from server.auth import create_user

    try:
        user = create_user(body.username, body.password, body.role or "read")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "user": user}


@app.patch("/api/admin/users/{user_id}")
async def admin_users_update(user_id: str, body: UserUpdateRequest) -> dict:
    from server.auth import update_user

    try:
        user = update_user(
            user_id,
            role=body.role,
            password=body.password,
            is_active=body.is_active,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if user is None:
        raise HTTPException(status_code=404, detail="user not found")
    return {"ok": True, "user": user}


@app.get("/calls/{share_uuid}")
async def shared_call_page(share_uuid: str) -> FileResponse:
    from server.share_ids import get_call_id_by_share_uuid, is_valid_share_uuid

    if not is_valid_share_uuid(share_uuid) or get_call_id_by_share_uuid(share_uuid) is None:
        raise HTTPException(status_code=404, detail="call not found")
    return FileResponse(STATIC_DIR / "call-share.html")


@app.get("/api/calls/share/{share_uuid}")
async def shared_call_api(share_uuid: str) -> dict:
    from server.share_ids import get_call_id_by_share_uuid, is_valid_share_uuid, public_call_payload

    if not is_valid_share_uuid(share_uuid):
        raise HTTPException(status_code=404, detail="call not found")
    call_id = get_call_id_by_share_uuid(share_uuid)
    if not call_id:
        raise HTTPException(status_code=404, detail="call not found")
    payload = public_call_payload(call_id)
    if not payload:
        raise HTTPException(status_code=404, detail="call not found")
    return payload


@app.get("/api/calls/share/{share_uuid}/audio/{kind}")
async def shared_call_audio(share_uuid: str, kind: str) -> FileResponse:
    from server.share_ids import get_call_id_by_share_uuid, is_valid_share_uuid

    if not is_valid_share_uuid(share_uuid):
        raise HTTPException(status_code=404, detail="call not found")
    if kind not in {"mixed", "caller", "agent"}:
        raise HTTPException(status_code=400, detail="kind must be mixed|caller|agent")
    call_id = get_call_id_by_share_uuid(share_uuid)
    if not call_id:
        raise HTTPException(status_code=404, detail="call not found")
    path = audio_path(call_id, kind)
    if path is None:
        raise HTTPException(status_code=404, detail="audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{share_uuid}-{kind}.wav")


@app.get("/api/admin/settings")
async def admin_settings_get() -> dict:
    return {**get_all_settings(), "meta": settings_meta()}


class SettingsUpdateRequest(BaseModel):
    values: dict = Field(default_factory=dict)


@app.put("/api/admin/settings")
async def admin_settings_put(body: SettingsUpdateRequest) -> dict:
    return {**update_settings(body.values or {}), "meta": settings_meta()}


@app.get("/api/admin/dashboard")
async def admin_dashboard() -> dict:
    from server.settings_store import get_setting

    return {
        "stats": dashboard_stats(),
        "insights": list_insights(limit=10),
        "top_problems": list_problems(limit=10),
        "asterisk": call_summary_service.snapshot(),
        "display_timezone": get_setting("display_timezone", "Asia/Jerusalem"),
    }


@app.get("/api/admin/calls")
async def admin_calls(
    q: str = "",
    customer: str = "",
    phone: str = "",
    subject: str = "",
    extension: str = "",
    vibe: str = "",
    date_from: str = "",
    date_to: str = "",
    limit: int = 50,
) -> dict:
    rows = search_calls(
        q=q,
        customer=customer,
        phone=phone,
        subject=subject,
        extension=extension,
        vibe=vibe,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    from server.sentence_scores import call_quality_for_call

    for row in rows:
        row.update(call_quality_for_call(str(row.get("id") or row.get("call_id") or "")))
    return {"count": len(rows), "items": rows}


@app.get("/api/admin/call-intake")
async def admin_call_intake_status() -> dict:
    from server.call_intake import intake_status

    return intake_status()


class CallIntakeRequest(BaseModel):
    accept_new_calls: bool = True


@app.post("/api/admin/call-intake")
async def admin_call_intake_set(body: CallIntakeRequest) -> dict:
    from server.call_intake import set_accept_new_calls

    enabled = set_accept_new_calls(body.accept_new_calls)
    return {"ok": True, "accept_new_calls": enabled}


@app.get("/api/admin/calls/{call_id}")
async def admin_call_detail(call_id: str) -> dict:
    from server.share_ids import ensure_call_share_uuid

    from server.sentence_scores import (
        call_quality_scores,
        consistency_allows_tika,
        schedule_sentence_scores,
    )
    from server.voice_catalog import ensure_split_segments

    def _segments() -> tuple[list[dict], bool]:
        # Missing scores are computed in the background; the call opens now.
        found = ensure_split_segments(call_id)
        return found, schedule_sentence_scores(call_id, found)

    row = get_call(call_id)
    if row is None:
        segs, scores_pending = await asyncio.to_thread(_segments)
        man = load_manifest(call_id)
        if not segs and not man:
            raise HTTPException(status_code=404, detail="call not found")
        text = man.get("text") or " ".join(
            s.get("text", "") for s in segs if s.get("final", True)
        )
        from server.speaker_names import known_names_for_phone, speaker_names

        from server.config import share_url

        share_uuid = ensure_call_share_uuid(call_id)
        from server.asr_score import call_correction_benchmark

        return {
            "call_id": call_id,
            "id": call_id,
            "share_uuid": share_uuid,
            "share_path": f"/calls/{share_uuid}" if share_uuid else "",
            "share_url": share_url(share_uuid),
            "segments": segs,
            "scores_pending": scores_pending,
            "speaker_names": speaker_names(
                segs, known_names_for_phone(str(man.get("caller") or ""))
            ),
            "audio": man.get("audio") or {},
            "transcript": text,
            "text": text,
            "final_text": text,
            "speakers": man.get("speakers")
            or sorted(
                {str(s.get("speaker") or "") for s in segs if s.get("speaker")}
            ),
            "source_phone": man.get("caller") or "",
            "extension": man.get("connected_line") or "",
            "started_at": man.get("started_at") or "",
            "status": "ended",
            "train_eval": call_correction_benchmark(call_id),
            **call_quality_scores(segs),
            "tika_blocked": not consistency_allows_tika(
                call_quality_scores(segs).get("consistency")
            ),
        }
    # Prefer local catalog audio paths when CRM row is missing them.
    if not (row.get("audio") or {}):
        man = load_manifest(call_id)
        if man.get("audio"):
            row["audio"] = man["audio"]
    if not row.get("text"):
        row["text"] = row.get("transcript") or ""
        row["final_text"] = row["text"]
    from server.config import share_url

    if not row.get("share_uuid"):
        row["share_uuid"] = ensure_call_share_uuid(call_id)
        row["share_path"] = f"/calls/{row['share_uuid']}" if row["share_uuid"] else ""
    row["share_url"] = share_url(str(row.get("share_uuid") or ""))
    from server.asr_score import call_correction_benchmark

    row["train_eval"] = call_correction_benchmark(call_id)
    row["segments"], row["scores_pending"] = await asyncio.to_thread(_segments)
    from server.sentence_scores import call_quality_scores, consistency_allows_tika

    row.update(call_quality_scores(row["segments"]))
    row["tika_blocked"] = not consistency_allows_tika(row.get("consistency"))
    return row


class TrainEvalRequest(BaseModel):
    enabled: bool = True


@app.get("/api/admin/calls/{call_id}/scores")
async def admin_call_scores(call_id: str) -> dict:
    from server.sentence_scores import (
        call_quality_scores,
        consistency_allows_tika,
        sentence_scores_pending,
    )
    from server.voice_catalog import ensure_split_segments

    if sentence_scores_pending(call_id):
        return {"pending": True}
    segments = await asyncio.to_thread(ensure_split_segments, call_id)
    quality = call_quality_scores(segments)
    return {
        "pending": False,
        "segments": segments,
        **quality,
        "tika_blocked": not consistency_allows_tika(quality.get("consistency")),
    }


@app.get("/api/admin/calls/{call_id}/train-eval")
async def admin_call_train_eval(call_id: str) -> dict:
    from server.asr_score import call_correction_benchmark

    return call_correction_benchmark(call_id)


@app.post("/api/admin/calls/{call_id}/train-eval")
async def admin_call_train_eval_set(call_id: str, body: TrainEvalRequest) -> dict:
    from server.asr_score import call_correction_benchmark, set_eval_call

    set_eval_call(call_id, bool(body.enabled))
    return call_correction_benchmark(call_id)


@app.post("/api/admin/calls/{call_id}/gold")
async def admin_call_gold_set(call_id: str, body: TrainEvalRequest) -> dict:
    """Mark a manually checked call as a gold standard. Several calls can be marked."""
    from server.asr_score import GoldCallBlocked, call_correction_benchmark, set_gold_call

    try:
        set_gold_call(call_id, bool(body.enabled))
    except GoldCallBlocked as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return call_correction_benchmark(call_id)


@app.get("/api/admin/customers")
async def admin_customers(q: str = "", limit: int = 100) -> dict:
    rows = list_customers(q=q, limit=limit)
    return {"count": len(rows), "items": rows}


class CustomerUpsertRequest(BaseModel):
    name: str = ""
    company: str = ""
    phone: str = ""
    notes: str = ""


class CustomerUpdateRequest(BaseModel):
    name: Optional[str] = None
    company: Optional[str] = None
    phone: Optional[str] = None
    notes: Optional[str] = None


@app.post("/api/admin/customers")
async def admin_customers_create(body: CustomerUpsertRequest) -> dict:
    if not (body.name or "").strip() and not (body.phone or "").strip():
        raise HTTPException(status_code=400, detail="name or phone required")
    return create_customer(
        name=body.name or "",
        company=body.company or "",
        phone=body.phone or "",
        notes=body.notes or "",
    )


@app.patch("/api/admin/customers/{customer_id}")
async def admin_customers_update(customer_id: str, body: CustomerUpdateRequest) -> dict:
    row = update_customer(
        customer_id,
        name=body.name,
        company=body.company,
        phone=body.phone,
        notes=body.notes,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="customer not found")
    return row


class LexiconTermRequest(BaseModel):
    term: str
    kind: str = "term"
    notes: str = ""


class LexiconTermUpdateRequest(BaseModel):
    term: Optional[str] = None
    kind: Optional[str] = None
    notes: Optional[str] = None
    active: Optional[bool] = None


@app.get("/api/admin/lexicon")
async def admin_lexicon(q: str = "", all: bool = False) -> dict:
    rows = list_terms(q=q, active_only=not all, limit=500, include_auto=False)
    return {"count": len(rows), "items": rows}


@app.post("/api/admin/lexicon")
async def admin_lexicon_add(body: LexiconTermRequest) -> dict:
    try:
        return add_term(body.term, kind=body.kind, notes=body.notes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/admin/lexicon/{term_id}")
async def admin_lexicon_update(term_id: str, body: LexiconTermUpdateRequest) -> dict:
    try:
        row = update_term(
            term_id,
            term=body.term,
            kind=body.kind,
            notes=body.notes,
            active=body.active,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if row is None:
        raise HTTPException(status_code=404, detail="term not found")
    return row


@app.delete("/api/admin/lexicon/{term_id}")
async def admin_lexicon_delete(term_id: str) -> dict:
    ok = delete_term(term_id)
    if not ok:
        raise HTTPException(status_code=404, detail="term not found")
    return {"ok": True, "id": term_id}


class CorrectionRequest(BaseModel):
    text: str = ""
    speaker: str = "agent"
    t0: float = 0.0
    t1: float = 0.0
    segment_index: Optional[int] = None
    confirm_terms: Optional[list[str]] = None
    silence: bool = False
    from_speaker: Optional[str] = None


class SpeakerReassignRequest(BaseModel):
    t0: float = 0.0
    t1: float = 0.0
    from_speaker: str = "caller"
    speaker: str = "agent"


@app.post("/api/calls/{call_id}/speaker")
async def call_reassign_speaker(call_id: str, body: SpeakerReassignRequest) -> dict:
    from server.corrections import reassign_turn_speaker

    try:
        return await asyncio.to_thread(
            reassign_turn_speaker,
            call_id,
            t0=body.t0,
            t1=body.t1,
            from_speaker=body.from_speaker,
            speaker=body.speaker,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("speaker reassignment failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/calls/{call_id}/corrections")
async def call_correction(call_id: str, body: CorrectionRequest) -> dict:
    try:
        return await asyncio.to_thread(
            apply_correction,
            call_id,
            text=body.text,
            speaker=body.speaker,
            t0=body.t0,
            t1=body.t1,
            segment_index=body.segment_index,
            confirm_terms=body.confirm_terms,
            silence=body.silence,
            from_speaker=body.from_speaker,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("correction failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/admin/corrections")
async def admin_corrections(
    call_id: str = "",
    limit: int = 200,
    include_approved: bool = False,
) -> dict:
    rows = list_corrections(
        call_id=call_id, limit=limit, include_approved=include_approved
    )
    stats = correction_stats()
    return {"count": len(rows), "items": rows, "stats": stats}


class CorrectionEditRequest(BaseModel):
    text: str = ""
    approve: bool = False
    silence: bool = False


@app.patch("/api/admin/corrections/{correction_id}")
async def admin_correction_edit(correction_id: str, body: CorrectionEditRequest) -> dict:
    from server.corrections import update_correction_text

    try:
        item = await asyncio.to_thread(
            update_correction_text,
            correction_id,
            body.text,
            approve=body.approve,
            silence=body.silence,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="correction not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"correction": item, "stats": correction_stats()}


@app.get("/api/admin/asr/train")
async def admin_asr_train_status() -> dict:
    from server.asr_score import load_score_report, score_busy, training_history
    from server.asr_train.inference import active_adapter_path
    from server.asr_train.train import training_busy

    job = latest_train_job()
    busy = training_busy()
    progress_snapshot = __import__(
        "server.asr_train.progress", fromlist=["train_progress_snapshot"]
    ).train_progress_snapshot()
    if job and job.get("status") in {"running", "queued"} and not busy:
        job = update_train_job(
            job["id"],
            status="error",
            progress="האימון נעצר",
            error="האימון נקטע לפני שסיים.",
        ) or job
    return {
        "stats": correction_stats(),
        "job": job,
        "busy": busy,
        "active_adapter": active_adapter_path(),
        "score": load_score_report(),
        "score_busy": score_busy(),
        "history": training_history(),
        "eval_calls": __import__("server.asr_score", fromlist=["load_eval_calls"]).load_eval_calls(),
        "gold_calls": __import__("server.asr_score", fromlist=["load_gold_calls"]).load_gold_calls(),
        "progress": progress_snapshot,
        "run_summary": __import__(
            "server.asr_train.train", fromlist=["latest_run_summary"]
        ).latest_run_summary(str((job or {}).get("adapter_path") or "")),
        "loss_series": __import__(
            "server.asr_train.progress", fromlist=["loss_series"]
        ).loss_series(progress_snapshot),
        "loss_runs": __import__(
            "server.asr_train.progress", fromlist=["list_train_runs"]
        ).list_train_runs(),
    }


@app.get("/api/admin/asr/candidates")
async def admin_asr_candidates() -> dict:
    from server.asr_candidates import training_candidates

    return await asyncio.to_thread(training_candidates)


@app.get("/api/admin/asr/review-wizard")
async def admin_asr_review_wizard() -> dict:
    from server.asr_review import build_review_queue

    return await asyncio.to_thread(build_review_queue)


class ReviewDecisionRequest(BaseModel):
    status: str = "checked"


@app.post("/api/admin/asr/review-wizard/{correction_id}")
async def admin_asr_review_decision(correction_id: str, body: ReviewDecisionRequest) -> dict:
    from server.asr_review import save_review_decision

    try:
        save_review_decision(correction_id, body.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "id": correction_id, "status": body.status}


@app.post("/api/admin/asr/score")
async def admin_asr_score_start() -> dict:
    from server.asr_score import start_score_job

    try:
        return start_score_job()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/admin/asr/train")
async def admin_asr_train_start() -> dict:
    from server.asr_train.train import start_train_job

    try:
        return start_train_job()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("ASR train failed to start")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/admin/server/restart")
async def admin_server_restart_status() -> dict:
    from server.server_restart import restart_status

    return await asyncio.to_thread(restart_status)


@app.post("/api/admin/server/restart")
async def admin_server_restart() -> dict:
    from server.server_restart import RestartRejected, begin_restart, commit_restart_exit

    try:
        proc = await asyncio.to_thread(begin_restart)
    except RestartRejected as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    def _commit_later() -> None:
        asyncio.get_running_loop().create_task(asyncio.to_thread(commit_restart_exit, proc))

    asyncio.get_running_loop().call_later(0.45, _commit_later)
    return {"ok": True, "restarting": True, "pid": os.getpid()}


@app.post("/api/admin/asr/adapter/clear")
async def admin_asr_adapter_clear() -> dict:
    from server.asr_train.inference import clear_active_adapter

    clear_active_adapter()
    return {"ok": True, "active_adapter": ""}


@app.post("/api/calls/{call_id}/compare-elevenlabs")
async def call_compare_elevenlabs(call_id: str, force: bool = False) -> dict:
    """Diff local transcript vs ElevenLabs Scribe v3 for gold review."""
    from server.asr_diff import find_deltas

    try:
        return await asyncio.to_thread(find_deltas, call_id, force_scribe=force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("elevenlabs compare failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/calls/{call_id}/delta-audio")
async def call_delta_audio(
    call_id: str, t0: float = 0.0, t1: float = 1.0
) -> FileResponse:
    from server.asr_diff import cut_listen_clip

    try:
        path = await asyncio.to_thread(cut_listen_clip, call_id, t0, t1)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="audio/wav", filename=f"{call_id}-delta.wav")


class DeltaResolveRequest(BaseModel):
    choice: str
    ours: str = ""
    theirs: str = ""
    t0: float = 0.0
    t1: float = 0.0
    speaker: str = "agent"
    custom_text: str = ""


@app.post("/api/calls/{call_id}/deltas/resolve")
async def call_delta_resolve(call_id: str, body: DeltaResolveRequest) -> dict:
    from server.asr_diff import resolve_delta

    try:
        return await asyncio.to_thread(
            resolve_delta,
            call_id,
            choice=body.choice,
            ours=body.ours,
            theirs=body.theirs,
            t0=body.t0,
            t1=body.t1,
            speaker=body.speaker,
            custom_text=body.custom_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("delta resolve failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/admin/corrections/{correction_id}/audio")
async def admin_correction_audio(correction_id: str) -> FileResponse:
    rows = list_corrections(limit=5000)
    match = next((r for r in rows if r.get("id") == correction_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail="correction not found")
    clip = Path(match.get("clip_path") or "")
    if not clip.is_absolute():
        clip = ROOT / clip
    if not clip.exists():
        raise HTTPException(status_code=404, detail="clip not found")
    return FileResponse(clip, media_type="audio/wav", filename=f"{correction_id}.wav")


@app.get("/api/admin/problems")
async def admin_problems(limit: int = 50) -> dict:
    rows = list_problems(limit=limit)
    return {"count": len(rows), "items": rows}


@app.get("/api/system-status")
async def system_status() -> dict:
    """Lamp state for every screen: up, accepting new calls, and connected to the PBX."""
    from server.call_intake import accept_new_calls

    pbx = call_summary_service.snapshot()
    accepting = accept_new_calls()
    pbx_enabled = bool(pbx.get("enabled"))
    processing = (not pbx_enabled) or bool(pbx.get("connected"))
    return {
        "up": True,
        "accept_new_calls": accepting,
        "processing": processing,
        "ready": accepting and processing,
    }


@app.get("/api/health")
async def health() -> dict:
    creds = load_credentials()
    pbx = call_summary_service.snapshot()
    return {
        "status": "ok",
        "model": creds.get("model", MODEL),
        "language": creds.get("language", DEFAULT_LANGUAGE),
        "asterisk": {
            "enabled": pbx["enabled"],
            "host": pbx["host"],
            "connected": pbx["connected"],
            "live_stream": pbx.get("live_stream", False),
            "live_calls": pbx.get("live_calls", 0),
        },
    }


@app.get("/api/asterisk/status")
async def asterisk_status() -> dict:
    cfg = load_asterisk_config()
    snap = call_summary_service.snapshot()
    return {
        **snap,
        "ami_user": cfg.get("ami_user"),
        "ssh_enabled": cfg.get("ssh_enabled"),
        "auto_summarize": cfg.get("auto_summarize"),
    }


@app.get("/api/calls/summaries")
async def call_summaries(limit: int = 50) -> dict:
    rows = list_summaries(limit=max(1, min(limit, 200)))
    return {"count": len(rows), "items": rows}


@app.get("/api/calls/live")
async def live_calls() -> dict:
    calls = live_hub.list_calls()
    return {"count": len(calls), "items": calls}


@app.get("/api/calls/live/{call_id}")
async def live_call_detail(call_id: str) -> dict:
    live = live_hub.get_call(call_id)
    if live is not None:
        return live
    stored = get_call(call_id)
    if stored is None:
        # Fallback to voice catalog only.
        from server.voice_catalog import ensure_split_segments

        segs = ensure_split_segments(call_id)
        man = load_manifest(call_id)
        if not segs and not man:
            raise HTTPException(status_code=404, detail="call not found")
        text = man.get("text") or " ".join(
            s.get("text", "") for s in segs if s.get("final", True)
        )
        from server.sentence_scores import call_quality_scores, consistency_allows_tika

        quality = call_quality_scores(segs)
        return {
            "call_id": call_id,
            "segments": segs,
            "audio": man.get("audio") or {},
            "manifest": man,
            "text": text,
            "final_text": text,
            "speakers": man.get("speakers")
            or sorted(
                {
                    str(s.get("speaker") or "")
                    for s in segs
                    if s.get("speaker")
                }
            ),
            "caller": man.get("caller") or "",
            "connected_line": man.get("connected_line") or "",
            "started_at": man.get("started_at") or "",
            "status": "ended",
            **quality,
            "tika_blocked": not consistency_allows_tika(quality.get("consistency")),
        }
    if not (stored.get("audio") or {}):
        man = load_manifest(call_id)
        if man.get("audio"):
            stored["audio"] = man["audio"]
    if not stored.get("text"):
        stored["text"] = stored.get("transcript") or ""
        stored["final_text"] = stored["text"]
    if stored.get("status") in {None, "", "ended", "error"}:
        from server.voice_catalog import ensure_split_segments

        stored["segments"] = ensure_split_segments(call_id)
    from server.sentence_scores import call_quality_scores, consistency_allows_tika

    stored.update(call_quality_scores(stored.get("segments") or []))
    stored["tika_blocked"] = not consistency_allows_tika(stored.get("consistency"))
    return stored


@app.get("/api/calls/{call_id}/audio/{kind}")
async def call_audio(call_id: str, kind: str) -> FileResponse:
    if kind not in {"mixed", "caller", "agent"}:
        raise HTTPException(status_code=400, detail="kind must be mixed|caller|agent")
    path = audio_path(call_id, kind)
    if path is None:
        raise HTTPException(status_code=404, detail="audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{call_id}-{kind}.wav")


@app.get("/api/calls/{call_id}/retranscribe/progress")
async def call_retranscribe_progress(call_id: str) -> dict:
    from server.call_summary import get_retranscribe_progress

    return get_retranscribe_progress(call_id)


class ContactSaveRequest(BaseModel):
    name: str = ""
    company: str = ""
    phone: str = ""
    notes: str = ""
    customer: str = ""
    tika_customer_id: Optional[int] = None


@app.get("/api/calls/{call_id}/contact-suggestion")
async def call_contact_suggestion(call_id: str) -> dict:
    """Propose a contact from the call transcript, summary, and phone."""
    from server.contact_suggest import suggest_contact_for_call

    result = await asyncio.to_thread(suggest_contact_for_call, call_id)
    if result.get("reason") == "missing":
        raise HTTPException(status_code=404, detail="call not found")
    return result


@app.post("/api/calls/{call_id}/contact")
async def call_contact_save(call_id: str, body: ContactSaveRequest) -> dict:
    """Save the confirmed contact locally and ask Tika again by phone."""
    from server.contact_suggest import save_contact_for_call

    if not (body.name or "").strip() and not (body.phone or "").strip():
        raise HTTPException(status_code=400, detail="name or phone required")
    result = await asyncio.to_thread(
        save_contact_for_call,
        call_id,
        name=body.name or "",
        company=body.company or "",
        phone=body.phone or "",
        notes=body.notes or "",
        customer=body.customer or "",
        tika_customer_id=body.tika_customer_id,
    )
    if result.get("reason") == "missing":
        raise HTTPException(status_code=404, detail="call not found")
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=str(result.get("reason") or "save failed"))
    call = result.get("call") if isinstance(result.get("call"), dict) else {}
    if call:
        from server.sentence_scores import call_quality_for_call, consistency_allows_tika

        call.update(call_quality_for_call(call_id))
        call["tika_blocked"] = not consistency_allows_tika(call.get("consistency"))
        result["call"] = call
    return result


@app.post("/api/calls/{call_id}/tika-contact")
async def query_tika_contact(call_id: str) -> dict:
    """Re-query Tika for this call's phone and link the contact."""
    from server.crm import get_call
    from server.tika_contacts import query_call_contact

    result = await asyncio.to_thread(query_call_contact, call_id)
    reason = str(result.get("reason") or "")
    if reason == "missing":
        raise HTTPException(status_code=404, detail="call not found")
    if reason == "tika_failed":
        raise HTTPException(status_code=502, detail="שאילתת טיקה נכשלה")
    call = get_call(call_id) or {}
    return {**result, "call": call}


@app.post("/api/calls/{call_id}/retranscribe")
async def call_retranscribe(call_id: str) -> dict:
    """Re-run local Whisper+BERT/lexicon enhance on catalog audio."""
    from server.call_summary import retranscribe_call

    try:
        result = await asyncio.to_thread(retranscribe_call, call_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("retranscribe failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return result


@app.post("/api/calls/{call_id}/context-marks")
async def call_context_marks(call_id: str) -> dict:
    """Mark words that fit the whole call loosely. Does not rewrite the text."""
    from server.call_summary import mark_call_loose_context

    try:
        return await asyncio.to_thread(mark_call_loose_context, call_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("context marks failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class SentenceScoreRequest(BaseModel):
    text: str = ""
    speaker: str = "mixed"
    t0: float = 0.0
    t1: float = 0.0
    segment_index: Optional[int] = None


class SentenceElevenRequest(BaseModel):
    speaker: str = "mixed"
    t0: float = 0.0
    t1: float = 0.0
    force: bool = False


@app.post("/api/calls/{call_id}/sentence-elevenlabs")
async def call_sentence_elevenlabs(call_id: str, body: SentenceElevenRequest) -> dict:
    """Transcribe one sentence clip with ElevenLabs. Does not rewrite the transcript."""
    from server.elevenlabs_scribe import transcribe_sentence
    from server.voice_catalog import load_segments

    if not load_segments(call_id):
        raise HTTPException(status_code=404, detail="call not found")
    try:
        return await asyncio.to_thread(
            transcribe_sentence,
            call_id,
            speaker=body.speaker,
            t0=body.t0,
            t1=body.t1,
            force=body.force,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("sentence elevenlabs failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/calls/{call_id}/sentence-scores")
async def call_sentence_scores(call_id: str, body: SentenceScoreRequest) -> dict:
    """Score a draft sentence. Does not save a correction or rewrite text."""
    from server.sentence_scores import score_draft_sentence
    from server.voice_catalog import load_segments

    if not load_segments(call_id):
        raise HTTPException(status_code=404, detail="call not found")
    try:
        return await asyncio.to_thread(
            score_draft_sentence,
            call_id,
            text=body.text,
            speaker=body.speaker,
            t0=body.t0,
            t1=body.t1,
            segment_index=body.segment_index,
        )
    except Exception as exc:
        logger.exception("sentence scores failed for %s", call_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/voice-catalog")
async def voice_catalog(limit: int = 100) -> dict:
    rows = list_catalog_calls(limit=max(1, min(limit, 500)))
    return {"count": len(rows), "items": rows}


@app.websocket("/ws/live-calls")
async def ws_live_calls(websocket: WebSocket) -> None:
    if not await _websocket_require_login(websocket):
        # Reject before accept so unauthenticated clients don't look "connected".
        await websocket.close(code=4401)
        return
    await websocket.accept()
    await live_hub.subscribe(websocket)
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            # Keepalive / ignore client chatter; snapshots are pushed from hub.
            text = message.get("text")
            if text:
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if payload.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        live_hub.unsubscribe(websocket)


class CallSummarizeRequest(BaseModel):
    text: str = Field(default="", max_length=50_000)
    language: str = Field(default=DEFAULT_LANGUAGE, max_length=16)
    path: Optional[str] = Field(default=None, max_length=1024)


@app.post("/api/admin/calls/summarize-all")
async def admin_summarize_all_calls(body: SummarizeAllRequest) -> dict:
    """Batch-summarize CRM calls with Gemini 3.5 Flash-Lite (3 lines each)."""
    from server.call_summary import (
        start_summarize_all_async,
        summarize_all_progress,
    )

    progress = summarize_all_progress()
    if progress.get("running"):
        raise HTTPException(status_code=409, detail="summarize-all already running")
    start_summarize_all_async(only_missing=bool(body.only_missing))
    return {"ok": True, "summarize": summarize_all_progress()}


@app.get("/api/admin/calls/summarize-all/progress")
async def admin_summarize_all_progress() -> dict:
    from server.call_summary import summarize_all_progress

    return summarize_all_progress()


@app.post("/api/calls/{call_id}/summarize")
async def summarize_one_call(call_id: str, force: bool = False) -> dict:
    """Summarize one CRM call (Gemini 3.5 Flash-Lite, 3 lines)."""
    from server.call_summary import summarize_crm_call

    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            reply_executor,
            lambda: summarize_crm_call(call_id, force=force),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)[:300]) from exc
    return {"ok": True, **result}


@app.post("/api/calls/summarize")
async def summarize_call(body: CallSummarizeRequest) -> dict:
    language = body.language or DEFAULT_LANGUAGE
    loop = asyncio.get_running_loop()
    if body.path:
        audio_path = Path(body.path)
        if not audio_path.is_absolute():
            audio_path = ROOT / audio_path
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="recording not found")
        row = await loop.run_in_executor(
            reply_executor,
            lambda: process_recording(
                audio_path,
                language=language,
                metadata={"source": "api"},
            ),
        )
        return row
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="text or path required")
    result = await loop.run_in_executor(
        reply_executor,
        lambda: summarize_transcript(body.text, language=language),
    )
    return result


@app.get("/api/metrics")
async def metrics() -> dict:
    return {
        "transcription": meter.summary(),
        "reply": reply_meter.summary(),
    }


class ReplyRequest(BaseModel):
    text: str = Field(default="", max_length=4000)
    language: str = Field(default=DEFAULT_LANGUAGE, max_length=16)
    microphone: Optional[str] = Field(default=None, max_length=256)
    tts_voice: Optional[str] = Field(default=None, max_length=256)
    tts_lang: Optional[str] = Field(default=None, max_length=32)


class HistoryUpdateRequest(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    tts_voice: Optional[str] = Field(default=None, max_length=256)
    tts_lang: Optional[str] = Field(default=None, max_length=32)
    tts_spoken: Optional[bool] = None
    notes: Optional[str] = Field(default=None, max_length=1000)


class TtsRequest(BaseModel):
    text: str = Field(default="", max_length=4000)
    language: str = Field(default=DEFAULT_LANGUAGE, max_length=16)
    voice: Optional[str] = Field(default=None, max_length=128)


@app.post("/api/reply")
async def reply(body: ReplyRequest) -> dict:
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        reply_executor,
        generate_reply,
        body.text,
        body.language or DEFAULT_LANGUAGE,
    )
    saved = await loop.run_in_executor(
        reply_executor,
        save_turn,
        {
            "question": body.text,
            "answer": result.get("reply", ""),
            "language": result.get("language", body.language),
            "provider": result.get("provider"),
            "processing_ms": result.get("processing_ms"),
            "microphone": body.microphone,
            "tts_voice": body.tts_voice,
            "tts_lang": body.tts_lang,
        },
    )
    result["history_id"] = saved["id"]
    return result


@app.get("/api/history")
async def history(limit: int = 50) -> dict:
    rows = list_turns(limit=max(1, min(limit, 200)))
    return {"count": len(rows), "items": rows}


@app.post("/api/history/tts")
async def history_tts(body: HistoryUpdateRequest) -> dict:
    """Update a saved turn with the TTS voice that actually spoke."""
    updated = update_turn(
        body.id,
        {
            "tts_voice": body.tts_voice,
            "tts_lang": body.tts_lang,
            "tts_spoken": body.tts_spoken,
            "notes": body.notes,
        },
    )
    if updated is None:
        return {"ok": False, "error": "not_found"}
    return {"ok": True, "item": updated}


@app.post("/api/tts")
async def tts(body: TtsRequest) -> Response:
    language = body.language or DEFAULT_LANGUAGE
    voice = body.voice or default_voice_for_language(language)
    try:
        audio, mime, engine_voice = await synthesize_speech(
            body.text,
            language=language,
            voice=voice,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("tts failed")
        raise HTTPException(status_code=500, detail=f"tts failed: {exc}") from exc

    return Response(
        content=audio,
        media_type=mime,
        headers={
            "X-TTS-Voice": engine_voice,
            "X-TTS-Language": language,
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/assistant")
async def assistant_status() -> dict:
    cfg = resolve_llm_config()
    provider = cfg["provider"]
    if provider == "auto":
        if cfg["anthropic_api_key"]:
            provider = "anthropic"
        elif cfg["gemini_api_key"]:
            provider = "gemini"
        else:
            provider = "fallback"
    tts_engine = resolve_engine()
    return {
        "provider": provider,
        "voice_reply": bool(load_credentials().get("voice_reply", True)),
        "tts_engine": tts_engine,
        "blue_available": blue_available(),
        "blue_voices": list_blue_voices(),
        "local": {
            "asr": True,
            "llm": provider in {"fallback", "ollama"},
            "tts": tts_engine in {"macos", "local", "blue", "bluev3", "bluetts"},
        },
        "tts_voices": {
            "he": default_voice_for_language("he", tts_engine),
            "en": default_voice_for_language("en", tts_engine),
            "ar": default_voice_for_language("ar", tts_engine),
        },
    }


def _run_partial(session: StreamingSession) -> Optional[TranscriptUpdate]:
    if not session.ready_for_partial():
        return None
    return session.transcribe(is_final=False)


def _run_finalize(session: StreamingSession) -> Optional[TranscriptUpdate]:
    return session.finalize()


async def _send_update(websocket: WebSocket, update: TranscriptUpdate) -> None:
    await websocket.send_json(
        {
            "type": "final" if update.is_final else "partial",
            "text": update.text,
            "processing_ms": update.processing_ms,
            "audio_seconds": update.audio_seconds,
            "realtime_factor": update.realtime_factor,
            "rms": update.rms,
        }
    )


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket) -> None:
    await websocket.accept()
    if not await _websocket_require_login(websocket):
        return
    creds = load_credentials()
    language = creds.get("language", DEFAULT_LANGUAGE)
    model = creds.get("model", MODEL)

    session = StreamingSession(
        language=language,
        model=model,
        meter=meter,
        min_rms=MIN_RMS,
    )
    loop = asyncio.get_running_loop()
    partial_task: Optional[asyncio.Future] = None
    # Conversation mode disables mid-utterance partials so finalize isn't queued.
    enable_partials = False

    await websocket.send_json(
        {
            "type": "ready",
            "language": language,
            "model": model,
            "sample_rate": session.sample_rate,
            "partials": enable_partials,
        }
    )

    async def launch_partial() -> None:
        nonlocal partial_task
        if not enable_partials or session.busy or not session.ready_for_partial():
            return
        update = await loop.run_in_executor(executor, _run_partial, session)
        if update is not None:
            await _send_update(websocket, update)

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                rms = session.append_pcm16(message["bytes"])
                if session.buffered_seconds > 0 and int(session.buffered_seconds * 10) % 10 == 0:
                    logger.debug(
                        "buffer=%.2fs rms=%.5f pending=%d",
                        session.buffered_seconds,
                        rms,
                        session._samples_since_pass,
                    )
                if (
                    enable_partials
                    and session.ready_for_partial()
                    and (partial_task is None or partial_task.done())
                ):
                    partial_task = asyncio.create_task(launch_partial())
                continue

            text = message.get("text")
            if not text:
                continue

            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "invalid json"})
                continue

            msg_type = payload.get("type")
            if msg_type == "config":
                if "language" in payload and payload["language"]:
                    session.language = str(payload["language"])
                if "partials" in payload:
                    enable_partials = bool(payload["partials"])
                await websocket.send_json(
                    {
                        "type": "ready",
                        "language": session.language,
                        "model": session.model,
                        "sample_rate": session.sample_rate,
                        "partials": enable_partials,
                    }
                )
            elif msg_type == "stop":
                if partial_task is not None and not partial_task.done():
                    partial_task.cancel()
                    try:
                        await partial_task
                    except Exception:
                        pass
                update = await loop.run_in_executor(executor, _run_finalize, session)
                if update is not None:
                    await _send_update(websocket, update)
                else:
                    await websocket.send_json(
                        {
                            "type": "final",
                            "text": session.last_text,
                            "processing_ms": 0,
                            "audio_seconds": session.buffered_seconds,
                            "realtime_factor": 0,
                            "rms": session.last_rms,
                        }
                    )
                session.reset()
            elif msg_type == "reset":
                session.reset()
                await websocket.send_json({"type": "ready", "language": session.language})
            else:
                await websocket.send_json(
                    {"type": "error", "message": f"unknown message type: {msg_type}"}
                )
    except WebSocketDisconnect:
        logger.info("client disconnected")
    except Exception:
        logger.exception("websocket failed")
        try:
            await websocket.send_json({"type": "error", "message": "server error"})
        except Exception:
            pass
    finally:
        session.reset()


def main() -> None:
    import sys

    import uvicorn

    from server.server_restart import port_is_open

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    creds = load_credentials()
    host = str(creds["host"])
    port = int(creds["port"])
    if os.getenv("HLB_RESTART_WAIT") == "1":
        from server.server_restart import wait_for_listen_port

        if not wait_for_listen_port(host, port):
            logger.error("restart child gave up waiting for port %s", port)
            return
    elif port_is_open(host, port):
        logger.error(
            "port %s is already in use. HebrewLocalBot is probably already running. "
            "Stop that process before starting another.",
            port,
        )
        sys.exit(1)
    uvicorn.run(
        "server.app:app",
        host=creds["host"],
        port=creds["port"],
        reload=False,
    )


if __name__ == "__main__":
    main()
