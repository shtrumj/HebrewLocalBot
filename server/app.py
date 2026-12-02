"""FastAPI app: static UI + WebSocket streaming transcription."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server.assistant import generate_reply, reply_meter, resolve_llm_config
from server.config import DEFAULT_LANGUAGE, MIN_RMS, MODEL, load_credentials
from server.history import list_turns, save_turn, update_turn
from server.performance import PerformanceMeter
from server.streaming import StreamingSession, TranscriptUpdate, warmup_model
from server.blue_tts import blue_available, get_blue_client, list_blue_voices
from server.tts import default_voice_for_language, resolve_engine, synthesize_speech

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"

meter = PerformanceMeter()
executor = ThreadPoolExecutor(max_workers=1)
reply_executor = ThreadPoolExecutor(max_workers=2)

app = FastAPI(title="WhisperASR Streaming", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
async def on_startup() -> None:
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


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    creds = load_credentials()
    return {
        "status": "ok",
        "model": creds.get("model", MODEL),
        "language": creds.get("language", DEFAULT_LANGUAGE),
    }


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
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    creds = load_credentials()
    uvicorn.run(
        "server.app:app",
        host=creds["host"],
        port=creds["port"],
        reload=False,
    )


if __name__ == "__main__":
    main()
