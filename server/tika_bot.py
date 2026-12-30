"""Full-duplex bridge to Tika for a live support ticket.

Bot → Tika: hello, call.arrived, transcript.update / transcript.final, call.ended,
customers.search, contacts.list, contact.lookup, contact.create, contact.update.
Tika → bot: hello.ack, protocol.adjusted, ticket.opened, contact.created,
contact.updated (WebSocket or HEBREW_PBX_BOT_WEBHOOK_URL).

A new answered inbound call (outside → desk) opens a pending Tika ticket
(קריאה חדשה) and keeps תיאור הבעיה filled from the live transcript.
A desk dialing out (internal → external) does not open that pending card.
Its summary is posted with direction=outbound and attaches only when a
ticket for that number already exists.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional
from urllib.parse import urlparse

from server.tika_contacts import contacts_api_key, contacts_api_url, external_phone

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
CAPABILITIES = [
    "call.arrived",
    "transcript.update",
    "transcript.final",
    "call.ended",
    "protocol.adjust",
    "ticket.opened",
    "customers.search",
    "contacts.list",
    "contact.lookup",
    "contact.create",
    "contact.update",
    "contact.created",
    "contact.updated",
]
DEFAULT_SETTINGS = {
    "prefer_summary_for_issue": True,
    "transcript_push_interval_ms": 2000,
    "notify_browser": True,
    "auto_prefill_issue": True,
}


def tika_origin() -> str:
    parsed = urlparse(contacts_api_url())
    if not parsed.scheme or not parsed.netloc:
        return "https://tika.trot.co.il"
    return f"{parsed.scheme}://{parsed.netloc}"


def bot_events_url() -> str:
    override = (os.getenv("TIKA_BOT_EVENTS_URL") or "").strip()
    return override or f"{tika_origin()}/api/calls/bot/events"


def bot_hello_url() -> str:
    override = (os.getenv("TIKA_BOT_HELLO_URL") or "").strip()
    return override or f"{tika_origin()}/api/calls/bot/hello"


def bot_ws_url() -> str:
    override = (os.getenv("TIKA_BOT_WS_URL") or "").strip()
    if override:
        return override
    parsed = urlparse(tika_origin())
    scheme = "wss" if parsed.scheme == "https" else "ws"
    key = contacts_api_key()
    query = urllib.parse.urlencode({"api_key": key}) if key else ""
    base = f"{scheme}://{parsed.netloc}/api/calls/bot/ws"
    return f"{base}?{query}" if query else base


def _post(url: str, payload: dict[str, Any]) -> tuple[int, Optional[dict[str, Any]]]:
    key = contacts_api_key()
    if not key:
        return 0, None
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-Key": key,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            raw = response.read().decode("utf-8")
            code = int(getattr(response, "status", 200) or 200)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            pass
        logger.warning("tika bot HTTP %s %s %s", exc.code, url.split("?")[0], detail)
        return int(exc.code), None
    except Exception:
        logger.warning("tika bot post failed %s", url.split("?")[0])
        return 0, None
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return code, None
    return code, data if isinstance(data, dict) else None


class TikaBotBridge:
    def __init__(self) -> None:
        self.settings = dict(DEFAULT_SETTINGS)
        self.session_id = ""
        self._hello_ok = False
        self._arrived: set[str] = set()
        self._last_push: dict[str, float] = {}
        self._tickets: dict[str, dict[str, Any]] = {}
        self._ws_missing_logged = False
        self._stop = asyncio.Event()
        self._listener: Optional[asyncio.Task] = None

    def hello(self) -> Optional[dict[str, Any]]:
        if not contacts_api_key():
            return None
        payload = {
            "protocol_version": PROTOCOL_VERSION,
            "client": "HebrewPBXBOT",
            "capabilities": CAPABILITIES,
        }
        _code, data = _post(bot_hello_url(), payload)
        if not data:
            return None
        self._hello_ok = True
        self.session_id = str(data.get("session_id") or "")
        settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        for key, value in settings.items():
            if key in self.settings and value is not None:
                self.settings[key] = value
        return data

    def ensure_hello(self) -> bool:
        if self._hello_ok:
            return True
        return self.hello() is not None

    def post_event(self, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        if not self.ensure_hello():
            return None
        body = {"protocol_version": PROTOCOL_VERSION, **payload}
        code, data = _post(bot_events_url(), body)
        if data is None and code == 404:
            return {"_status": 404}
        return data

    def call_arrived(
        self,
        *,
        call_id: str,
        call_uuid: str,
        phone: str,
        started_at: str = "",
        direction: str = "inbound",
        caller_name: str = "",
    ) -> Optional[dict[str, Any]]:
        number = external_phone(phone)
        token = (call_uuid or "").strip()
        if not number or not token:
            return None
        slot = self._tickets.setdefault(token, {})
        slot["call_id"] = call_id
        slot["phone"] = number
        slot["started_at"] = started_at
        slot["caller_name"] = caller_name
        if token in self._arrived:
            return {"type": "call.arrived.ack", "call_uuid": token, "duplicate": True}
        data = self.post_event(
            {
                "type": "call.arrived",
                "call_uuid": token,
                "phone": number,
                "direction": direction or "inbound",
                "started_at": started_at,
                "caller_name": caller_name,
            }
        )
        if data is not None and data.get("_status") != 404:
            self._arrived.add(token)
            self._tickets.setdefault(token, {})["call_id"] = call_id
            logger.info(
                "tika call.arrived %s phone…%s pending=%s",
                token[:12],
                number[-4:],
                bool((data.get("pending") or {}).get("create_ticket_url")),
            )
        return data

    def transcript(
        self,
        *,
        call_uuid: str,
        transcript: str,
        summary: str = "",
        final: bool = False,
    ) -> Optional[dict[str, Any]]:
        token = (call_uuid or "").strip()
        text = (transcript or "").strip()
        if not token or token not in self._arrived or not text:
            return None
        now = time.monotonic()
        interval = max(500, int(self.settings.get("transcript_push_interval_ms") or 2000)) / 1000
        if not final and now - self._last_push.get(token, 0.0) < interval:
            return None
        self._last_push[token] = now
        kind = "transcript.final" if final else "transcript.update"
        body = {
            "type": kind,
            "call_uuid": token,
            "summary": (summary or "").strip(),
            "transcript": text[:200_000],
        }
        data = self.post_event(body)
        if isinstance(data, dict) and data.get("_status") == 404:
            self._arrived.discard(token)
            slot = self._tickets.get(token) or {}
            self.call_arrived(
                call_id=str(slot.get("call_id") or ""),
                call_uuid=token,
                phone=str(slot.get("phone") or ""),
                started_at=str(slot.get("started_at") or ""),
                caller_name=str(slot.get("caller_name") or ""),
            )
            if token not in self._arrived:
                return None
            data = self.post_event(body)
        return data

    def call_ended(self, *, call_uuid: str, transcript: str = "") -> Optional[dict[str, Any]]:
        token = (call_uuid or "").strip()
        if not token or token not in self._arrived:
            return None
        if (transcript or "").strip():
            self.transcript(call_uuid=token, transcript=transcript, final=True)
        data = self.post_event({"type": "call.ended", "call_uuid": token})
        self._arrived.discard(token)
        return data

    def handle_message(self, message: dict[str, Any]) -> None:
        kind = str(message.get("type") or "")
        if kind in {"hello.ack", "protocol.adjusted"}:
            settings = message.get("settings") if isinstance(message.get("settings"), dict) else {}
            for key, value in settings.items():
                if key in self.settings and value is not None:
                    self.settings[key] = value
            if message.get("session_id"):
                self.session_id = str(message.get("session_id"))
            return
        if kind in {"contact.created", "contact.updated"}:
            self._remember_contact(message)
            return
        if kind != "ticket.opened":
            return
        token = str(message.get("call_uuid") or "").strip()
        ticket_id = message.get("ticket_id")
        ticket_url = str(message.get("ticket_url") or "")
        slot = self._tickets.setdefault(token, {})
        slot["ticket_id"] = ticket_id
        slot["ticket_url"] = ticket_url
        call_id = str(slot.get("call_id") or "")
        logger.info("tika ticket.opened call=%s ticket=%s", token[:12], ticket_id)
        if not call_id:
            return
        try:
            from server.tika_contacts import store_call_tika

            store_call_tika(
                call_id,
                {
                    "ticket_id": ticket_id,
                    "ticket_url": ticket_url,
                    "call_uuid": token,
                    "linked": True,
                },
                merge=True,
            )
        except Exception:
            logger.debug("ticket.opened stored in memory only for %s", call_id, exc_info=True)

    def _remember_contact(self, message: dict[str, Any]) -> None:
        contact = message.get("contact") if isinstance(message.get("contact"), dict) else {}
        phone = external_phone(str(contact.get("phone") or ""))
        person = " ".join(
            part
            for part in (
                str(contact.get("first_name") or "").strip(),
                str(contact.get("last_name") or "").strip(),
            )
            if part
        )
        if not phone or not person:
            return
        try:
            from server.crm import save_phone_identity

            save_phone_identity(
                phone,
                {
                    "name": person,
                    "company": str(contact.get("customer_name") or "").strip(),
                    "email": str(contact.get("email") or "").strip(),
                },
            )
        except Exception:
            logger.debug("tika contact event was not stored", exc_info=True)

    def ticket_for(self, call_uuid: str) -> dict[str, Any]:
        return dict(self._tickets.get((call_uuid or "").strip()) or {})

    async def listen(self) -> None:
        if not contacts_api_key():
            return
        import websockets

        while not self._stop.is_set():
            try:
                async with websockets.connect(bot_ws_url(), open_timeout=12) as socket:
                    await socket.send(
                        json.dumps(
                            {
                                "protocol_version": PROTOCOL_VERSION,
                                "type": "hello",
                                "client": "HebrewPBXBOT",
                                "capabilities": CAPABILITIES,
                            }
                        )
                    )
                    logger.info("tika bot websocket connected")
                    async for raw in socket:
                        try:
                            message = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(message, dict):
                            self.handle_message(message)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = str(exc).split("\n", 1)[0][:180]
                missing = "404" in message
                if missing and not self._ws_missing_logged:
                    logger.warning(
                        "tika bot websocket is not mounted yet; live tickets stay on HTTP events"
                    )
                    self._ws_missing_logged = True
                elif not missing:
                    logger.warning("tika bot websocket dropped: %s", message)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=60 if missing else 15)
                except asyncio.TimeoutError:
                    continue

    def start(self) -> None:
        if self._listener and not self._listener.done():
            return
        self._stop = asyncio.Event()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._listener = loop.create_task(self.listen(), name="tika-bot-ws")

    async def stop(self) -> None:
        self._stop.set()
        if self._listener:
            self._listener.cancel()
            try:
                await self._listener
            except asyncio.CancelledError:
                pass
            self._listener = None


bot_bridge = TikaBotBridge()


def _share_uuid(call_id: str) -> str:
    try:
        from server.voice_catalog import load_manifest

        return str((load_manifest(call_id) or {}).get("share_uuid") or "").strip()
    except Exception:
        logger.debug("share uuid lookup failed for %s", call_id, exc_info=True)
        return ""


def notify_call_arrived(call: Any) -> None:
    """Open the pending Tika ticket for a live inbound call. Safe to call twice.

    A desk dialing out (internal → external) does not open קריאה חדשה.
    """
    if str(getattr(call, "direction", "") or "") == "outbound":
        logger.info(
            "tika call.arrived skipped for outbound %s",
            str(getattr(call, "call_id", "") or "")[:24],
        )
        return
    try:
        call_id = str(getattr(call, "call_id", "") or "")
        phone = external_phone(
            getattr(call, "caller", "") or "",
            getattr(call, "connected_line", "") or "",
        )
        bot_bridge.call_arrived(
            call_id=call_id,
            call_uuid=_share_uuid(call_id),
            phone=phone,
            started_at=str(getattr(call, "started_at", "") or ""),
            direction="inbound",
        )
    except Exception:
        logger.debug("tika call.arrived failed", exc_info=True)


def _transcript_allowed(call_id: str) -> bool:
    from server.sentence_scores import call_quality_for_call, consistency_allows_tika

    quality = call_quality_for_call(call_id)
    allowed = consistency_allows_tika(quality.get("consistency"))
    if not allowed:
        logger.info(
            "tika transcript skipped for %s: consistency %.2f",
            call_id,
            float(quality["consistency"]),
        )
    return allowed


def notify_transcript(call_id: str, text: str, *, final: bool = False) -> None:
    try:
        if final and not _transcript_allowed(call_id):
            return
        bot_bridge.transcript(
            call_uuid=_share_uuid(call_id),
            transcript=text,
            final=final,
        )
    except Exception:
        logger.debug("tika transcript push failed", exc_info=True)


def notify_call_ended(call_id: str, transcript: str = "") -> None:
    try:
        if transcript and not _transcript_allowed(call_id):
            transcript = ""
        bot_bridge.call_ended(call_uuid=_share_uuid(call_id), transcript=transcript)
    except Exception:
        logger.debug("tika call.ended failed", exc_info=True)
