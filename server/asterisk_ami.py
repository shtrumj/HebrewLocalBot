"""Asterisk Manager Interface (AMI) client + recording watcher for call summaries."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from server.call_summary import discover_recordings, process_recording
from server.config import load_asterisk_config

logger = logging.getLogger(__name__)

EventHandler = Callable[[dict[str, str]], Awaitable[None] | None]


def extension_token(value: str) -> str:
    """A PBX extension (2–5 digits). Outside numbers are not extensions."""
    digits = re.sub(r"\D+", "", value or "")
    if digits.isdigit() and 2 <= len(digits) <= 5:
        return digits
    return ""


def internal_leg_already_live(
    extension: str,
    peer: str,
    peers: dict[str, str],
    started: dict[str, float],
    now: float,
    *,
    window_s: float = 8.0,
) -> bool:
    """True when the other extension of this internal bridge is already recorded.

    An internal call raises two channels. The second one is the same conversation
    and must not open a second MixMonitor. A later call to a busy extension,
    after the window, is a different conversation and is left alone.

    The second leg often arrives with an empty ConnectedLineNum. In that case we
    still skip when another desk already listed us as its peer.
    """
    ext = extension_token(extension)
    other = extension_token(peer)
    if not ext:
        return False
    if other and other in started:
        known = extension_token(peers.get(other) or "")
        if known == ext:
            return True
        if not known and (now - started[other]) <= window_s:
            return True
    # Reverse: the live desk already knows we are its peer (we may lack CallerID).
    for live_ext, live_peer in peers.items():
        if extension_token(live_peer) != ext:
            continue
        if live_ext not in started:
            continue
        if (now - started[live_ext]) <= window_s:
            return True
    return False


def peer_extension(event: dict[str, str], channel_extension: str) -> str:
    """The other internal extension on a Dial/Bridge/Newstate event."""
    for key in ("ConnectedLineNum", "DestCallerIDNum", "CallerIDNum", "Exten"):
        token = extension_token(event.get(key) or "")
        if token and token != channel_extension:
            return token
    return ""


@dataclass
class AmiStatus:
    connected: bool = False
    host: str = ""
    last_error: str = ""
    events_seen: int = 0
    hangups_seen: int = 0
    summaries_created: int = 0
    last_event: dict[str, str] = field(default_factory=dict)


class AsteriskAmiClient:
    """Async AMI client with ActionID demux (actions + events together)."""

    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        secret: str,
        *,
        on_event: Optional[EventHandler] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.secret = secret
        self.on_event = on_event
        self.status = AmiStatus(host=host)
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._action_id = 0
        self._running = False
        self._pending: dict[str, asyncio.Future] = {}
        self._read_task: Optional[asyncio.Task] = None
        self._write_lock = asyncio.Lock()
        self._event_tasks: set[asyncio.Task] = set()

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(
            self.host, self.port
        )
        banner = await self._reader.readline()
        logger.info("ami banner: %s", banner.decode(errors="replace").strip())
        self._running = True
        self._read_task = asyncio.create_task(self._read_loop(), name="ami-read")
        response = await self.send_action(
            {
                "Action": "Login",
                "Username": self.username,
                "Secret": self.secret,
                "Events": "on",
            }
        )
        if response.get("Response", "").lower() != "success":
            self.status.connected = False
            self.status.last_error = response.get("Message", "login failed")
            raise RuntimeError(f"AMI login failed: {self.status.last_error}")
        self.status.connected = True
        self.status.last_error = ""
        logger.info("ami connected to %s:%s", self.host, self.port)

    async def send_action(
        self, fields: dict[str, str], *, timeout: float = 10.0
    ) -> dict[str, str]:
        if self._writer is None:
            raise RuntimeError("AMI not connected")
        self._action_id += 1
        action_id = str(self._action_id)
        payload = dict(fields)
        payload["ActionID"] = action_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[action_id] = fut
        body = "".join(f"{key}: {value}\r\n" for key, value in payload.items())
        body += "\r\n"
        async with self._write_lock:
            self._writer.write(body.encode("utf-8"))
            await self._writer.drain()
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except Exception:
            self._pending.pop(action_id, None)
            raise

    async def _read_message(self) -> dict[str, str]:
        assert self._reader is not None
        message: dict[str, str] = {}
        while True:
            line = await self._reader.readline()
            if not line:
                raise ConnectionError("AMI connection closed")
            text = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if text == "":
                break
            if ": " in text:
                key, value = text.split(": ", 1)
                message[key] = value
            elif ":" in text:
                key, value = text.split(":", 1)
                message[key.strip()] = value.strip()
        return message

    async def _dispatch_event(self, message: dict[str, str]) -> None:
        if self.on_event is None:
            return
        try:
            result = self.on_event(message)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.exception(
                "AMI event handler failed for %s", message.get("Event", "?")
            )

    def _resolve_pending(self, message: dict[str, str]) -> bool:
        action_id = message.get("ActionID", "")
        if action_id and action_id in self._pending:
            fut = self._pending.pop(action_id)
            if not fut.done():
                fut.set_result(message)
            return True
        # Fallback for rare responses without ActionID: complete oldest waiter.
        if message.get("Response") and self._pending and not action_id:
            oldest_id = next(iter(self._pending))
            fut = self._pending.pop(oldest_id)
            if not fut.done():
                fut.set_result(message)
            return True
        return False

    async def _read_loop(self) -> None:
        try:
            while self._running:
                message = await self._read_message()
                if not message:
                    continue
                # Prefer completing pending actions first so handlers can send_action
                # without deadlocking the reader.
                if "Response" in message or (
                    "ActionID" in message and "Event" not in message
                ):
                    if self._resolve_pending(message):
                        continue
                if "Event" in message:
                    self.status.events_seen += 1
                    self.status.last_event = message
                    if message.get("Event", "").lower() == "hangup":
                        self.status.hangups_seen += 1
                    # NEVER await handlers here — they often call send_action.
                    task = asyncio.create_task(
                        self._dispatch_event(message),
                        name=f"ami-event-{message.get('Event', 'x')}",
                    )
                    self._event_tasks.add(task)
                    task.add_done_callback(self._event_tasks.discard)
                    continue
                self._resolve_pending(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.status.connected = False
            self.status.last_error = str(exc)
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(exc)
            self._pending.clear()
            raise

    async def run_forever(self) -> None:
        await self.connect()
        assert self._read_task is not None
        await self._read_task

    async def close(self) -> None:
        self._running = False
        for task in list(self._event_tasks):
            task.cancel()
        if self._writer is not None:
            try:
                await self.send_action({"Action": "Logoff"}, timeout=3.0)
            except Exception:
                pass
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass
        if self._read_task is not None:
            self._read_task.cancel()
            try:
                await self._read_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        self.status.connected = False


def _expect_brace(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("$", "\\$")
    )
    return "{" + escaped + "}"


def _ssh_env(password: str = "") -> dict[str, str]:
    import os

    env = {k: v for k, v in os.environ.items()}
    if password:
        env["SSHPASS"] = password
    # Avoid GUI askpass popups when password auth is intended.
    env.pop("SSH_ASKPASS", None)
    env["SSH_ASKPASS_REQUIRE"] = "never"
    return env


def _run_ssh_command(
    argv: list[str],
    *,
    password: str = "",
) -> subprocess.CompletedProcess:
    """Run ssh/scp, preferring sshpass -e when a password is provided."""
    cmd = list(argv)
    if password:
        sshpass = shutil.which("sshpass")
        if not sshpass:
            raise RuntimeError(
                "sshpass is required for PBX password auth (brew install sshpass)"
            )
        cmd = [sshpass, "-e", *cmd]

    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=_ssh_env(password),
    )


def delete_remote_file(
    remote_path: str,
    *,
    host: str,
    user: str,
    port: int = 22,
    key_path: str = "",
    password: str = "",
) -> bool:
    """Delete a temporary MixMonitor file from the PBX over SSH."""
    import shlex

    ssh = shutil.which("ssh")
    if not ssh or not remote_path:
        return False
    password = (password or "").strip().strip("'").strip('"')
    use_password = bool(password) and not key_path
    cmd = [
        ssh,
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "PreferredAuthentications=password" if use_password else "PreferredAuthentications=publickey",
        "-o",
        "PubkeyAuthentication=no" if use_password else "PubkeyAuthentication=yes",
    ]
    if key_path:
        cmd.extend(["-i", key_path])
    cmd.extend(
        [
            f"{user}@{host}",
            f"rm -f {shlex.quote(remote_path)} && echo DELETED || echo FAIL",
        ]
    )
    completed = _run_ssh_command(cmd, password=password if use_password else "")
    return completed.returncode == 0 and "DELETED" in (completed.stdout or "")


def remote_file_exists(
    remote_path: str,
    *,
    host: str,
    user: str,
    port: int = 22,
    key_path: str = "",
    password: str = "",
) -> bool:
    import shlex

    ssh = shutil.which("ssh")
    if not ssh:
        return False
    use_password = bool(password) and not key_path
    cmd = [
        ssh,
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "PreferredAuthentications=password" if use_password else "PreferredAuthentications=publickey",
        "-o",
        "PubkeyAuthentication=no" if use_password else "PubkeyAuthentication=yes",
    ]
    if key_path:
        cmd.extend(["-i", key_path])
    cmd.extend(
        [
            f"{user}@{host}",
            f"test -f {shlex.quote(remote_path)} && echo YES || echo NO",
        ]
    )
    completed = _run_ssh_command(cmd, password=password if use_password else "")
    return completed.returncode == 0 and "YES" in (completed.stdout or "")


def fetch_recording_via_ssh(
    remote_path: str,
    local_path: Path,
    *,
    host: str,
    user: str,
    port: int = 22,
    key_path: str = "",
    password: str = "",
) -> Path:
    """Copy one recording from the PBX with scp (key or password)."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    scp = shutil.which("scp")
    if not scp:
        raise RuntimeError("scp not found; install OpenSSH client")

    password = (password or "").strip().strip("'").strip('"')
    if not remote_file_exists(
        remote_path,
        host=host,
        user=user,
        port=port,
        key_path=key_path,
        password=password,
    ):
        raise FileNotFoundError(f"remote recording missing: {remote_path}")

    target = f"{user}@{host}:{remote_path}"
    use_password = bool(password) and not key_path
    base = [
        scp,
        "-P",
        str(port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "PreferredAuthentications=password,publickey",
        "-o",
        "PubkeyAuthentication=no" if use_password else "PubkeyAuthentication=yes",
    ]
    if key_path:
        base.extend(["-i", key_path])
    base.extend([target, str(local_path)])

    completed = _run_ssh_command(base, password=password if use_password else "")
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "scp failed").strip()
        # Drop noisy OpenSSH banner lines from the raised error.
        lines = [
            line
            for line in err.splitlines()
            if "post-quantum" not in line and "store now" not in line
        ]
        raise RuntimeError("\n".join(lines) or "scp failed")
    return local_path


class CallSummaryService:
    """AMI listener: live MixMonitor→ASR for answered calls + offline summaries."""

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None:
        self.config = config or load_asterisk_config()
        self.ami: Optional[AsteriskAmiClient] = None
        self.status = AmiStatus(host=self.config["host"])
        self._tasks: list[asyncio.Task] = []
        self._seen_files: set[str] = set()
        self._lock = asyncio.Lock()
        self._live_start_lock = asyncio.Lock()
        # One hangup speaker-split at a time — Metal cannot run two file ASRs.
        self._speaker_split_lock = asyncio.Lock()
        self._speaker_split_pending: set[str] = set()
        self._speaker_split_inflight: set[str] = set()
        self._speaker_split_by_call: dict[str, asyncio.Lock] = {}
        self._live_by_channel: dict[str, Any] = {}
        self._accepted_recordings: set[str] = set()
        self._live_by_uniqueid: dict[str, str] = {}
        self._live_by_linkedid: dict[str, str] = {}
        self._live_ext_peer: dict[str, str] = {}
        self._live_ext_started: dict[str, float] = {}
        # Desk channels / uniqueids that dialed an outside number. Kept so the
        # later Newstate (the desk leg) does not open a new Tika ticket.
        self._outbound_marks: dict[str, float] = {}

    async def start(self) -> None:
        from server.live_calls import live_hub

        self._hub = live_hub
        local_dir = Path(self.config["recordings_local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        for path in discover_recordings(local_dir):
            self._seen_files.add(str(path.resolve()))

        if self.config.get("enabled"):
            self.ami = AsteriskAmiClient(
                self.config["host"],
                int(self.config["ami_port"]),
                self.config["ami_user"],
                self.config["ami_secret"],
                on_event=self._on_ami_event,
            )
            self._tasks.append(asyncio.create_task(self._run_ami(), name="ami"))
        self._tasks.append(
            asyncio.create_task(self._poll_recordings(), name="recordings-poll")
        )
        self._tasks.append(
            asyncio.create_task(
                self._poll_pending_speaker_splits(), name="speaker-split-recover"
            )
        )
        logger.info(
            "call summary service started (ami=%s live=%s host=%s)",
            bool(self.config.get("enabled")),
            bool(self.config.get("live_stream")),
            self.config["host"],
        )

    async def stop(self) -> None:
        for streamer in list(self._live_by_channel.values()):
            try:
                await streamer.stop()
            except Exception:
                pass
        self._live_by_channel.clear()
        self._live_by_uniqueid.clear()
        self._live_by_linkedid.clear()
        self._live_ext_peer.clear()
        self._live_ext_started.clear()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        if self.ami is not None:
            await self.ami.close()

    async def _run_ami(self) -> None:
        assert self.ami is not None
        while True:
            try:
                await self.ami.run_forever()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.status.connected = False
                self.status.last_error = str(exc)
                if self.ami is not None:
                    self.ami.status.connected = False
                    self.ami.status.last_error = str(exc)
                logger.exception("ami disconnected; retrying in 5s")
                await asyncio.sleep(5)

    async def _on_ami_event(self, event: dict[str, str]) -> None:
        self.status.events_seen += 1
        self.status.last_event = event
        if self.ami is not None:
            self.status.connected = self.ami.status.connected
            self.status.hangups_seen = self.ami.status.hangups_seen

        event_name = event.get("Event", "").lower()

        if self.config.get("live_stream"):
            if event_name == "dial":
                self._remember_outbound_dial(event)
            if event_name == "dial" and event.get("SubEvent", "").lower() == "end":
                # Ast 11: Dial/End + ANSWER is the clean "call accepted" signal.
                dial_status = (event.get("DialStatus") or "").upper()
                if dial_status == "ANSWER":
                    dest = event.get("Destination") or ""
                    if dest:
                        await self._maybe_start_live(
                            event, channel_key="Destination"
                        )
                    else:
                        await self._maybe_start_live(event, channel_key="Channel")
                else:
                    # Outbound NOANSWER/BUSY/CANCEL — no MixMonitor, still audit to CRM/Tika.
                    try:
                        from server.call_audit import record_unanswered_outbound_from_ami

                        await asyncio.to_thread(
                            record_unanswered_outbound_from_ami, event
                        )
                    except Exception:
                        logger.exception("unanswered outbound audit failed")
            elif event_name == "bridge" and event.get(
                "Bridgestate", event.get("BridgeState", "Link")
            ).lower() in {"link", ""}:
                await self._maybe_start_live(
                    event, channel_key="Channel1" if event.get("Channel1") else "Channel"
                )
            elif event_name == "newstate" and event.get(
                "ChannelStateDesc", ""
            ).lower() == "up":
                # Fallback when Dial/Bridge events are missing on some trunks.
                await self._maybe_start_live(event)
            elif event_name == "hangup":
                await self._stop_live(event)
            elif event_name in {
                "newcallerid",
                "newconnectedline",
                "connectedline",
                "bridge",
            }:
                await self._refresh_live_identity(event)

        if event_name == "hangup" and self.config.get("ssh_enabled"):
            await self._fetch_on_hangup(event)

    async def _refresh_live_identity(self, event: dict[str, str]) -> None:
        """Keep ConnectedLine / remote party updated after transfer or bridge."""
        from server.extension_aliases import resolve_call_parties
        from server.call_summary import extension_from_channel

        channel = (
            event.get("Channel")
            or event.get("Channel1")
            or event.get("Destination")
            or ""
        )
        streamer = self._live_by_channel.get(channel)
        if streamer is None:
            uniqueid = event.get("Uniqueid") or event.get("DestUniqueid") or ""
            mapped = self._live_by_uniqueid.get(uniqueid)
            if mapped:
                streamer = self._live_by_channel.get(mapped)
                channel = mapped or channel
        if streamer is None:
            return

        call = streamer.call
        ext = extension_token(extension_from_channel(call.channel or channel))
        raw_caller = (
            event.get("CallerIDNum")
            or event.get("CallerID")
            or call.caller
            or ""
        )
        raw_connected = (
            event.get("ConnectedLineNum")
            or event.get("DestCallerIDNum")
            or event.get("Exten")
            or call.connected_line
            or ""
        )
        parties = resolve_call_parties(
            channel=call.channel or channel,
            channel_extension=ext,
            caller=raw_caller,
            connected_line=raw_connected,
        )
        remote = parties.get("remote") or ""
        changed = False
        if raw_connected and raw_connected != call.connected_line:
            call.connected_line = raw_connected
            changed = True
        if remote and remote != call.caller:
            call.caller = remote
            changed = True
        if changed:
            await self._hub.upsert_call(call)
            logger.info(
                "live identity refresh %s caller=%s connected=%s",
                call.call_id,
                call.caller,
                call.connected_line,
            )
            if self._leg_is_outbound(channel, call.uniqueid, call.linkedid):
                call.direction = "outbound"
            from server.tika_bot import notify_call_arrived

            await asyncio.to_thread(notify_call_arrived, call)

    def _remember_outbound_dial(self, event: dict[str, str]) -> None:
        from server.call_audit import is_internal_to_external_dial

        if not is_internal_to_external_dial(event):
            return
        self._remember_outbound(
            event.get("Channel") or "",
            event.get("Uniqueid") or "",
            event.get("DestUniqueid") or "",
            event.get("Linkedid") or "",
        )

    def _remember_outbound(self, *keys: str) -> None:
        now = time.monotonic()
        if len(self._outbound_marks) > 200:
            cutoff = now - 600
            self._outbound_marks = {
                key: seen
                for key, seen in self._outbound_marks.items()
                if seen >= cutoff
            }
        for key in keys:
            text = (key or "").strip()
            if text:
                self._outbound_marks[text] = now

    def _leg_is_outbound(self, *keys: str) -> bool:
        now = time.monotonic()
        for key in keys:
            text = (key or "").strip()
            if not text:
                continue
            seen = self._outbound_marks.get(text)
            if seen is not None and (now - seen) < 600:
                return True
        return False

    async def _maybe_start_live(
        self, event: dict[str, str], *, channel_key: str = "Channel"
    ) -> None:
        from server.live_calls import (
            LiveCallState,
            LiveCallStreamer,
            is_monitorable_channel,
        )

        if self.ami is None:
            return
        # AMI events are task-dispatched; serialize so both bridge legs cannot
        # pass the "already live" check before either registers.
        async with self._live_start_lock:
            await self._start_live_locked(event, channel_key=channel_key)

    async def _start_live_locked(
        self, event: dict[str, str], *, channel_key: str = "Channel"
    ) -> None:
        from server.live_calls import (
            LiveCallState,
            LiveCallStreamer,
            is_monitorable_channel,
        )

        if self.ami is None:
            return
        from server.call_intake import accept_new_calls

        if not accept_new_calls():
            channel = event.get(channel_key) or event.get("Channel") or ""
            logger.info("skip new call %s; intake paused", channel or "?")
            return
        channel = event.get(channel_key) or event.get("Channel") or ""
        if not is_monitorable_channel(channel):
            return
        if channel in self._live_by_channel:
            return

        if channel_key == "Destination":
            uniqueid = (
                event.get("DestUniqueid")
                or event.get("Uniqueid")
                or event.get("Linkedid")
                or channel.replace("/", "-")
            )
        else:
            uniqueid = (
                event.get("Uniqueid")
                or event.get("Linkedid")
                or event.get("DestUniqueid")
                or channel.replace("/", "-")
            )
        # Prefer one live stream per uniqueid (avoid double-monitor both legs).
        if uniqueid in self._live_by_uniqueid:
            return
        # Also skip if this exact channel is already covered under another id.
        if channel in self._live_by_channel:
            return
        # One internal bridge is one conversation. Asterisk 11 has no Linkedid
        # on every event, so the other extension started moments ago is enough.
        from server.call_summary import extension_from_channel
        from server.extension_aliases import is_desk_extension

        ext = extension_token(extension_from_channel(channel))
        # SIP/012-… is the inbound trunk peer — never a desk. Wait for SIP/209 etc.
        if not is_desk_extension(ext):
            logger.info("skip non-desk channel %s (peer=%s)", channel, ext or "?")
            return
        peer = peer_extension(event, ext)
        linkedid = event.get("Linkedid") or ""
        if linkedid and linkedid in self._live_by_linkedid:
            logger.info(
                "skip second leg %s; bridge %s already monitored", channel, linkedid
            )
            return
        # Prefer the identified desk: if a blank-peer leg is already live for this
        # bridge, stop it so we keep the channel that knows both extensions.
        replaced = await self._replace_weak_internal_leg(ext, peer)
        if replaced:
            logger.info(
                "replaced weak internal leg %s with identified %s↔%s",
                replaced,
                ext,
                peer,
            )
        elif internal_leg_already_live(
            ext, peer, self._live_ext_peer, self._live_ext_started, time.monotonic()
        ):
            logger.info(
                "skip second leg %s; internal bridge %s↔%s already monitored",
                channel,
                ext,
                peer,
            )
            return

        safe_id = "".join(
            ch if ch.isalnum() or ch in "._-" else "-" for ch in uniqueid
        )
        filename = f"live-{safe_id}.sln"
        caller_name = f"live-{safe_id}-caller.sln"
        agent_name = f"live-{safe_id}-agent.sln"
        remote_dir = self.config["recordings_remote_dir"].rstrip("/")
        remote_file = f"{remote_dir}/{filename}"
        remote_caller = f"{remote_dir}/{caller_name}"
        remote_agent = f"{remote_dir}/{agent_name}"

        try:
            # r()/t() = receive/transmit relative to this channel.
            # On this PBX, receive carries the local (agent) side and transmit the
            # remote (caller) side when MixMonitor is attached to the agent channel —
            # opposite of the naive Asterisk wiki mapping — so label files accordingly.
            response = await self.ami.send_action(
                {
                    "Action": "MixMonitor",
                    "Channel": channel,
                    "File": filename,
                    "options": f"r({agent_name})t({caller_name})",
                }
            )
        except Exception:
            logger.exception("MixMonitor failed for %s", channel)
            return

        if response.get("Response", "").lower() != "success":
            logger.warning(
                "MixMonitor rejected for %s: %s",
                channel,
                response.get("Message", response),
            )
            return

        from server.extension_aliases import resolve_call_parties

        raw_caller = (
            event.get("CallerIDNum")
            or event.get("CallerID")
            or event.get("ConnectedLineNum")
            or ""
        )
        raw_connected = (
            event.get("ConnectedLineNum")
            or event.get("DestCallerIDNum")
            or event.get("Exten")
            or ""
        )
        parties = resolve_call_parties(
            channel=channel,
            channel_extension=ext,
            caller=raw_caller,
            connected_line=raw_connected,
        )
        call = LiveCallState(
            call_id=safe_id,
            channel=channel,
            uniqueid=uniqueid,
            linkedid=linkedid,
            # Store the remote party as caller for CRM/UI; local desk stays in channel.
            caller=parties.get("remote") or raw_caller,
            connected_line=raw_connected or parties.get("remote") or "",
            direction=(
                "outbound"
                if self._leg_is_outbound(channel, uniqueid, linkedid)
                else "inbound"
            ),
            remote_file=remote_file,
            remote_caller_file=remote_caller,
            remote_agent_file=remote_agent,
            status="starting",
        )
        streamer = LiveCallStreamer(
            call=call,
            config=self.config,
            hub=self._hub,
            language=self.config.get("summary_language", "he"),
        )
        self._live_by_channel[channel] = streamer
        self._accepted_recordings.add(safe_id)
        if uniqueid:
            self._accepted_recordings.add(uniqueid)
        self._live_by_uniqueid[uniqueid] = channel
        if linkedid:
            self._live_by_linkedid[linkedid] = channel
        if ext:
            self._live_ext_started[ext] = time.monotonic()
            self._live_ext_peer[ext] = peer
        await self._hub.upsert_call(call)
        streamer.start()
        logger.info("live ASR started for %s → %s", channel, remote_file)
        from server.tika_bot import notify_call_arrived

        await asyncio.to_thread(notify_call_arrived, call)

    async def _replace_weak_internal_leg(self, ext: str, peer: str) -> str:
        """Abort a blank-peer live leg when the identified peer of the same bridge arrives.

        Does not persist the weak leg — the identified channel becomes the only record.
        """
        other = extension_token(peer)
        if not ext or not other:
            return ""
        now = time.monotonic()
        # Only replace when the other desk is live with no peer (or peer = us).
        if other not in self._live_ext_started:
            return ""
        if (now - self._live_ext_started[other]) > 8.0:
            return ""
        known = extension_token(self._live_ext_peer.get(other) or "")
        if known and known != ext:
            return ""
        weak_channel = ""
        weak_streamer = None
        for channel, streamer in list(self._live_by_channel.items()):
            from server.call_summary import extension_from_channel

            live_ext = extension_token(extension_from_channel(channel))
            if live_ext != other:
                continue
            # Weak = no remote caller / connected line on the live state.
            caller = extension_token(getattr(streamer.call, "caller", "") or "")
            connected = extension_token(
                getattr(streamer.call, "connected_line", "") or ""
            )
            if caller or connected:
                # Already identified enough — do not replace.
                if caller == ext or connected == ext or known == ext:
                    return ""
                continue
            weak_channel = channel
            weak_streamer = streamer
            break
        if not weak_channel or weak_streamer is None:
            return ""
        self._live_by_channel.pop(weak_channel, None)
        self._live_by_uniqueid.pop(weak_streamer.call.uniqueid, None)
        for linked, mapped in list(self._live_by_linkedid.items()):
            if mapped == weak_channel:
                self._live_by_linkedid.pop(linked, None)
        self._live_ext_peer.pop(other, None)
        self._live_ext_started.pop(other, None)
        try:
            if self.ami is not None:
                await self.ami.send_action(
                    {"Action": "StopMixMonitor", "Channel": weak_channel}
                )
        except Exception:
            logger.exception("StopMixMonitor failed while replacing %s", weak_channel)
        try:
            await weak_streamer.stop()
        except Exception:
            logger.exception("failed stopping weak live leg %s", weak_channel)
        try:
            await self._hub.end_call(weak_streamer.call.call_id)
            await self._hub.remove_call(weak_streamer.call.call_id)
        except Exception:
            logger.debug("hub cleanup for weak leg failed", exc_info=True)
        return weak_channel

    async def _stop_live(self, event: dict[str, str]) -> None:
        channel = event.get("Channel") or ""
        uniqueid = event.get("Uniqueid") or ""
        streamer = self._live_by_channel.pop(channel, None)
        if streamer is None and uniqueid:
            mapped = self._live_by_uniqueid.get(uniqueid)
            if mapped:
                streamer = self._live_by_channel.pop(mapped, None)
                channel = mapped
        if streamer is None:
            return

        call_id = streamer.call.call_id
        try:
            if self.ami is not None:
                await self.ami.send_action(
                    {"Action": "StopMixMonitor", "Channel": channel}
                )
        except Exception:
            logger.exception("StopMixMonitor failed for %s", channel)

        await streamer.stop()
        self._live_by_uniqueid.pop(streamer.call.uniqueid, None)
        for linked, mapped in list(self._live_by_linkedid.items()):
            if mapped == channel:
                self._live_by_linkedid.pop(linked, None)
        from server.call_summary import extension_from_channel

        ended_ext = extension_token(extension_from_channel(channel))
        if ended_ext:
            self._live_ext_peer.pop(ended_ext, None)
            self._live_ext_started.pop(ended_ext, None)
        ended = await self._hub.end_call(call_id)
        logger.info("live ASR ended for %s", channel)
        if ended is not None:
            from server.tika_bot import notify_call_ended

            await asyncio.to_thread(
                notify_call_ended,
                call_id,
                ended.final_text or ended.partial_text or "",
            )

        if ended:
            keep_recording = await self._persist_local_call_record(ended)
            if keep_recording:
                self._enqueue_speaker_split(call_id)
            # Temporary MixMonitor audio is only for live ASR — remove from PBX.
            # Permanent catalog stays under data/voice_catalog/ on this machine.
            if self.config.get("ssh_enabled"):
                for remote in (
                    ended.remote_file,
                    ended.remote_caller_file,
                    ended.remote_agent_file,
                ):
                    if not remote:
                        continue
                    try:
                        deleted = await asyncio.to_thread(
                            delete_remote_file,
                            remote,
                            host=self.config["host"],
                            user=self.config["ssh_user"],
                            port=int(self.config["ssh_port"]),
                            key_path=self.config.get("ssh_key") or "",
                            password=self.config.get("ssh_password") or "",
                        )
                        if deleted:
                            logger.info("removed temp PBX recording %s", remote)
                    except Exception:
                        logger.exception(
                            "failed deleting temp PBX recording %s", remote
                        )

    async def _persist_local_call_record(self, ended: Any) -> bool:
        """Save time/extension/source/text locally — never as the PBX system of record."""
        from datetime import datetime, timezone

        from server.call_summary import extension_from_channel, save_call_record

        text = (ended.final_text or ended.partial_text or "").strip()
        try:
            from server.crm import delete_call
            from server.voice_catalog import collapse_saved_bridge

            decision = await asyncio.to_thread(collapse_saved_bridge, ended.call_id)
            if decision and decision.get("drop") == ended.call_id:
                await asyncio.to_thread(delete_call, ended.call_id)
                logger.info(
                    "internal bridge already stored as %s; skipped %s",
                    decision.get("keep"),
                    ended.call_id,
                )
                return False
            if decision and decision.get("drop"):
                await asyncio.to_thread(delete_call, decision["drop"])
                logger.info(
                    "internal bridge kept %s and dropped duplicate %s",
                    ended.call_id,
                    decision["drop"],
                )
            from server.extension_aliases import is_desk_extension, resolve_call_parties

            local_ext = extension_from_channel(ended.channel) or ""
            parties = resolve_call_parties(
                channel=ended.channel,
                channel_extension=local_ext,
                caller=ended.caller or "",
                connected_line=ended.connected_line or "",
            )
            remote = parties.get("remote") or ended.caller or ""
            desk = parties.get("local_extension") or (
                local_ext if is_desk_extension(local_ext) else ""
            )
            # Attended transfer via secretary: AMI only shows the desk peer —
            # recover the original outside number from the secretary's leg.
            if is_desk_extension(remote) or not parties.get("external_phone"):
                try:
                    from server.extension_aliases import (
                        external_phone_from_secretary_transfer,
                    )

                    inherited = await asyncio.to_thread(
                        external_phone_from_secretary_transfer,
                        remote_extension=remote,
                        started_at=str(ended.started_at or ""),
                        call_id=str(ended.call_id or ""),
                    )
                    if inherited:
                        remote = inherited
                except Exception:
                    logger.debug("secretary transfer phone inherit failed", exc_info=True)
            row = await asyncio.to_thread(
                save_call_record,
                text=text,
                source_phone=remote,
                extension=desk,
                started_at=ended.started_at,
                ended_at=datetime.now(timezone.utc).isoformat(),
                channel=ended.channel,
                uniqueid=ended.uniqueid,
                language=self.config.get("summary_language", "he"),
                extra={
                    "id": ended.call_id,
                    "connected_line": ended.connected_line or remote,
                    "remote_party": remote,
                    "local_extension": desk,
                    "status": ended.status,
                    "error": ended.error,
                    "segments": ended.segments,
                    "audio": ended.audio,
                    "speakers": sorted(
                        {
                            str(seg.get("speaker") or "")
                            for seg in ended.segments
                            if seg.get("speaker")
                        }
                    ),
                },
            )
            logger.info(
                "saved local call record %s ext=%s from=%s chars=%d",
                row.get("id"),
                row.get("extension"),
                row.get("source_phone"),
                len(text),
            )
            try:
                from server.tika_bot import bot_bridge
                from server.tika_contacts import store_call_tika
                from server.voice_catalog import load_manifest

                share = str((load_manifest(ended.call_id) or {}).get("share_uuid") or "")
                ticket = bot_bridge.ticket_for(share)
                if ticket.get("ticket_id"):
                    await asyncio.to_thread(
                        store_call_tika,
                        ended.call_id,
                        {
                            "ticket_id": ticket.get("ticket_id"),
                            "ticket_url": ticket.get("ticket_url") or "",
                            "call_uuid": share,
                            "linked": True,
                        },
                        merge=True,
                    )
            except Exception:
                logger.debug("tika ticket link after persist failed", exc_info=True)
            try:
                from server.storage import archive_call_after_ready

                archived = await asyncio.to_thread(
                    archive_call_after_ready, ended.call_id
                )
                if archived.get("moved"):
                    logger.info(
                        "archived call %s → %s",
                        ended.call_id,
                        archived.get("storage_path"),
                    )
            except Exception:
                logger.exception("archive after persist failed for %s", ended.call_id)
            # Tell admin / live UIs to refresh CRM lists without a manual reload.
            try:
                await self._hub.broadcast(
                    {
                        "type": "call_saved",
                        "call_id": ended.call_id,
                        "call": {
                            "call_id": ended.call_id,
                            "id": row.get("id") or ended.call_id,
                            "caller": ended.caller,
                            "connected_line": ended.connected_line,
                            "started_at": ended.started_at,
                            "status": "ended",
                            "extension": row.get("extension") or desk,
                            "source_phone": row.get("source_phone") or remote,
                        },
                    }
                )
            except Exception:
                logger.debug("call_saved broadcast failed", exc_info=True)
            return True
        except Exception:
            logger.exception("failed saving local call record for %s", ended.call_id)
            return True

    def _speaker_lock_for(self, call_id: str) -> asyncio.Lock:
        """One in-flight speaker-split/retranscribe job per call_id."""
        lock = self._speaker_split_by_call.get(call_id)
        if lock is None:
            lock = asyncio.Lock()
            self._speaker_split_by_call[call_id] = lock
        return lock

    def _gpu_held_for_training(self) -> bool:
        """LoRA train and the score probe need the GPU alone."""
        try:
            from server.asr_score import score_busy
            from server.asr_train.train import training_busy

            return training_busy() or score_busy()
        except Exception:
            return False

    def _enqueue_speaker_split(self, call_id: str) -> None:
        """Queue dual-leg retranscribe; survives brief GPU backlog."""
        cid = (call_id or "").strip()
        if not cid:
            return
        if self._gpu_held_for_training():
            try:
                from server.voice_catalog import load_manifest, save_manifest

                man = load_manifest(cid) or {}
                if not man.get("speaker_split_pending"):
                    save_manifest(cid, {**man, "speaker_split_pending": True})
            except Exception:
                logger.debug("defer speaker split failed for %s", cid, exc_info=True)
            logger.info("speaker split deferred while training %s", cid)
            return
        if cid in self._speaker_split_inflight:
            logger.info("speaker split already in flight for %s", cid)
            return
        self._speaker_split_pending.add(cid)
        self._speaker_split_inflight.add(cid)
        try:
            from server.voice_catalog import load_manifest, save_manifest

            man = load_manifest(cid) or {}
            if not man.get("speaker_split_pending"):
                save_manifest(cid, {**man, "speaker_split_pending": True})
        except Exception:
            logger.debug("mark speaker_split_pending failed for %s", cid, exc_info=True)
        asyncio.create_task(
            self._separate_speakers(cid), name=f"speaker-split-{cid[:24]}"
        )

    async def _separate_speakers(self, call_id: str) -> None:
        """Transcribe both MixMonitor legs and store speaker turns on this call.

        Jobs are keyed 1:1 by call_id. Retranscribe may only import another
        catalog when Linkedid/identity proof succeeds inside voice_catalog.
        """
        cid = (call_id or "").strip()
        if not cid:
            return
        try:
            async with self._speaker_lock_for(cid):
                async with self._speaker_split_lock:
                    last_exc: Exception | None = None
                    result: dict[str, Any] | None = None
                    for attempt in range(1, 4):
                        try:
                            from server.call_summary import retranscribe_call

                            result = await asyncio.to_thread(retranscribe_call, cid)
                            last_exc = None
                            break
                        except Exception as exc:
                            last_exc = exc
                            logger.warning(
                                "speaker split attempt %d/3 failed for %s: %s",
                                attempt,
                                cid,
                                exc,
                            )
                            await asyncio.sleep(0.8 * attempt)
                    if last_exc is not None or result is None:
                        logger.error(
                            "speaker split failed for %s after retries",
                            cid,
                            exc_info=last_exc,
                        )
                        # Still try Gemini + Tika on whatever transcript we already saved.
                        await self._auto_gemini_and_tika(cid)
                        return
                    speakers = {
                        str(s)
                        for s in (result.get("speakers") or [])
                        if str(s) in {"agent", "caller"}
                    }
                    await self._hub.apply_retranscript(
                        cid,
                        text=result.get("text") or "",
                        segments=list(result.get("segments") or []),
                        audio=result.get("audio") or {},
                    )
                    self._speaker_split_pending.discard(cid)
                    try:
                        from server.voice_catalog import load_manifest, save_manifest

                        man = load_manifest(cid) or {}
                        save_manifest(
                            cid,
                            {
                                **man,
                                "speaker_split_pending": False,
                                "speakers": sorted(speakers)
                                or list(result.get("speakers") or []),
                            },
                        )
                    except Exception:
                        logger.debug("clear speaker_split_pending failed", exc_info=True)
                    logger.info(
                        "speaker split saved %s speakers=%s",
                        cid,
                        result.get("speakers"),
                    )
                    await self._auto_gemini_and_tika(cid)
        finally:
            self._speaker_split_inflight.discard(cid)
            self._speaker_split_pending.discard(cid)

    async def _auto_gemini_and_tika(self, call_id: str) -> None:
        """After a call is stored: Gemini 3-line summary → Tika open-ticket enrich."""
        if not self.config.get("auto_summarize", True):
            return
        cid = (call_id or "").strip()
        if not cid:
            return
        try:
            from server.call_summary import summarize_crm_call

            result = await asyncio.to_thread(
                summarize_crm_call,
                cid,
                language=self.config.get("summary_language", "he"),
                force=False,
            )
            tika = result.get("tika") if isinstance(result.get("tika"), dict) else {}
            linked = tika.get("open_tickets") if isinstance(tika.get("open_tickets"), list) else []
            logger.info(
                "auto gemini+tika %s skipped=%s provider=%s tika_linked=%s tickets=%s",
                cid,
                result.get("skipped"),
                result.get("provider"),
                bool(tika.get("linked")),
                len(linked),
            )
        except Exception:
            logger.exception("auto gemini+tika failed for %s", cid)

    async def _poll_pending_speaker_splits(self) -> None:
        """Recover hangup splits that never finished (GPU backlog / restart)."""
        await asyncio.sleep(20)
        while True:
            try:
                if self._gpu_held_for_training():
                    await asyncio.sleep(45)
                    continue
                pending = await asyncio.to_thread(self._discover_pending_speaker_splits)
                for cid in pending:
                    if cid in self._speaker_split_pending:
                        continue
                    logger.info("recovering pending speaker split for %s", cid)
                    self._enqueue_speaker_split(cid)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("speaker-split recovery poll failed")
            await asyncio.sleep(45)

    def _discover_pending_speaker_splits(self) -> list[str]:
        from server.voice_catalog import (
            CATALOG_ROOT,
            audio_path,
            load_manifest,
            load_segments,
        )

        if not CATALOG_ROOT.exists():
            return []
        found: list[str] = []
        for folder in CATALOG_ROOT.iterdir():
            if not folder.is_dir():
                continue
            cid = folder.name
            man = load_manifest(cid) or {}
            if man.get("retranscribed_at") and not man.get("speaker_split_pending"):
                continue
            caller = audio_path(cid, "caller")
            agent = audio_path(cid, "agent")
            if not (
                caller is not None
                and caller.exists()
                and agent is not None
                and agent.exists()
            ):
                continue
            if man.get("speaker_split_pending"):
                found.append(cid)
                continue
            segs = load_segments(cid)
            speakers = {
                str(s.get("speaker") or "")
                for s in segs
                if str(s.get("speaker") or "") in {"agent", "caller"}
            }
            if segs and len(speakers) <= 1 and not man.get("retranscribed_at"):
                found.append(cid)
        return found[:8]

    async def _fetch_on_hangup(self, event: dict[str, str]) -> None:
        # Only pull an explicit recording path from AMI. Guessing
        # `{uniqueid}.wav` floods errors when Elastix did not record.
        recording = (
            event.get("Recording")
            or event.get("Filename")
            or event.get("MixMonitorFile")
            or ""
        )
        if not recording:
            return
        if not recording.startswith("/"):
            recording = (
                f"{self.config['recordings_remote_dir'].rstrip('/')}/{recording}"
            )
        await self._fetch_file(recording)

    async def _fetch_file(self, recording: str) -> None:
        if not recording:
            return
        local_name = Path(recording).name
        local_path = Path(self.config["recordings_local_dir"]) / local_name
        try:
            await asyncio.to_thread(
                fetch_recording_via_ssh,
                recording,
                local_path,
                host=self.config["host"],
                user=self.config["ssh_user"],
                port=int(self.config["ssh_port"]),
                key_path=self.config.get("ssh_key") or "",
                password=self.config.get("ssh_password") or "",
            )
            logger.info("fetched recording via ssh: %s", local_path)
        except FileNotFoundError:
            logger.debug("remote recording not present yet: %s", recording)
        except Exception as exc:
            logger.warning("fetch failed for %s: %s", recording, exc)

    async def _poll_recordings(self) -> None:
        poll_s = max(1, int(self.config.get("recordings_poll_s", 5)))
        while True:
            try:
                await self._process_new_recordings()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("recording poll failed")
            await asyncio.sleep(poll_s)

    async def _process_new_recordings(self) -> None:
        if not self.config.get("auto_summarize", True):
            return
        directory = Path(self.config["recordings_local_dir"])
        for path in discover_recordings(directory):
            key = str(path.resolve())
            if key in self._seen_files:
                continue
            # Skip in-progress live .sln files still being written.
            if path.suffix.lower() == ".sln" and any(
                s.call.remote_file.endswith(path.name)
                for s in self._live_by_channel.values()
            ):
                continue
            from server.call_intake import accept_new_calls

            if not accept_new_calls() and not self._recording_was_accepted(path):
                continue
            async with self._lock:
                if key in self._seen_files:
                    continue
                self._seen_files.add(key)
                try:
                    row = await asyncio.to_thread(
                        process_recording,
                        path,
                        language=self.config.get(
                            "summary_language", "he"
                        ),
                        metadata={"source": "pbx", "host": self.config["host"]},
                    )
                    self.status.summaries_created += 1
                    if self.ami is not None:
                        self.ami.status.summaries_created = (
                            self.status.summaries_created
                        )
                    logger.info(
                        "created call summary %s for %s",
                        row.get("id"),
                        path.name,
                    )
                except Exception:
                    self._seen_files.discard(key)
                    logger.exception("failed summarizing %s", path)

    def _recording_was_accepted(self, path: Path) -> bool:
        name = path.name
        return any(key and key in name for key in self._accepted_recordings)

    def snapshot(self) -> dict[str, Any]:
        ami_status = self.ami.status if self.ami is not None else self.status
        return {
            "enabled": bool(self.config.get("enabled")),
            "live_stream": bool(self.config.get("live_stream")),
            "host": self.config.get("host"),
            "ami_port": self.config.get("ami_port"),
            "connected": ami_status.connected,
            "last_error": ami_status.last_error,
            "events_seen": ami_status.events_seen,
            "hangups_seen": ami_status.hangups_seen,
            "summaries_created": self.status.summaries_created,
            "live_calls": len(self._live_by_channel),
            "recordings_local_dir": str(self.config.get("recordings_local_dir")),
            "last_event": ami_status.last_event,
        }
