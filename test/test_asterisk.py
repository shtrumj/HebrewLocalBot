from __future__ import annotations

import asyncio
from pathlib import Path

from server.asterisk_ami import AsteriskAmiClient, CallSummaryService
from server.config import load_asterisk_config


def test_ami_client_login_success():
    """Simulate AMI banner + successful Login response with ActionID demux."""

    async def _run() -> None:
        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            writer.write(b"Asterisk Call Manager/5.0\r\n")
            await writer.drain()

            async def read_action() -> dict:
                fields = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    text = line.decode().rstrip("\r\n")
                    if ": " in text:
                        k, v = text.split(": ", 1)
                        fields[k] = v
                return fields

            # Login
            fields = await read_action()
            writer.write(
                (
                    "Response: Success\r\n"
                    f"ActionID: {fields.get('ActionID', '1')}\r\n"
                    "Message: Authentication accepted\r\n"
                    "\r\n"
                ).encode()
            )
            await writer.drain()

            # Emit an event, then answer the MixMonitor action started by handler.
            await asyncio.sleep(0.05)
            writer.write(
                b"Event: Newstate\r\nChannel: SIP/100-1\r\nChannelStateDesc: Up\r\n\r\n"
            )
            await writer.drain()
            fields = await read_action()
            assert fields.get("Action") == "MixMonitor"
            writer.write(
                (
                    "Response: Success\r\n"
                    f"ActionID: {fields.get('ActionID', '2')}\r\n"
                    "Message: Started MixMonitor on SIP/100-1\r\n"
                    "\r\n"
                ).encode()
            )
            await writer.drain()
            await asyncio.sleep(0.1)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

        saw_event = {"ok": False}

        async def on_event(event: dict) -> None:
            if event.get("Event") == "Newstate":
                # This used to deadlock when awaited inside the reader.
                resp = await client.send_action(
                    {"Action": "MixMonitor", "Channel": "SIP/100-1", "File": "x.sln"}
                )
                assert resp.get("Response") == "Success"
                saw_event["ok"] = True

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        host, port = server.sockets[0].getsockname()[:2]
        client = AsteriskAmiClient(
            host, port, "hebrewbot", "secret", on_event=on_event
        )
        try:
            await client.connect()
            assert client.status.connected is True
            for _ in range(50):
                if saw_event["ok"]:
                    break
                await asyncio.sleep(0.02)
            assert saw_event["ok"] is True
        finally:
            await client.close()
            server.close()
            await server.wait_closed()

    asyncio.run(_run())


def test_call_summary_service_snapshot(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASTERISK_ENABLED", "0")
    monkeypatch.setenv("ASTERISK_HOST", "15.21.17.199")
    monkeypatch.setenv("ASTERISK_RECORDINGS_LOCAL_DIR", str(tmp_path))
    monkeypatch.setenv("ASTERISK_LIVE_STREAM", "1")

    service = CallSummaryService(load_asterisk_config())
    snap = service.snapshot()
    assert snap["host"] == "15.21.17.199"
    assert snap["enabled"] is False
    assert snap["live_stream"] is True
    assert snap["connected"] is False
    assert str(tmp_path) in snap["recordings_local_dir"]
