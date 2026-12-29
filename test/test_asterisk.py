from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from server.asterisk_ami import (
    AsteriskAmiClient,
    CallSummaryService,
    internal_leg_already_live,
)
from server.config import load_asterisk_config
from server.crm import collapse_duplicate_calls
from server.voice_catalog import collapse_saved_bridge, save_manifest, write_wav_pcm16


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


def test_ami_close_swallows_reader_cancellation():
    """Shutdown cancels the AMI reader. That must not fail the process exit."""

    async def _run() -> None:
        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            writer.write(b"Asterisk Call Manager/5.0\r\n")
            await writer.drain()
            action_id = "1"
            while True:
                line = await reader.readline()
                if not line:
                    break
                text = line.decode().rstrip("\r\n")
                if text.lower().startswith("actionid:"):
                    action_id = text.split(":", 1)[1].strip() or action_id
                if line in (b"\r\n", b"\n"):
                    writer.write(
                        (
                            "Response: Success\r\n"
                            f"ActionID: {action_id}\r\n"
                            "Message: OK\r\n"
                            "\r\n"
                        ).encode()
                    )
                    await writer.drain()
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        host, port = server.sockets[0].getsockname()[:2]
        client = AsteriskAmiClient(host, port, "hebrewbot", "secret")
        try:
            await client.connect()
            assert client.status.connected is True
            await client.close()
            assert client.status.connected is False
            assert client._read_task is not None
            assert client._read_task.done()
        finally:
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


def test_second_internal_leg_is_the_same_call():
    started = {"201": 10.0}
    peers = {"201": ""}
    assert internal_leg_already_live("209", "201", peers, started, now=11.0) is True
    # A later call to an extension that is already busy is a different conversation.
    assert internal_leg_already_live("209", "201", peers, started, now=40.0) is False
    peers["201"] = "209"
    assert internal_leg_already_live("209", "201", peers, started, now=40.0) is True
    # An outside number is not the other leg of an internal bridge.
    assert internal_leg_already_live("201", "0509511301", peers, started, now=11.0) is False
    # Second leg often has empty ConnectedLine — still skip via reverse peer.
    started = {"207": 10.0}
    peers = {"207": "209"}
    assert internal_leg_already_live("209", "", peers, started, now=11.0) is True


def test_identical_internal_mix_keeps_the_identified_leg(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path)
    rng = np.random.default_rng(4)
    pcm = (rng.standard_normal(16_000 * 3) * 4000).astype("<i2").tobytes()
    for call_id in ("1796718244.35251", "SIP-209-00003548"):
        write_wav_pcm16(tmp_path / call_id / "mixed.wav", pcm)
    save_manifest(
        "1796718244.35251",
        {
            "caller": "201",
            "connected_line": "209",
            "uniqueid": "1796718244.35251",
            "started_at": "2026-12-08T08:24:34.732903+00:00",
        },
    )
    save_manifest(
        "SIP-209-00003548",
        {
            "caller": "",
            "connected_line": "",
            "uniqueid": "SIP-209-00003548",
            "started_at": "2026-12-08T08:24:34.751399+00:00",
        },
    )
    decision = collapse_saved_bridge("SIP-209-00003548")
    assert decision == {"keep": "1796718244.35251", "drop": "SIP-209-00003548"}
    # A different recording in the same moment stays its own call.
    other = (rng.standard_normal(16_000 * 3) * 4000).astype("<i2").tobytes()
    write_wav_pcm16(tmp_path / "other" / "mixed.wav", other)
    save_manifest(
        "other",
        {
            "caller": "203",
            "connected_line": "204",
            "uniqueid": "1796718244.99999",
            "started_at": "2026-12-08T08:24:35.000000+00:00",
        },
    )
    assert collapse_saved_bridge("other") is None


def test_call_list_shows_one_card_for_an_internal_bridge():
    shared = "נציג: אני בטיחה. מה\nלקוח: אה, טוב, תחזרו אליי אחרי זה."
    swapped = "לקוח: אני בטיחה. מה\nנציג: אה, טוב, תחזרו אליי אחרי זה."
    # Real ASR splits turns differently on each MixMonitor leg.
    split_a = (
        "נציג: בעוד עשרה דקות הוא עולה. עשרה דקות? כן.\n"
        "לקוח: זה יהיה אחרי וחצי. יפה. הוא אמר חמש"
    )
    split_b = (
        "לקוח: בעוד עשרה דקות הוא עולה.\n"
        "נציג: כן.\n"
        "נציג: עשרה דקות. נו, זה יהיה אחרי וחצי. יפה."
    )
    rows = [
        {
            "id": "SIP-209-00003548",
            "extension": "209",
            "source_phone": "",
            "uniqueid": "SIP-209-00003548",
            "customer_name": "לקוח לא מזוהה",
            "transcript": swapped,
            "started_at": "2026-12-08T08:24:34.751399+00:00",
        },
        {
            "id": "1796718244.35251",
            "extension": "201",
            "source_phone": "201",
            "uniqueid": "1796718244.35251",
            "customer_name": "משה",
            "transcript": shared,
            "started_at": "2026-12-08T08:24:34.732903+00:00",
        },
        {
            "id": "SIP-209-00003697",
            "extension": "209",
            "source_phone": "",
            "uniqueid": "SIP-209-00003697",
            "customer_name": "לקוח לא מזוהה",
            "transcript": split_a,
            "started_at": "2026-12-09T15:23:24.992391+00:00",
        },
        {
            "id": "1796829801.36071",
            "extension": "207",
            "source_phone": "209",
            "uniqueid": "1796829801.36071",
            "customer_name": "",
            "transcript": split_b,
            "started_at": "2026-12-09T15:23:24.985412+00:00",
        },
        {
            "id": "external",
            "extension": "202",
            "source_phone": "0509511301",
            "uniqueid": "1796718300.1",
            "customer_name": "אופק",
            "transcript": shared,
            "started_at": "2026-12-08T08:24:40.000000+00:00",
        },
    ]
    kept = collapse_duplicate_calls(rows)
    assert [row["id"] for row in kept] == [
        "1796718244.35251",
        "1796829801.36071",
        "external",
    ]
