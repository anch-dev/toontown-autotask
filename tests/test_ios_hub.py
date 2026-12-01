"""End-to-end tests for the authenticated iPhone LAN bridge."""
from __future__ import annotations

import asyncio
import time

import aiohttp
import cv2
import numpy as np
import pytest

from ttbot.remote.ios_hub import IOSDeviceHub


def test_bridge_authenticates_streams_frames_and_returns_input():
    async def scenario():
        hub = IOSDeviceHub(host="127.0.0.1", port=0, token="test-pairing-token").start()
        session = aiohttp.ClientSession()
        ws = None
        try:
            url = f"ws://127.0.0.1:{hub.bound_port}/device?token=test-pairing-token"
            ws = await session.ws_connect(url, heartbeat=20)
            await ws.send_json({"type": "frameMeta", "width": 400, "height": 300})
            frame = np.zeros((300, 400, 3), dtype=np.uint8)
            ok, encoded = cv2.imencode(".jpg", frame)
            assert ok
            await ws.send_bytes(encoded.tobytes())

            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if hub.connected:
                    try:
                        received, stamp = hub.latest_frame()
                        if stamp is not None:
                            break
                    except RuntimeError:
                        pass
                await asyncio.sleep(0.02)
            else:
                pytest.fail("bridge did not publish the streamed iPhone frame")

            assert received.shape == (300, 400, 3)
            assert hub.coordinate_size() == (400, 300)
            hub.send({"type": "input", "action": "keyDown", "key": "ArrowUp"})
            command = await asyncio.wait_for(ws.receive_json(), timeout=2)
            assert command == {
                "type": "input",
                "action": "keyDown",
                "key": "ArrowUp",
            }
        finally:
            if ws is not None:
                await ws.close()
            await session.close()
            hub.close()

    asyncio.run(scenario())


def test_bridge_rejects_invalid_pairing_token():
    async def scenario():
        hub = IOSDeviceHub(host="127.0.0.1", port=0, token="correct-token").start()
        try:
            async with aiohttp.ClientSession() as session:
                with pytest.raises(aiohttp.WSServerHandshakeError) as error:
                    await session.ws_connect(
                        f"ws://127.0.0.1:{hub.bound_port}/device?token=wrong-token"
                    )
                assert error.value.status == 401
        finally:
            hub.close()

    asyncio.run(scenario())
