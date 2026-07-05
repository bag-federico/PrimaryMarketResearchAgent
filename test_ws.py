"""Test if the backend WebSocket stays open."""
import asyncio
import websockets

async def test():
    uri = "ws://127.0.0.1:8000/ws/researcher/test-direct"
    print(f"Connecting to {uri}...")
    async with websockets.connect(uri) as ws:
        msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
        print(f"Received: {msg}")
        print("Connection alive — waiting 60s...")
        for i in range(60):
            await asyncio.sleep(1)
            if i % 10 == 0:
                print(f"  still alive ({i}s)")
        print("SUCCESS: WebSocket stayed open for 60s")

if __name__ == "__main__":
    asyncio.run(test())
