"""Test WebSocket directly against backend, no Vite proxy."""
import asyncio
import websockets

async def test():
    uri = "ws://127.0.0.1:8000/ws/researcher/test-direct"
    print(f"Connecting directly to backend: {uri}")
    try:
        async with websockets.connect(uri) as ws:
            msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
            print(f"Received: {msg}")
            print("Waiting 30s to check stability...")
            for i in range(30):
                await asyncio.sleep(1)
                if i % 10 == 0:
                    print(f"  alive ({i}s)")
            print("SUCCESS: 30s stable")
    except Exception as e:
        print(f"FAILED: {e}")

if __name__ == "__main__":
    asyncio.run(test())
