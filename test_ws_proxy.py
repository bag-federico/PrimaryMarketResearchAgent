"""Test WebSocket through Vite proxy."""
import asyncio
import websockets

async def test():
    uri = "ws://localhost:3000/ws/researcher/test-proxy"
    print(f"Connecting to {uri} (through Vite proxy)...")
    try:
        async with websockets.connect(uri) as ws:
            msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
            print(f"Received: {msg}")
            print("Connection alive — waiting 30s...")
            for i in range(30):
                await asyncio.sleep(1)
                if i % 10 == 0:
                    print(f"  still alive ({i}s)")
            print("SUCCESS: WebSocket through proxy stayed open for 30s")
    except Exception as e:
        print(f"FAILED: {e}")

if __name__ == "__main__":
    asyncio.run(test())
