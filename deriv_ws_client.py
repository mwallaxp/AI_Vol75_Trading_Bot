import json
import websockets
import asyncio

class DerivWSClient:
    def __init__(self, app_id: int, token: str):
        self.app_id = app_id
        self.token = token
        self.ws = None

    async def connect(self):
        uri = f"wss://ws.derivws.com/websockets/v3?app_id={self.app_id}"
        self.ws = await websockets.connect(uri)
        await self.authorize()

    async def authorize(self):
        await self.send({
            "authorize": self.token
        })
        response = await self.receive()
        if "error" in response:
            raise RuntimeError(response["error"]["message"])

    async def send(self, payload: dict):
        await self.ws.send(json.dumps(payload))

    async def receive(self) -> dict:
        return json.loads(await self.ws.recv())

    async def get_tick(self, symbol: str) -> float:
        await self.send({
            "ticks": symbol,
            "subscribe": 1
        })
        data = await self.receive()
        return float(data["tick"]["quote"])

    async def proposal(self, payload: dict) -> dict:
        payload["proposal"] = 1
        await self.send(payload)
        return await self.receive()

    async def buy(self, proposal_id: str, price: float) -> dict:
        await self.send({
            "buy": proposal_id,
            "price": price
        })
        return await self.receive()

    async def close(self):
        if self.ws:
            await self.ws.close()
