from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

allMssg = {"history": []}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            allMssg["history"].append(data)
            print(f"Received message: {data}")
            await websocket.send_text("Message history")
            for i, mssg in enumerate(allMssg["history"]):
                await websocket.send_text(f"[{i}]: {mssg}")
    except WebSocketDisconnect:
        print("WebSocket disconnected cleanly")