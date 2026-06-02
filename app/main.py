import uuid
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pymongo import MongoClient
from langgraph.checkpoint.mongodb import MongoDBSaver

from agent.graph import build_graph
from dotenv import load_dotenv
load_dotenv()

MONGODB_URI = os.environ["MONGODB_URI"]
MONGODB_DB  = os.environ.get("MONGODB_DB", "chatbot_checkpoints")

agent_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_graph

    mongo_client = MongoClient(MONGODB_URI)

    checkpointer = MongoDBSaver(
        client=mongo_client,
        db_name=MONGODB_DB,
    )

    agent_graph = build_graph(checkpointer)
    print(f"Agent graph compiled with MongoDB checkpointer (db={MONGODB_DB}).")

    yield

    mongo_client.close()
    print("MongoDB connection closed.")


app = FastAPI(title="RAG Chatbot", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/session/new")
def new_session():
    return {"session_id": str(uuid.uuid4())}


@app.websocket("/ws/{session_id}")
async def chat(websocket: WebSocket, session_id: str):
    await websocket.accept()
    config = {"configurable": {"thread_id": session_id}}
    awaiting_clarification = False

    try:
        while True:
            raw = await websocket.receive_text()

            try:
                user_text = json.loads(raw).get("message", "").strip()
            except json.JSONDecodeError:
                user_text = raw.strip()

            if not user_text:
                continue

            if awaiting_clarification:
                await agent_graph.aupdate_state(
                    config,
                    {"messages": [HumanMessage(content=user_text)]},
                    as_node="request_clarification",
                )
                invoke_input = None
                awaiting_clarification = False
            else:
                invoke_input = {
                    "messages": [HumanMessage(content=user_text)],
                    "originalQuery": user_text,
                }

            await websocket.send_text(json.dumps({"type": "start"}))

            final_answer = ""

            stream = agent_graph.astream_events(
                invoke_input, config=config, version="v2"
            )

            async for event in await stream:
                print(f"[{session_id}] Event received: {event}")
                kind = event["event"]
                name = event.get("name", "")

                print(f"[{session_id}] Event: {kind} (name={name})")

                if kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"].content
                    if chunk:
                        await websocket.send_text(
                            json.dumps({"type": "token", "content": chunk})
                        )

                elif kind == "on_chain_end" and name == "request_clarification":
                    awaiting_clarification = True

                elif kind == "on_chain_end" and name == "aggregate_answers":
                    msgs = event["data"].get("output", {}).get("messages", [])
                    if msgs:
                        final_answer = msgs[-1].content

            if stream.interrupted:
                await websocket.send_text(json.dumps({"type": "clarification_needed"}))
            else:
                await websocket.send_text(
                    json.dumps({"type": "end", "final": final_answer})
                )

    except WebSocketDisconnect:
        print(f"[{session_id}] disconnected.")
    except Exception as e:
        print(f"[{session_id}] error: {e!r}")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
        except Exception:
            pass