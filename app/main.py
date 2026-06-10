import uuid
import json
import os
import time
import logging
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
from pymongo import MongoClient
from langgraph.checkpoint.mongodb import MongoDBSaver

from agent.graph import build_graph
from dotenv import load_dotenv
load_dotenv()

message_counts = defaultdict(list)
def is_rate_limited(session_id: str, limit=10, window=60) -> bool:
    now = time.time()
    timestamps = message_counts[session_id]
    message_counts[session_id] = [t for t in timestamps if now - t < window]
    if len(message_counts[session_id]) >= limit:
        return True
    message_counts[session_id].append(now)
    return False

active_connections: dict[str, set[str]] = defaultdict(set)
MAX_CONNECTIONS_PER_IP = 5

logging.getLogger("langchain_core").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] : %(message)s')

if "LANGSMITH_TRACING_V2" not in os.environ:
    if "LANGSMITH_TRACING" in os.environ:
        os.environ["LANGSMITH_TRACING_V2"] = os.environ["LANGSMITH_TRACING"]
    elif "LANGCHAIN_TRACING_V2" in os.environ:
        os.environ["LANGSMITH_TRACING_V2"] = os.environ["LANGCHAIN_TRACING_V2"]

MONGODB_URI = os.environ["MONGODB_URI"]
MONGODB_DB  = os.environ.get("MONGODB_DB", "chatbot_checkpoints")

agent_graph = None
STATUS_MESSAGES = {
    "summarize_history": "Analyzing conversation history...",
    "rewrite_query": "Understanding your question...",
    "orchestrator": "Evaluating data requirements...",
    "search_child_chunks": "Searching knowledge base...",
    "retrieve_parent_chunks": "Reading document context...",
    "compress_context": "Synthesizing retrieved information...",
    "fallback_response": "Drafting alternative response...",
    "collect_answer": "Drafting answer...",
    "aggregate_answers": "Finalizing response..."
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_graph

    mongo_client = MongoClient(MONGODB_URI)

    checkpointer = MongoDBSaver(
        client=mongo_client,
        db_name=MONGODB_DB,
    )

    agent_graph = build_graph(checkpointer)
    logging.info(f"Agent graph compiled with MongoDB checkpointer (db={MONGODB_DB}).")

    yield

    mongo_client.close()
    logging.info("MongoDB connection closed.")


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
    client_ip = websocket.client.host
    
    if len(active_connections[client_ip]) >= MAX_CONNECTIONS_PER_IP:
        await websocket.close(code=1008, reason="Too many connections")
        return
    
    active_connections[client_ip].add(session_id)
    await websocket.accept()
    config = {
        "configurable": {"thread_id": session_id},
        "run_name": "chatbot.websocket_session",
        "tags": ["chatbot", "websocket"],
        "metadata": {
            "session_id": session_id,
            "transport": "websocket",
        },
    }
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

            if is_rate_limited(session_id):
                logging.warning(f"[{session_id}] Rate limit exceeded.")
                await websocket.send_text(json.dumps({"type": "error", "message": "Rate limit exceeded. Please wait before sending more messages."}))
                continue

            if awaiting_clarification:
                logging.info(f"[{session_id}] Updating state with clarification: {user_text}")
                await agent_graph.aupdate_state(
                    config,
                    {"messages": [HumanMessage(content=user_text)]},
                    as_node="request_clarification",
                )
                invoke_input = None
                awaiting_clarification = False
            else:
                logging.info(f"[{session_id}] Received message: {user_text}")
                invoke_input = {
                    "messages": [HumanMessage(content=user_text)],
                    "originalQuery": user_text,
                }

            await websocket.send_text(json.dumps({"type": "start"}))

            final_answer = ""

            async for event in agent_graph.astream_events(
                invoke_input, config=config, version="v2"
            ):
                kind = event["event"]
                name = event.get("name", "")

                if kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"].content
                    if chunk:
                        await websocket.send_text(
                            json.dumps({"type": "token", "content": chunk, "node": event["metadata"]["langgraph_node"]})
                        )
                
                elif kind in ["on_chain_start", "on_tool_start"]:
                    if name in STATUS_MESSAGES:
                        await websocket.send_text(
                            json.dumps({"type": "status", "message": STATUS_MESSAGES[name], "node": name})
                        )

                elif kind == "on_chain_end" and name == "aggregate_answers":
                    msgs = event["data"].get("output", {}).get("messages", [])
                    if msgs:
                        final_answer = msgs[-1].content

            current_state = await agent_graph.aget_state(config)

            if current_state.next and "request_clarification" in current_state.next:
                awaiting_clarification = True
                
                clarification_msg = current_state.values["messages"][-1].content
                
                logging.info(f"[{session_id}] Requesting clarification: {clarification_msg}")
                await websocket.send_text(json.dumps({
                    "type": "clarification_needed",
                    "message": clarification_msg,
                }))
            else:
                last_msg = current_state.values["messages"][-1]
                logging.info(f"[{session_id}] Final answer generated!")
                if hasattr(last_msg, "additional_kwargs") and last_msg.additional_kwargs.get("is_in_domain") is False:
                    final_answer = last_msg.content
                    await websocket.send_text(json.dumps({"type": "token", "content": final_answer}))
                await websocket.send_text(
                    json.dumps({"type": "end", "final": final_answer})
                )

    except WebSocketDisconnect:
        logging.info(f"[{session_id}] disconnected.")
    except Exception as e:
        logging.error(f"[{session_id}] error: {e!r}")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
        except Exception:
            logging.error(f"[{session_id}] Failed to send error message.")
    finally:
        active_connections[client_ip].discard(session_id)
        if not active_connections[client_ip]:
            del active_connections[client_ip]