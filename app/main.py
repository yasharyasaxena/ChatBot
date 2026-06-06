from datetime import datetime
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

def make_serializable(obj):
    if hasattr(obj, "model_dump"):  # Pydantic v2
        return make_serializable(obj.model_dump())

    if hasattr(obj, "dict"):  # Pydantic v1
        return make_serializable(obj.dict())

    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [make_serializable(v) for v in obj]

    if isinstance(obj, (datetime, uuid.UUID)):
        return str(obj)

    return obj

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

            async for event in agent_graph.astream_events(
                invoke_input, config=config, version="v2"
            ):
                kind = event["event"]
                name = event.get("name", "")

                # 1. STREAM TOKENS
                if kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"].content
                    if chunk:
                        await websocket.send_text(
                            json.dumps({"type": "token", "content": chunk, "node": event["metadata"]["langgraph_node"]})
                        )
                
                # 2. STREAM AGENT STATUS UPDATES
                elif kind in ["on_chain_start", "on_tool_start"]:
                    if name in STATUS_MESSAGES:
                        await websocket.send_text(
                            json.dumps({"type": "status", "message": STATUS_MESSAGES[name], "node": name})
                        )

                # 3. HANDLE CLARIFICATION INTERRUPTIONS
                # elif kind == "on_chain_end" and name == "request_clarification":
                #     awaiting_clarification = True

                # 4. CAPTURE FINAL OUTPUT (Optional, if you need it for fallback/logging)
                elif kind == "on_chain_end" and name == "aggregate_answers":
                    msgs = event["data"].get("output", {}).get("messages", [])
                    if msgs:
                        final_answer = msgs[-1].content

            current_state = await agent_graph.aget_state(config)

            # Check if LangGraph paused the graph at our interrupt node
            if current_state.next and "request_clarification" in current_state.next:
                awaiting_clarification = True
                
                # Grab the clarification question generated by rewrite_query
                clarification_msg = current_state.values["messages"][-1].content
                
                await websocket.send_text(json.dumps({
                    "type": "clarification_needed",
                    "message": clarification_msg  # Send this so the frontend can display it!
                }))
            else:
                last_msg = current_state.values["messages"][-1]
                if hasattr(last_msg, "additional_kwargs") and last_msg.additional_kwargs.get("is_in_domain") is False:
                    final_answer = last_msg.content
                    await websocket.send_text(json.dumps({"type": "token", "content": final_answer}))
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