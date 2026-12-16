import uuid
import json
import os
import time
import logging
from collections import defaultdict
from contextlib import asynccontextmanager

import modal
from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage
from pymongo import MongoClient
from langgraph.checkpoint.mongodb import MongoDBSaver

from agent.graph import build_graph
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

API_KEY = os.environ.get("ADMIN_API_KEY")
api_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)

def require_admin(key: str = Security(api_key_header)):
    if not key or key != API_KEY:
        raise HTTPException(status_code=403, detail="Forbidden")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install_from_pyproject("pyproject.toml")
    .run_commands(
        "python -c \"from docling.document_converter import DocumentConverter; DocumentConverter()\""
    )
    .add_local_python_source("agent", "llm", "pdf", "qdrant", "tools")
)

app = modal.App("rag-chatbot", image=image)


message_counts: dict[str, list] = defaultdict(list)
ingest_counts:  dict[str, list] = defaultdict(list)
session_counts: dict[str, list] = defaultdict(list)

def _check_limit(store: dict, key: str, limit: int, window: int, cost: int = 1) -> bool:
    now = time.time()
    store[key] = [t for t in store[key] if now - t < window]
    if len(store[key]) + cost > limit:
        return True
    store[key].extend([now] * cost)
    return False

def is_message_rate_limited(session_id: str)    -> bool: return _check_limit(message_counts, session_id, limit=10, window=60)
def is_session_rate_limited(ip: str)            -> bool: return _check_limit(session_counts, ip, limit=30, window=3600)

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
    "summarize_history":    "Analyzing conversation history...",
    "rewrite_query":        "Understanding your question...",
    "orchestrator":         "Evaluating data requirements...",
    "search_child_chunks":  "Searching knowledge base...",
    "retrieve_parent_chunks": "Reading document context...",
    "compress_context":     "Synthesizing retrieved information...",
    "fallback_response":    "Drafting alternative response...",
    "collect_answer":       "Drafting answer...",
    "aggregate_answers":    "Finalizing response...",
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_graph
    mongo_client = MongoClient(MONGODB_URI)
    checkpointer = MongoDBSaver(client=mongo_client, db_name=MONGODB_DB)
    agent_graph = build_graph(checkpointer)
    logging.info(f"Agent graph compiled with MongoDB checkpointer (db={MONGODB_DB}).")
    yield
    mongo_client.close()
    logging.info("MongoDB connection closed.")

web_app = FastAPI(title="RAG Chatbot", lifespan=lifespan)

web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

@web_app.get("/health")
def health():
    return {"status": "ok"}

@web_app.get("/session/new")
def new_session(request: Request):
    client_ip = request.client.host
    if is_session_rate_limited(client_ip):
        return JSONResponse(status_code=429, content={"error": "Too many session requests. Try again later."})
    return {"session_id": str(uuid.uuid4())}

@web_app.post("/ingest")
async def ingest(request: Request, files: list[UploadFile] = File(...)):
    client_ip = request.client.host

    valid_files = [f for f in files if f.filename.lower().endswith(".pdf")]

    if _check_limit(ingest_counts, client_ip, limit=20, window=3600, cost=len(valid_files)):
        return JSONResponse(status_code=429, content={"error": f"Ingestion rate limit exceeded. This batch requires {len(valid_files)} slots."})

    results = []
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            results.append({"filename": file.filename, "status": "skipped", "reason": "not a PDF"})
            continue

        pdf_bytes = await file.read()
        await ingest_document.spawn.aio(pdf_bytes, file.filename)
        logging.info(f"[ingest] Queued {file.filename} for processing from {client_ip}")
        results.append({"filename": file.filename, "status": "processing"})

    return {"results": results}


@web_app.delete("/document/{doc_stem}")
async def delete_document(doc_stem: str, request: Request, _=Depends(require_admin)):
    """Remove a document's chunks from Qdrant and MongoDB by its stem (filename without .pdf)."""
    from pdf.chunking import get_vector_store, get_parents
    from qdrant_client.http import models as qmodels

    source_name = f"{doc_stem}.pdf"
    try:
        child_vector_store = get_vector_store()
        child_vector_store.client.delete(
            collection_name=child_vector_store.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[qmodels.FieldCondition(
                        key="metadata.source",
                        match=qmodels.MatchValue(value=source_name)
                    )]
                )
            )
        )
        result = get_parents().delete_many({"metadata.source": source_name})
        logging.info(f"[delete] Removed {result.deleted_count} parent chunks for {source_name}")
        return {"status": "deleted", "document": source_name, "parent_chunks_removed": result.deleted_count}
    except Exception as e:
        logging.error(f"[delete] Failed to delete {source_name}: {e!r}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@web_app.get("/documents")
def list_documents(_=Depends(require_admin)):
    """List all indexed documents by inspecting unique sources in MongoDB parent chunks."""
    from pdf.chunking import get_parents
    try:
        sources = get_parents().distinct("metadata.source")
        return {"documents": sorted(sources)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@web_app.get("/document/{doc_stem}/status")
def document_status(doc_stem: str):
    from pdf.chunking import get_parents
    source_name = f"{doc_stem}.pdf"
    count = get_parents().count_documents({"metadata.source": source_name})
    return {"document": source_name, "indexed": count > 0}

@web_app.websocket("/ws/{session_id}")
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
        "metadata": {"session_id": session_id, "transport": "websocket"},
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

            if is_message_rate_limited(session_id):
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

            async for event in agent_graph.astream_events(invoke_input, config=config, version="v2"):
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
                await websocket.send_text(json.dumps({"type": "end", "final": final_answer}))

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


@app.function(image=image, timeout=600, memory=4096, secrets=[modal.Secret.from_name("rag-chatbot-secrets")])
def ingest_document(pdf_bytes: bytes, filename: str):
    import tempfile, os
    from pdf.extract import pdf_to_markdown
    from pdf.chunking import index_documents

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = os.path.join(tmpdir, filename)
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)

        md_dir = os.path.join(tmpdir, "markdown_files")
        os.makedirs(md_dir, exist_ok=True)
        pdf_to_markdown(tmpdir, md_dir)
        index_documents(md_dir)
        logging.info(f"[ingest_document] Finished processing {filename}")
        

@app.function(
    image=image,
    min_containers=1,
    secrets=[modal.Secret.from_name("rag-chatbot-secrets")],
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def fastapi_app():
    return web_app