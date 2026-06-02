## LangSmith Tracing

This project is now instrumented for step-level LangSmith traces.

### What gets traced

- Every graph node in `agent/nodes.py` as an individual run.
- Routing decisions (`route_after_rewrite`, `route_after_orchestrator_call`, `should_compress_context`).
- Tool calls in `tools/tools.py` (`search_child_chunks`, `retrieve_parent_chunks`).
- LLM prompt/response calls triggered inside nodes (captured by LangChain/LangGraph tracing).

For each step run, LangSmith records:

- Input state (serialized)
- Output update/result (serialized)
- Nested runs for prompt/model calls and tool invocations

### Required environment variables

Set these in your `.env` file:

- `LANGSMITH_API_KEY`
- `LANGSMITH_PROJECT` (example: `Chatbot`)
- `LANGSMITH_ENDPOINT` (default: `https://api.smith.langchain.com`)
- `LANGSMITH_TRACING=true`

The app also maps `LANGSMITH_TRACING` to `LANGSMITH_TRACING_V2` automatically at startup for SDK compatibility.

### How to view traces

1. Start the FastAPI server.
2. Open a chat session and send messages through websocket.
3. Open LangSmith and filter by project.
4. Inspect run tree:
   - Root run name: `chatbot.websocket_session`
   - Node runs: `node.*`, `route.*`, `util.*`
   - Tool runs: `tool.*`

Trace metadata includes:

- `session_id`
- `transport=websocket`
- tags: `chatbot`, `websocket`
