import json
import os
from langchain_core.tools import tool
from pdf.chunking import child_vector_store, PARENT_STORE_PATH
from llm.config import llm
from langchain_core.messages import HumanMessage, ToolMessage
import aiofiles

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        if args and callable(args[0]) and not kwargs:
            return args[0]

        def _decorator(func):
            return func

        return _decorator

@tool
@traceable(run_type="tool", name="tool.search_child_chunks")
async def search_child_chunks(query: str, limit: int) -> str:
    """Search for the top K most relevant child chunks.

    Args:
        query: Search query string
        limit: Maximum number of results to return
    """
    try:
        print(f"[DEBUG] search_child_chunks called with query={query!r} limit={limit}")
        results = child_vector_store.similarity_search(query, k=limit, score_threshold=0.3)
        if not results:
            print("[DEBUG] No relevant child chunks found")
            return "NO_RELEVANT_CHUNKS"

        print(f"[DEBUG] Found {len(results)} child chunks")
        return "\n\n".join([
            f"Parent ID: {doc.metadata.get('parent_id', '')}\n"
            f"File Name: {doc.metadata.get('source', '')}\n"
            f"Content: {doc.page_content.strip()}"
            for doc in results
        ])

    except Exception as e:
        print(f"[ERROR] search_child_chunks exception: {e}")
        return f"RETRIEVAL_ERROR: {str(e)}"

@tool
@traceable(run_type="tool", name="tool.retrieve_parent_chunks")
async def retrieve_parent_chunks(parent_id: str) -> str:
    """Retrieve full parent chunks by their IDs.

    Args:
        parent_id: Parent chunk ID to retrieve
    """
    file_name = parent_id if parent_id.lower().endswith(".json") else f"{parent_id}.json"
    path = os.path.join(PARENT_STORE_PATH, file_name)

    if not os.path.exists(path):
        print(f"[DEBUG] Parent file not found at {path}")
        return "NO_PARENT_DOCUMENT"

    async with aiofiles.open(path, "r", encoding="utf-8") as f:
        data = await json.load(f)

    print(f"[DEBUG] Loaded parent document {file_name} (source={data.get('metadata', {}).get('source')})")

    return (
        f"Parent ID: {parent_id}\n"
        f"File Name: {data.get('metadata', {}).get('source', 'unknown')}\n"
        f"Content: {data.get('page_content', '').strip()}"
    )

if __name__ == "__main__":
    # query = "What are the technical requirements for the project?"
    # print(search_child_chunks(query, limit=3))

    # parent_id = "Pharmacy-HiringAssignment-SwasthiQ_parent_0"
    # print(retrieve_parent_chunks(parent_id))
    messages = [
        HumanMessage("What are the technical requirements?")
    ]

    # Step 1: LLM decides tool
    ai_msg = llm.bind_tools([search_child_chunks, retrieve_parent_chunks]).invoke(messages)

    # Step 2: Execute tool
    tool_call = ai_msg.tool_calls[0]

    tool_result = search_child_chunks.invoke(tool_call["args"])

    # Step 3: Return tool output to model
    messages.extend([
        ai_msg,
        ToolMessage(
            content=str(tool_result),
            tool_call_id=tool_call["id"]
        )
    ])

    # Step 4: Final answer
    final = llm.bind_tools([search_child_chunks, retrieve_parent_chunks]).invoke(messages)

    if final.tool_calls:
        print("Model requested another tool call, which should not happen in this test.")
        print("Tool calls:", final.tool_calls)
    else:
        print(final.content[0]['text'])