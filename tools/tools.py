import os
from langchain_core.tools import tool
from pdf.chunking import child_vector_store
from llm.config import llm
from langchain_core.messages import HumanMessage, ToolMessage
from pymongo import MongoClient

mongo_client = MongoClient(os.getenv("MONGODB_URI"))
parent_collection = mongo_client[os.getenv("MONGODB_DB", "chatbot_checkpoints")]["parent_chunks"]

@tool
async def search_child_chunks(query: str, limit: int = 3) -> str:
    """Search for the top K most relevant child chunks.

    Args:
        query: Search query string
        limit: Maximum number of results to return
    """
    try:
        print(f"[DEBUG] search_child_chunks called with query={query!r} limit={limit}")
        results = await child_vector_store.asimilarity_search(query, k=limit, score_threshold=0.3)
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
async def retrieve_parent_chunks(parent_id: str) -> str:
    """Retrieve full parent chunks by their IDs.

    Args:
        parent_id: Parent chunk ID to retrieve
    """
    data = parent_collection.find_one({"_id": parent_id})

    if not data:
        print(f"[DEBUG] Parent chunk not found: {parent_id}")
        return "NO_PARENT_DOCUMENT"

    print(f"[DEBUG] Loaded parent chunk {parent_id} (source={data.get('metadata', {}).get('source')})")

    raw_content = data.get("page_content", "").strip()
    truncated_content = raw_content[:3000] + ("...\n[CONTENT TRUNCATED]" if len(raw_content) > 3000 else "")

    return (
        f"Parent ID: {parent_id}\n"
        f"File Name: {data.get('metadata', {}).get('source', 'unknown')}\n"
        f"Content: {truncated_content}"
    )


if __name__ == "__main__":
    import asyncio
    
    async def main():
        messages = [
            HumanMessage("What are the technical requirements?")
        ]

        # Step 1: LLM decides tool
        ai_msg = await llm.bind_tools([search_child_chunks, retrieve_parent_chunks]).ainvoke(messages)

        # Step 2: Execute tool
        if ai_msg.tool_calls:
            tool_call = ai_msg.tool_calls[0]
            
            # Use appropriate tool based on name
            if tool_call["name"] == "search_child_chunks":
                tool_result = await search_child_chunks.ainvoke(tool_call["args"])
            else:
                tool_result = await retrieve_parent_chunks.ainvoke(tool_call["args"])

            # Step 3: Return tool output to model
            messages.extend([
                ai_msg,
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            ])

            # Step 4: Final answer
            final = await llm.bind_tools([search_child_chunks, retrieve_parent_chunks]).ainvoke(messages)

            if final.tool_calls:
                print("Model requested another tool call, which should not happen in this test.")
                print("Tool calls:", final.tool_calls)
            else:
                print(final.content)
        else:
            print("No tool calls generated.")

    asyncio.run(main())