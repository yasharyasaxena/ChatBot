"""Agent tools for ranked child search and on-demand parent lookup."""
import asyncio
import logging

from langchain_core.tools import tool

from pdf.chunking import get_parents, search_by_mode
from pdf.retrieval_config import TOP_K


@tool(response_format="content_and_artifact")
async def search_child_chunks(query: str, limit: int = TOP_K) -> tuple[str, list]:
    """Search relevant child passages. Omit limit to use the configured candidate count."""
    try:
        results = await search_by_mode(query, limit)
    except Exception:
        logging.exception("Child retrieval failed")
        return "RETRIEVAL_ERROR: Search unavailable", []
    if not results:
        return "NO_RELEVANT_CHUNKS", []
    return "\n\n".join(
        f"Parent ID: {doc.metadata['parent_id']}\n"
        f"File Name: {doc.metadata.get('source', '')}\n"
        f"Content: {doc.page_content.strip()}"
        for doc in results
    ), results


@tool
async def retrieve_parent_chunks(parent_id: str) -> str:
    """Retrieve the full parent for one parent ID returned by search."""
    data = await asyncio.to_thread(get_parents().find_one, {"_id": parent_id})
    if not data:
        return "NO_PARENT_DOCUMENT"
    return (
        f"Parent ID: {parent_id}\n"
        f"File Name: {data.get('metadata', {}).get('source', 'unknown')}\n"
        f"Content: {data['page_content'].strip()}"
    )
