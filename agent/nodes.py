from langgraph.types import Send, Command
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, RemoveMessage, ToolMessage
from typing import Any, Callable, Literal, Set
from agent.prompts import (
    get_conversation_summary_prompt,
    get_rewrite_query_prompt,
    get_orchestrator_prompt,
    get_fallback_response_prompt,
    get_context_compression_prompt,
    get_aggregation_prompt
)
from tools.tools import search_child_chunks, retrieve_parent_chunks
from llm.config import llm, utility_llm
from agent.states import State, AgentState, QueryAnalysis
import tiktoken
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        if args and callable(args[0]) and not kwargs:
            return args[0]

        def _decorator(func: Callable):
            return func

        return _decorator

MAX_TOOL_CALLS = 5
MAX_ITERATIONS = 7
BASE_TOKEN_THRESHOLD = 2000
TOKEN_GROWTH_FACTOR = 0.9
TOKEN_LIMIT_FOR_RAW = 1000

llm_with_tools = llm.bind_tools([search_child_chunks, retrieve_parent_chunks])


def _safe_serialize(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, set):
        return sorted(_safe_serialize(v) for v in value)
    if isinstance(value, list):
        return [_safe_serialize(v) for v in value]
    if isinstance(value, tuple):
        return [_safe_serialize(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe_serialize(v) for k, v in value.items()}
    if isinstance(value, (HumanMessage, AIMessage, SystemMessage, ToolMessage, RemoveMessage)):
        serialized = {
            "message_type": value.__class__.__name__,
            "content": getattr(value, "content", ""),
        }
        tool_calls = getattr(value, "tool_calls", None)
        if tool_calls:
            serialized["tool_calls"] = _safe_serialize(tool_calls)
        msg_name = getattr(value, "name", None)
        if msg_name:
            serialized["name"] = msg_name
        msg_id = getattr(value, "id", None)
        if msg_id:
            serialized["id"] = str(msg_id)
        return serialized
    if isinstance(value, Send):
        return {
            "send_to": value.node,
            "arg": _safe_serialize(value.arg),
        }
    if isinstance(value, Command):
        return {
            "goto": getattr(value, "goto", None),
            "update": _safe_serialize(getattr(value, "update", None)),
            "resume": _safe_serialize(getattr(value, "resume", None)),
        }
    if hasattr(value, "model_dump"):
        try:
            return _safe_serialize(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return _safe_serialize(value.dict())
        except Exception:
            pass
    return str(value)


def _trace_inputs(inputs: dict) -> dict:
    return {k: _safe_serialize(v) for k, v in inputs.items()}


def _trace_outputs(outputs: Any) -> dict:
    return {"output": _safe_serialize(outputs)}

@traceable(run_type="chain", name="util.estimate_context_tokens", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def estimate_context_tokens(messages: list) -> int:
    try:
        encoding = tiktoken.encoding_for_model("gpt-4")
    except:
        encoding = tiktoken.get_encoding("cl100k_base")
    return sum(len(encoding.encode(str(msg.content))) for msg in messages if hasattr(msg, 'content') and msg.content)

@traceable(run_type="chain", name="node.summarize_history", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def summarize_history(state: State):
    """Analyzes chat history and decides how to include context.
    
    - If < 4 messages: adds raw conversation history directly to prompt (token-checked)
    - If >= 4 messages: creates a summarized version for efficiency
    
    This ensures LLM always has context while avoiding excessive token usage.
    """
    messages = state["messages"]
    
    # Extract relevant messages (excluding current query and system messages)
    relevant_msgs = [
        msg for msg in messages[:-1]  # Exclude current query
        if isinstance(msg, (HumanMessage, AIMessage)) and not getattr(msg, "tool_calls", None)
    ]
    
    if not relevant_msgs:
        logger.info("No relevant messages to summarize.")
        return {"conversation_summary": ""}
    
    # For fewer than 4 messages, include raw history directly (token-checked)
    if len(messages) < 4:
        conversation = "Recent Conversation History:\n"
        for msg in relevant_msgs:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            conversation += f"{role}: {msg.content}\n"
        
        # Check token count - if too large, summarize anyway
        token_count = await estimate_context_tokens([HumanMessage(content=conversation)])
        
        if token_count <= TOKEN_LIMIT_FOR_RAW:
            logger.info(f"Including raw conversation history with {token_count} tokens.")
            return {"conversation_summary": conversation, "agent_answers": [{"__reset__": True}]}
    
    # For >= 4 messages OR if raw history exceeds token limit: create summary
    conversation = "Conversation history:\n"
    for msg in relevant_msgs[-6:]:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        conversation += f"{role}: {msg.content}\n"

    summary_response = await utility_llm.with_config(temperature=0.2).ainvoke([
        SystemMessage(content=get_conversation_summary_prompt()), 
        HumanMessage(content=conversation)
    ])
    logger.info(f"Generated conversation summary with approx {len(summary_response.content.split())} words.")
    return {"conversation_summary": summary_response.content, "agent_answers": [{"__reset__": True}]}

@traceable(run_type="chain", name="node.rewrite_query", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def rewrite_query(state: State):
    """Analyzes user query and rewrites it for clarity, optionally using conversation context.
    
    - If question is clear: returns rewritten questions (or original if no rewrite needed)
    - If unclear: returns a clarification prompt for human input
    """
    last_message = state["messages"][-1]
    conversation_summary = state.get("conversation_summary", "").strip()

    # Only include context if it's substantive (not empty from few messages)
    context_section = ""
    if conversation_summary:
        context_section = f"Conversation Context:\n{conversation_summary}\n"
    context_section += f"User Query:\n{last_message.content}\n"

    llm_with_structure = llm.with_config(temperature=0.1).with_structured_output(QueryAnalysis)
    try:
        response = await llm_with_structure.ainvoke([
            SystemMessage(content=get_rewrite_query_prompt()),
            HumanMessage(content=context_section),
        ])
    except OutputParserException:
        logger.warning("Could not parse query rewrite. Using the original question.")
        response = QueryAnalysis(is_clear=True)

    rewritten_questions = [q.strip() for q in response.questions if q and q.strip()]

    if response.is_clear or rewritten_questions:
        questions = rewritten_questions or [last_message.content.strip() or last_message.content]
        delete_all = [RemoveMessage(id=m.id) for m in state["messages"] if not isinstance(m, SystemMessage)]
        return {"questionIsClear": True, "messages": delete_all, "originalQuery": last_message.content, "rewrittenQuestions": questions}

    clarification = response.clarification_needed if response.clarification_needed and len(response.clarification_needed.strip()) > 10 else "I need more information to understand your question."
    
    logger.info(f"Requesting clarification: {clarification}")
    return {"questionIsClear": False, "messages": [AIMessage(content=clarification)]}

@traceable(run_type="chain", name="node.request_clarification", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def request_clarification(state: State):
    """Placeholder node for human-in-the-loop interruption"""
    return {}

@traceable(run_type="chain", name="route.after_rewrite", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def route_after_rewrite(state: State) -> Literal["request_clarification", "agent"]:
    """Route to agent if question is clear, otherwise wait for human input"""
    if not state.get("questionIsClear", False):
        return "request_clarification"
    else:
        return [
                Send("agent", {"question": query, "question_index": idx, "messages": []})
                for idx, query in enumerate(state["rewrittenQuestions"])
            ]

@traceable(run_type="chain", name="node.orchestrator", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def orchestrator(state: AgentState):
    """Main agent logic: decides when to search, retrieve, and answer based on context and tool calls.
    
    Retrieval Flow:
    1. User query → rewrite_query uses SUMMARY + USER PROMPT (query rewriting phase)
    2. Rewritten questions → individual agents for specialized retrieval
    3. Each agent uses REWRITTEN QUESTIONS for search, NOT the original summary
    4. Context is compressed via context_summary for subsequent iterations
    
    Note: The summary+prompt are used for query CLARIFICATION and REWRITING.
    The rewritten questions are used for actual DOCUMENT RETRIEVAL in this agent.
    """
    context_summary = state.get("context_summary", "").strip()
    sys_msg = SystemMessage(content=get_orchestrator_prompt())
    summary_injection = (
        [HumanMessage(content=f"[COMPRESSED CONTEXT FROM PRIOR RESEARCH]\n\n{context_summary}")]
        if context_summary else []
    )
    if not state.get("messages"):
        human_msg = HumanMessage(content=state["question"])
        logger.info(f"Initial agent invocation with question: {state['question']}")
        response = await llm_with_tools.ainvoke([sys_msg] + summary_injection + [human_msg])
        return {"messages": [human_msg, response], "tool_call_count": len(response.tool_calls or []), "iteration_count": 1}

    response = await llm_with_tools.ainvoke([sys_msg] + summary_injection + state["messages"])
    tool_calls = response.tool_calls if hasattr(response, "tool_calls") else []
    logger.info(f"Subsequent agent invocation with messages: {len(state['messages'])}")
    return {"messages": [response], "tool_call_count": len(tool_calls) if tool_calls else 0, "iteration_count": 1}

@traceable(run_type="chain", name="route.after_orchestrator", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def route_after_orchestrator_call(state: AgentState) -> Literal["tools", "fallback_response", "collect_answer"]:
    """Determines next step after agent response: whether to call tools again, fallback, or collect answer."""
    iteration = state.get("iteration_count", 0)
    tool_count = state.get("tool_call_count", 0)

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if not tool_calls:
        return "collect_answer"

    if iteration >= MAX_ITERATIONS or tool_count > MAX_TOOL_CALLS:
        return "fallback_response"

    keys = [retrieval_key(call) for call in tool_calls]
    if all(key in state.get("retrieval_keys", set()) for key in keys):
        logger.info("All requested retrievals have already run. Answering from available evidence.")
        return "fallback_response"

    return "tools"

@traceable(run_type="chain", name="node.fallback_response", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def fallback_response(state: AgentState):
    """Generates a fallback answer using all retrieved information when iteration or tool call limits are reached."""
    seen = set()
    unique_contents = []
    for m in state["messages"]:
        if isinstance(m, ToolMessage) and m.content not in seen:
            unique_contents.append(m.content)
            seen.add(m.content)

    context_summary = state.get("context_summary", "").strip()

    context_parts = []
    if context_summary:
        context_parts.append(f"## Compressed Research Context (from prior iterations)\n\n{context_summary}")
    if unique_contents:
        context_parts.append(
            "## Retrieved Data (current iteration)\n\n" +
            "\n\n".join(f"--- DATA SOURCE {i} ---\n{content}" for i, content in enumerate(unique_contents, 1))
        )

    context_text = "\n\n".join(context_parts) if context_parts else "No data was retrieved from the documents."

    prompt_content = (
        f"USER QUERY: {state.get('question')}\n\n"
        f"{context_text}\n\n"
        f"INSTRUCTION:\nProvide the best possible answer using only the data above."
    )
    logger.info(f"Generating fallback response with context length: {len(context_text.split())} words.")
    response = await llm.ainvoke([SystemMessage(content=get_fallback_response_prompt()), HumanMessage(content=prompt_content)])
    return {"messages": [response]}

def retrieval_key(call: dict) -> str | None:
    if call["name"] == "retrieve_parent_chunks":
        parent_id = call["args"].get("parent_id")
        if isinstance(parent_id, str) and parent_id.strip():
            return f"parent::{parent_id.strip()}"
    elif call["name"] == "search_child_chunks":
        query = call["args"].get("query")
        if isinstance(query, str) and query.strip():
            return f"search::{' '.join(query.lower().split())}"
    return None


@traceable(run_type="chain", name="route.should_compress_context", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def should_compress_context(state: AgentState) -> Command[Literal["compress_context", "orchestrator"]]:
    """Determines whether to compress context based on token count and tool calls."""
    messages = state["messages"]

    new_ids: Set[str] = set()
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            new_ids.update(key for call in msg.tool_calls if (key := retrieval_key(call)))
            break

    updated_ids = state.get("retrieval_keys", set()) | new_ids

    current_token_messages = await estimate_context_tokens(messages)
    current_token_summary = await estimate_context_tokens([HumanMessage(content=state.get("context_summary", ""))])
    current_tokens = current_token_messages + current_token_summary

    model_context = getattr(llm, "num_ctx", None)
    base_threshold = model_context // 2 if model_context else BASE_TOKEN_THRESHOLD
    max_allowed = base_threshold + int(current_token_summary * TOKEN_GROWTH_FACTOR)

    goto = "compress_context" if current_tokens > max_allowed else "orchestrator"
    logger.info(f"Context token count: {current_tokens}, Max allowed: {max_allowed}, Goto: {goto}")
    return Command(update={"retrieval_keys": updated_ids}, goto=goto)

@traceable(run_type="chain", name="node.compress_context", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def compress_context(state: AgentState):
    """Compresses conversation and retrieval history into a concise summary for future iterations."""
    messages = state["messages"]
    existing_summary = state.get("context_summary", "").strip()

    if not messages:
        logger.info("No messages to compress.")
        return {}

    conversation_text = f"USER QUESTION:\n{state.get('question')}\n\nConversation to compress:\n\n"
    if existing_summary:
        conversation_text += f"[PRIOR COMPRESSED CONTEXT]\n{existing_summary}\n\n"

    for msg in messages[1:]:
        if isinstance(msg, AIMessage):
            tool_calls_info = ""
            if getattr(msg, "tool_calls", None):
                calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in msg.tool_calls)
                tool_calls_info = f" | Tool calls: {calls}"
            conversation_text += f"[ASSISTANT{tool_calls_info}]\n{msg.content or '(tool call only)'}\n\n"
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", "tool")
            conversation_text += f"[TOOL RESULT — {tool_name}]\n{msg.content}\n\n"

    summary_response = await utility_llm.ainvoke([SystemMessage(content=get_context_compression_prompt()), HumanMessage(content=conversation_text)])
    new_summary = summary_response.content.strip()
    if not new_summary:
        logger.warning("Context compression returned an empty summary. Keeping the retrieved messages.")
        return {}

    retrieved_ids: Set[str] = state.get("retrieval_keys", set())
    if retrieved_ids:
        parent_ids = sorted(r for r in retrieved_ids if r.startswith("parent::"))
        search_queries = sorted(r.replace("search::", "") for r in retrieved_ids if r.startswith("search::"))

        block = "\n\n---\n**Already executed (do NOT repeat):**\n"
        if parent_ids:
            block += "Parent chunks retrieved:\n" + "\n".join(f"- {p.replace('parent::', '')}" for p in parent_ids) + "\n"
        if search_queries:
            block += "Search queries already run:\n" + "\n".join(f"- {q}" for q in search_queries) + "\n"
        new_summary += block

    logger.info(f"Generated context summary with length: {len(new_summary.split())} words. Retrieved IDs included in summary: {len(retrieved_ids)}")
    return {"context_summary": new_summary, "messages": [RemoveMessage(id=m.id) for m in messages[1:]]}

@traceable(run_type="chain", name="node.collect_answer", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def collect_answer(state: AgentState):
    """Collects the final answer from the agent's messages after retrieval is complete."""
    last_message = state["messages"][-1]
    is_valid = isinstance(last_message, AIMessage) and last_message.content and not last_message.tool_calls
    answer = last_message.content if is_valid else "Unable to generate an answer."
    logger.info(f"Collected final answer. Valid: {is_valid}, Answer length: {len(answer.split())} words.")
    return {
        "agent_answers": [{"index": state["question_index"], "question": state["question"], "answer": answer}]
    }

@traceable(run_type="chain", name="node.aggregate_answers", process_inputs=_trace_inputs, process_outputs=_trace_outputs)
async def aggregate_answers(state: State):
    """Aggregates multiple answers from different agent iterations into a single comprehensive response."""
    if not state.get("agent_answers"):
        return {"messages": [AIMessage(content="No answers were generated.")], "final_answer": ""}

    sorted_answers = sorted(state["agent_answers"], key=lambda x: x["index"])

    formatted_answers = ""
    for i, ans in enumerate(sorted_answers, start=1):
        formatted_answers += (f"\nAnswer {i}:\n"f"{ans['answer']}\n")

    user_message = HumanMessage(content=f"""Original user question: {state["originalQuery"]}\nRetrieved answers:{formatted_answers}""")
    synthesis_response = await llm.ainvoke([SystemMessage(content=get_aggregation_prompt()), user_message])
    logger.info(f"Generated aggregated response. Response length: {len(synthesis_response.content.split())} words.")
    return {"messages": [AIMessage(content=synthesis_response.content)],
            "final_answer": synthesis_response.content}
