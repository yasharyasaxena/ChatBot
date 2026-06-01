from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from agent.states import State, AgentState
from agent.nodes import (
    summarize_history,
    rewrite_query,
    request_clarification,
    route_after_rewrite,
    orchestrator,
    route_after_orchestrator_call,
    should_compress_context,
    compress_context,
    fallback_response,
    collect_answer,
    aggregate_answers
)
from tools.tools import retrieve_parent_chunks, search_child_chunks
from langchain_core.messages import HumanMessage
import asyncio

# Initialize checkpointer
checkpointer = InMemorySaver()

# Build agent subgraph (handles individual questions)
agent_builder = StateGraph(AgentState)
agent_builder.add_node(orchestrator)
agent_builder.add_node("tools", ToolNode([search_child_chunks, retrieve_parent_chunks]))
agent_builder.add_node(compress_context)
agent_builder.add_node(fallback_response)
agent_builder.add_node(should_compress_context)
agent_builder.add_node(collect_answer)

agent_builder.add_edge(START, "orchestrator")
agent_builder.add_conditional_edges("orchestrator", route_after_orchestrator_call, {"tools": "tools", "fallback_response": "fallback_response", "collect_answer": "collect_answer"})
agent_builder.add_edge("tools", "should_compress_context")
agent_builder.add_edge("compress_context", "orchestrator")
agent_builder.add_edge("fallback_response", "collect_answer")
agent_builder.add_edge("collect_answer", END)
agent_subgraph = agent_builder.compile()

# Build main graph (orchestrates workflow)
graph_builder = StateGraph(State)
graph_builder.add_node(summarize_history)
graph_builder.add_node(rewrite_query)
graph_builder.add_node(request_clarification)
graph_builder.add_node("agent", agent_subgraph)
graph_builder.add_node(aggregate_answers)

graph_builder.add_edge(START, "summarize_history")
graph_builder.add_edge("summarize_history", "rewrite_query")
graph_builder.add_conditional_edges("rewrite_query", route_after_rewrite)
graph_builder.add_edge("request_clarification", "rewrite_query")
graph_builder.add_edge(["agent"], "aggregate_answers")
graph_builder.add_edge("aggregate_answers", END)

# Compile graph
agent_graph = graph_builder.compile(checkpointer=checkpointer, interrupt_before=["request_clarification"])
print("Agent graph compiled successfully.")

async def run_agent(initial_state: State):
    final_state = await agent_graph.ainvoke(initial_state, config={
        "configurable": {
            "thread_id": "test-session"
        }
    })
    return final_state

if __name__ == "__main__":
    # png_bytes = agent_graph.get_graph(xray=True).draw_mermaid_png()
    # with open("agent_graph.png", "wb") as f:
    #     f.write(png_bytes)
    # print("Graph saved to agent_graph.png.")

    # Example usage
    initial_state = State(
        originalQuery="What are the technical requirements of the project given by Swastiq?",
        messages=[HumanMessage(content="What are the technical requirements of the project given by Swastiq?")]
    )
    final_state = asyncio.run(run_agent(initial_state))
    print("Graph execution completed.")
    final_answer = final_state["messages"][-1].content
    
    print("\n" + "="*50 + "\nFINAL ANSWER:\n" + "="*50)
    print(final_answer)