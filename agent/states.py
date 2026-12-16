from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing import List, Annotated, Optional, Set
import operator

def accumulate_or_reset(existing: List[dict], new: List[dict]) -> List[dict]:
    if new and any(item.get('__reset__') for item in new):
        return []
    return existing + new

def set_union(a: Set[str], b: Set[str]) -> Set[str]:
    return a | b

class State(MessagesState):
    """State for main agent graph"""
    final_answer: str = ""
    questionIsClear: bool = False
    conversation_summary: str = ""
    originalQuery: str = ""
    rewrittenQuestions: List[str] = []
    agent_answers: Annotated[List[dict], accumulate_or_reset] = []

class AgentState(MessagesState):
    """State for individual agent subgraph"""
    tool_call_count: Annotated[int, operator.add] = 0
    iteration_count: Annotated[int, operator.add] = 0
    question: str = ""
    question_index: int = 0
    context_summary: str = ""
    retrieval_keys: Annotated[Set[str], set_union] = set()
    agent_answers: List[dict] = []

class QueryAnalysis(BaseModel):
    is_clear: bool = Field(
        description="Set to false ONLY if the query is purely casual chat (e.g., 'hello', 'do u drink?') or complete gibberish. Otherwise, set to true."
    )
    questions: List[str] = Field(
        default_factory=list,
        description="List of optimized search queries extracting key entities/concepts. MUST be an empty array [] if is_clear is false."
    )
    clarification_needed: Optional[str] = Field(
        default="",
        description="Explanation or polite response if the question is casual chat. Leave blank if is_clear is true."
    )
