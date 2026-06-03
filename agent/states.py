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
    final_answer: str = ""
    agent_answers: List[dict] = []

class QueryAnalysis(BaseModel):
    is_clear: bool = Field(
        description="Set to false ONLY if the query is purely casual chat or complete gibberish."
    )
    is_in_domain: bool = Field(
        default=True,
        description="Set to True if the query is about real estate, property details, offices, or company info. Set to False if it is about general knowledge, weather, time, coding, or math."
    )
    rejection_message: str = Field(
        default="",
        description="If is_in_domain is False, draft a polite 1-sentence message explaining that you only have access to specific property and corporate documents."
    )
    questions: List[str] = Field(
        default_factory=list,
        description="List of optimized search queries. Empty if not in domain."
    )