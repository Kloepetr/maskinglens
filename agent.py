
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, START, END
from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    OPENAI_MODEL,
    TOP_K,
    MAX_RETRIES
)

from retriever import retrieve
from baseline import generate_answer, build_context

#state perform multiple searches and maintain info across searches. 
class AgentState(TypedDict):

    # Original user question
    question: str

    # Current search parameters
    current_query: str
    source_filter: Optional[str]

    # Accumulated research evidence
    passages: list[dict]

    # Previous search attempts
    search_history: list[dict]

    # Evidence assessment
    sufficient: bool
    missing_information: str

    # Search planning
    next_query: str
    next_source: Optional[str]

    # Stopping conditions
    retries: int

    # Final generated response
    answer: str

    # Performance tracking
    retrieval_calls: int
    generation_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int

#also stepping stopping conditions max retries and top K value to resuce API cost. 