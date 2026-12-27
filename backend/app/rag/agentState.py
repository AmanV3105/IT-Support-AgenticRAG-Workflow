from typing import Annotated, TypedDict, List, Literal
from pydantic import Field, BaseModel
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages

class RAGState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    thread_id: str
    user_query: str
    current_query: str
    source_used: str
    kb_docs: List[Document]
    kb_grade: str
    web_grade: str
    answer: str
    retry_count: int
    web_result: str


class RouteState(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description="Use KB for questions needing Agentic RAG and direct for simple/generic chat"
    )


class GradeState(BaseModel):
    grade: Literal["Good", "Weak"] = Field(
        description="If the response generated is right then Good else Weak"
    )


class HistoryAnswerState(BaseModel):
    found: bool = Field(description="Whether the conversation history answers the question")
    answer: str = Field(description="Answer from conversation history, or empty when not found")
