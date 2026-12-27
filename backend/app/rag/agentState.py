from typing import TypedDict, List, Literal
from pydantic import Field, BaseModel
from langchain_core.documents import Document

class RAGState(TypedDict):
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