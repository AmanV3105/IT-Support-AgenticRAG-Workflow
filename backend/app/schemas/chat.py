from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    source: Literal["direct", "kb", "web", "insufficient"]
    conversation_id: str | None = None
