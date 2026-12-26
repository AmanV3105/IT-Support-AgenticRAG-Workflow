from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_rag_service
from backend.app.schemas.chat import ChatRequest, ChatResponse
from backend.app.schemas.system import HealthResponse
from backend.app.services.rag_service import RAGService

api_router = APIRouter()


@api_router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@api_router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    return rag_service.answer(request)
