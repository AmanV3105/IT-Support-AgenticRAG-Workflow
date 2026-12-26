from backend.app.schemas.chat import ChatRequest, ChatResponse


class RAGService:
    """Application boundary for the LangGraph workflow.

    Replace the implementation of ``answer`` with the compiled workflow from
    the notebook. Keeping that integration here means routes and schemas stay
    independent of LangChain/LangGraph details.
    """

    def answer(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(
            answer=(
                "The Agentic RAG workflow is not connected yet. "
                "Your request was received successfully."
            ),
            source="insufficient",
            conversation_id=request.conversation_id,
        )
