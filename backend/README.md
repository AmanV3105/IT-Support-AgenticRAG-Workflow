# Backend

FastAPI application for the Agentic RAG project.

Run from the repository root:

```bash
uvicorn backend.app.main:app --reload
```

The API is available at `http://localhost:8000`, with OpenAPI documentation at
`http://localhost:8000/docs`.

The `/api/v1/chat` endpoint currently returns a clearly marked placeholder.
The LangGraph workflow from `agenticRAG.ipynb` should be integrated in
`app/services/rag_service.py` next.
