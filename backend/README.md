# Backend

FastAPI application for the Agentic RAG project.

Run from the repository root:

```bash
uvicorn backend.app.main:app --reload
```

The API is available at `http://localhost:8000`, with OpenAPI documentation at
`http://localhost:8000/docs`.

Chat requests use `POST /api/chat` with `{"question": "...", "thread_id": "..."}`.
Documents use `POST /api/upload-doc` as multipart form data with the
`x-admin-key` header. The LangGraph checkpoint is stored in `data/audit.db`,
so each thread keeps its own conversation history.
