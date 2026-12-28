# Agentic RAG Workflow

This repository contains the original workflow experiment in
[`agenticRAG.ipynb`](agenticRAG.ipynb), plus the FastAPI backend foundation:

```text
backend/
  app/
    main.py             FastAPI app and middleware
    api/                HTTP routes and dependencies
    core/               settings loaded from .env
    schemas/            request/response contracts
    services/           LangGraph integration boundary
  tests/
```

## Local development

Start the API:

```bash
uvicorn backend.app.main:app --reload

# In a second terminal
streamlit run frontend.py
```

The Streamlit UI keeps the referenced chatbot's thread sidebar and streaming
conversation layout. It uses the Agentic RAG graph in `backend/app/rag/workflow.py`
and uploads PDF, DOCX, Markdown, and text files through the FastAPI ingestion
endpoint. Set provider keys plus `CHAT_USERNAME`, `CHAT_PASSWORD`, and
optionally `SESSION_TIMEOUT_MINUTES` in `.env`; do not place secrets in source
code.
