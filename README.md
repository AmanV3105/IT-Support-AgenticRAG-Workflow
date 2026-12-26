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
```

The next implementation step is to move the notebook's graph construction and
nodes into a backend service/module and call the compiled graph from
`backend/app/services/rag_service.py`. Keep provider keys in `.env`; do not
place them in source code.
