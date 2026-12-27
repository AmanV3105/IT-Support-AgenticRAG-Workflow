# from backend.app.core.config import get_settings
from backend.app.services.ingestion import load_doc, chunk_docs
from backend.app.rag.vectorStore import add_documents
from pathlib import Path
# print(get_settings().openai_api_key)

docs = load_doc(Path("data/sample_kb/company_it_handbook.md"))
# print(docs)
# print("Chunking ........")

chunks = chunk_docs(docs)
add_documents(chunks)

# print(chunks)
