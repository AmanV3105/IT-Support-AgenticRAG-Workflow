from backend.app.core.config import get_settings
from backend.app.services.ingestion import load_doc, chunk_docs
from backend.app.rag.vectorStore import add_documents
from pathlib import Path

settings = get_settings()

folder = Path(settings.sample_kb_dir)

files = [f for f in folder.iterdir() if f.is_file()]

all_docs = []
for file in files:
    all_docs.extend(load_doc(file))

chunks = chunk_docs(all_docs)
store = add_documents(chunks)
print(len(store) , len(chunks), len(all_docs))