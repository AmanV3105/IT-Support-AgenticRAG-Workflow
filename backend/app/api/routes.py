from backend.app.core.config import get_settings
from fastapi import APIRouter, HTTPException, File, UploadFile, Header
from pydantic import BaseModel, Field
from backend.app.rag.workflow import ask
from pathlib import Path
from backend.app.services.ingestion import supported_file_format, load_doc, chunk_docs
from backend.app.rag.vectorStore import add_documents

settings = get_settings()

router = APIRouter(prefix='/api')

class ChatRequest(BaseModel):
    question : str = Field(min_length=2, max_length=3000)


@router.get('/health')
def health_check():
    return {'status' : 'ok', 'service' : settings.app_name}

@router.post('/ask-me')
def chat(payload : ChatRequest):
    try : 
        answer = ask(payload.question)
        return {'answer' : answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    
@router.post('/upload-doc')
async def data_ingest(file : UploadFile = File(...), x_admin_key : str = Header(default="")):
    if x_admin_key != settings.admin_key:
        raise HTTPException(status_code=401, detail="Password Incorrect")
    
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in supported_file_format:
        raise HTTPException(status_code=400, detail=f'{suffix} file type not supported')
    
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    docs = load_doc(dest)
    chunks = chunk_docs(docs)
    store = add_documents(chunks)
    return {'message' : 'Document Uploaded Successfully', 'file' : dest.name, 'chunks_len' : len(chunks)}
