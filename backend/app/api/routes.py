from backend.app.core.config import get_settings
from fastapi import APIRouter, HTTPException, File, UploadFile, Form
from pydantic import BaseModel, Field
from backend.app.rag.workflow import ask, get_all_threads, chatbot
from pathlib import Path
from backend.app.services.ingestion import supported_file_format, load_doc, chunk_docs
from backend.app.rag.vectorStore import add_documents

settings = get_settings()

router = APIRouter(prefix='/api')

class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)
    thread_id: str = Field(default="default", min_length=1, max_length=100)


class LegacyChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=3000)


@router.get('/health')
def health_check():
    return {'status' : 'ok', 'service' : settings.app_name}


@router.get('/v1/health')
def legacy_health():
    return {'status': 'ok'}

@router.post('/chat')
def chat(payload : ChatRequest):
    try : 
        answer = ask(payload.question, payload.thread_id)
        return {'answer': answer, 'thread_id': payload.thread_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post('/v1/chat')
def legacy_chat(payload: LegacyChatRequest):
    """Keep the initial scaffold contract available for existing clients."""
    return {
        'answer': 'The Agentic RAG workflow is ready. Use /api/chat for threaded conversations.',
        'source': 'insufficient',
    }
    
@router.post('/upload-doc')
async def data_ingest(
    file: UploadFile = File(...),
    thread_id: str = Form(default="default", min_length=1, max_length=100),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in supported_file_format:
        raise HTTPException(status_code=400, detail=f'{suffix} file type not supported')
    
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / Path(file.filename).name
    dest.write_bytes(await file.read())
    docs = load_doc(dest)
    chunks = chunk_docs(docs)
    namespace = f"{settings.namespace}:thread:{thread_id}"
    add_documents(chunks, namespace=namespace)
    return {
        'message': 'Document Uploaded Successfully',
        'file': dest.name,
        'chunks_len': len(chunks),
        'thread_id': thread_id,
    }


@router.get('/threads')
def threads():
    return {'threads': get_all_threads()}


@router.get('/threads/{thread_id}/messages')
def thread_messages(thread_id: str):
    state = chatbot.get_state(config={'configurable': {'thread_id': str(thread_id)}})
    messages = []
    for message in state.values.get('messages', []):
        if message.type == 'human':
            messages.append({'role': 'user', 'content': message.content})
        elif message.type == 'ai' and message.content:
            messages.append({'role': 'assistant', 'content': message.content})
    return {'thread_id': thread_id, 'messages': messages}
