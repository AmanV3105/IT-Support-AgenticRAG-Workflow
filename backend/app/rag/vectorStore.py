from langchain_openai import OpenAIEmbeddings
from backend.app.core.config import get_settings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from backend.app.services.ingestion import chunk_docs

settings = get_settings()

embeddings = None
vector_store = None
retriever = None

def get_embeddings():
    global embeddings
    if embeddings is None:
        if not settings.openai_api_key:
            raise RuntimeError("OpenAI API KEY Missing")
        embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            dimensions=1536,
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openai_api_key
        )
    return embeddings

def get_index():
    INDEX_NAME = settings.index_name
    if not settings.pinecone_api_key:
        raise RuntimeError("Pinecone API KEY Missing")
    pc = Pinecone(api_key=settings.pinecone_api_key)

    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index = pc.Index(INDEX_NAME)
    return index


def get_vectorStore():
    global vector_store
    if vector_store is None :
        index = get_index()
        embedding = get_embeddings()
        vector_store = PineconeVectorStore(index=index, embedding=embedding, namespace=settings.namespace)

    return vector_store

def get_retriever():
    global retriever
    if retriever is None:
        vector_store = get_vectorStore()
        retriever = vector_store.as_retriever(search_kwargs={"k": settings.top_k, "namespace": settings.namespace})
    return retriever

def add_documents(chunks):
    vector_store = get_vectorStore()
    return vector_store.add_documents(chunks)
