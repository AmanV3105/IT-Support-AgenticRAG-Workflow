from langchain_openai import OpenAIEmbeddings
from backend.app.core.config import get_settings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from backend.app.services.ingestion import chunk_docs

settings = get_settings()

embeddings = None
vector_stores = {}
retrievers = {}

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


def get_vectorStore(namespace=None):
    namespace = namespace or settings.namespace
    if namespace not in vector_stores:
        index = get_index()
        embedding = get_embeddings()
        vector_stores[namespace] = PineconeVectorStore(
            index=index,
            embedding=embedding,
            namespace=namespace,
        )

    return vector_stores[namespace]

def get_retriever(namespace=None):
    namespace = namespace or settings.namespace
    if namespace not in retrievers:
        retrievers[namespace] = get_vectorStore(namespace).as_retriever(
            search_kwargs={"k": settings.top_k}
        )
    return retrievers[namespace]

def add_documents(chunks, namespace=None):
    return get_vectorStore(namespace).add_documents(chunks)
