from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import Iterable

supported_file_format = ['.pdf', '.docx', '.md', '.txt']

def load_doc(path : Path) -> list[Document]:
    suffix = path.suffix.lower()
    if (suffix in supported_file_format):
        if(suffix == '.pdf'):
            return PyPDFLoader(str(path)).load()
        if(suffix in {'.txt', '.md'}):
            return TextLoader(str(path), encoding='utf-8').load()
        if(suffix == '.docx'):
            return Docx2txtLoader(str(path)).load()
        
    raise ValueError(f"Unsupported File Format : {suffix}")

def chunk_docs(docs : Iterable[Document]):
    splitter =  RecursiveCharacterTextSplitter(chunk_size = 900, chunk_overlap = 120, add_start_index=True)
    return splitter.split_documents(docs)
