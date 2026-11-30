import hashlib
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "vector_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # Loading the model is slow; do it once per process.
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def collection_name_for(transcript: str) -> str:
    """One collection per transcript, so meetings never leak into each other."""
    digest = hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:16]
    return f"meeting_{digest}"


def load_vector_store(collection_name: str) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def build_vector_store(transcript: str) -> Chroma:
    collection_name = collection_name_for(transcript)
    vector_store = load_vector_store(collection_name)

    # Same transcript analysed before: reuse the stored embeddings.
    if vector_store.get(limit=1)["ids"]:
        print(f"Reusing existing vector store '{collection_name}'")
        return vector_store

    print(f"Building vector store '{collection_name}'")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(transcript)
    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]
    vector_store.add_documents(docs, ids=[f"{collection_name}-{i}" for i in range(len(docs))])
    return vector_store


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
