"""Hybrid retriever: Chroma vector search + BM25 keyword search."""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import get_settings

settings = get_settings()


@lru_cache(maxsize=1)
def get_hybrid_retriever() -> EnsembleRetriever:
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(
        persist_directory=settings.chroma_path,
        embedding_function=embeddings,
    )

    vector_retriever = db.as_retriever(search_kwargs={"k": settings.retrieval_top_k})

    # Reconstruct Documents from Chroma for BM25.
    raw = db.get(include=["documents", "metadatas"])
    documents = [
        Document(page_content=doc, metadata=meta or {})
        for doc, meta in zip(raw["documents"], raw["metadatas"], strict=False)
    ]
    bm25 = BM25Retriever.from_documents(documents)
    bm25.k = settings.retrieval_top_k

    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25],
        weights=[0.5, 0.5],
    )


if __name__ == "__main__":
    retriever = get_hybrid_retriever()
    query = "Fisher-Price Rock 'n Play sleeper"
    print(f"\nSearching for: '{query}'\n")
    for i, doc in enumerate(retriever.invoke(query), 1):
        print(f"--- Result {i} ---\n{doc.page_content}\n")
