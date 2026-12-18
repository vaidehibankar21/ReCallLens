"""LangChain tools exposed to the agent."""

from functools import lru_cache

from langchain_core.tools import tool


@lru_cache(maxsize=1)
def _get_retriever():
    """Lazy-load the hybrid retriever (avoids import-time Chroma load)."""
    from src.rag.retriever import get_hybrid_retriever

    return get_hybrid_retriever()


@tool
def search_recalls(query: str) -> str:
    """
    Search the CPSC recall database.

    Returns a newline-separated collection of recall notice excerpts.
    """
    print(f"\n[TOOL CALL] Searching database for: {query}")
    retriever = _get_retriever()
    docs = retriever.invoke(query)
    return "\n\n---\n\n".join(doc.page_content for doc in docs)
