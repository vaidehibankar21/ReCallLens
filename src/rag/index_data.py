"""Build the Chroma vector database from the CPSC recall JSON."""

import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import JSONLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings

settings = get_settings()


def create_vector_db() -> None:
    data_file = settings.data_file
    chroma_path = settings.chroma_path

    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"{data_file} not found. Run `python -m src.recalllens.data_fetch` first."
        )

    print("1. Loading data from JSON...")
    loader = JSONLoader(
        file_path=data_file,
        jq_schema=".[] | {title: .Title, description: .Description, remedy: .RemedyOptions[].Option}",
        text_content=False,
    )
    documents = loader.load()

    print(f"2. Splitting {len(documents)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    print(f"   -> {len(chunks)} chunks")

    print("3. Embedding + persisting to ChromaDB...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_path,
    )
    print(f"Vector DB ready at {chroma_path}")


if __name__ == "__main__":
    create_vector_db()
