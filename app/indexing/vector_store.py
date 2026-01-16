"""
Chroma Vector Store with Hugging Face embeddings

Why Chroma?
- Fast local vector database
- Persistent storage
- Works seamlessly with Hugging Face embeddings
"""

from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

class ChromaVectorStore:
    """
    Manages Chroma vector store for RAG.
    """
    
    def __init__(
        self,
        embeddings: HuggingFaceEmbeddings,
        collection_name: str = "rag_documents",
        persist_directory: str = "data/chroma"
    ):
        self.embeddings = embeddings
        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(self.persist_directory)
        )
    
    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        if not documents:
            return []
        
        all_ids = []
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            ids = self.vector_store.add_documents(batch)
            all_ids.extend(ids)
            print(f"✓ Indexed {i + len(batch)}/{len(documents)} documents")
        
        return all_ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None
    ) -> List[Document]:
        return self.vector_store.similarity_search(query, k=k, filter=filter)
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None
    ) -> List[tuple[Document, float]]:
        return self.vector_store.similarity_search_with_score(query, k=k, filter=filter)
    
    def delete_collection(self):
        self.vector_store.delete_collection()
    
    def get_collection_count(self) -> int:
        try:
            return self.vector_store._collection.count()
        except:
            return 0


def create_vector_store(
    embeddings: HuggingFaceEmbeddings,
    collection_name: str = "rag_documents",
    persist_directory: str = "data/chroma"
) -> ChromaVectorStore:
    return ChromaVectorStore(
        embeddings=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory
    )

