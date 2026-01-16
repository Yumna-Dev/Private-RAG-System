"""
Document Retriever

Handles document retrieval from vector store.

Core functionality:
- Similarity search
- Metadata filtering
- Score-based retrieval
"""

from typing import List, Optional, Dict
from langchain_core.documents import Document
from app.indexing import ChromaVectorStore


class DocumentRetriever:
    """
    Retrieves relevant documents from vector store.
    
    Clean interface for retrieval operations.
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        k: int = 4,
        score_threshold: Optional[float] = None
    ):
        """
        Initialize retriever.
        
        Args:
            vector_store: Chroma vector store
            k: Number of documents to retrieve
            score_threshold: Minimum similarity score (optional)
        """
        self.vector_store = vector_store
        self.k = k
        self.score_threshold = score_threshold
    
    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[Dict] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents.
        
        Args:
            query: Search query
            k: Number of results (overrides default)
            filter: Metadata filter
            
        Returns:
            List[Document]: Retrieved documents
            
        Example:
            retriever = DocumentRetriever(vector_store)
            docs = retriever.retrieve("What is RAG?")
        """
        k = k or self.k
        
        if self.score_threshold:
            # Retrieve with scores
            results = self.vector_store.similarity_search_with_score(
                query, k=k, filter=filter
            )
            # Filter by threshold
            docs = [doc for doc, score in results if score >= self.score_threshold]
        else:
            # Simple retrieval
            docs = self.vector_store.similarity_search(
                query, k=k, filter=filter
            )
        
        return docs
    
    def retrieve_with_scores(
        self,
        query: str,
        k: Optional[int] = None,
        filter: Optional[Dict] = None
    ) -> List[tuple[Document, float]]:
        """
        Retrieve with relevance scores.
        
        Args:
            query: Search query
            k: Number of results
            filter: Metadata filter
            
        Returns:
            List[tuple[Document, float]]: (document, score) pairs
        """
        k = k or self.k
        return self.vector_store.similarity_search_with_score(
            query, k=k, filter=filter
        )
    
    def get_relevant_context(self, query: str, k: Optional[int] = None) -> str:
        """
        Get formatted context string for LLM.
        
        Args:
            query: Search query
            k: Number of documents
            
        Returns:
            str: Formatted context
        """
        docs = self.retrieve(query, k=k)
        return self._format_context(docs)
    
    def _format_context(self, docs: List[Document]) -> str:
        """Format documents as context string."""
        formatted = []
        
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("filename", "Unknown")
            page = doc.metadata.get("page", "")
            
            header = f"[Document {i}]"
            if source != "Unknown":
                header += f" Source: {source}"
                if page:
                    header += f", Page: {page}"
            
            formatted.append(f"{header}\n{doc.page_content}\n")
        
        return "\n---\n".join(formatted)


def create_retriever(
    vector_store: ChromaVectorStore,
    k: int = 4,
    score_threshold: Optional[float] = None
) -> DocumentRetriever:
    """
    Create a document retriever.
    
    Args:
        vector_store: Vector store
        k: Number of documents to retrieve
        score_threshold: Minimum score
        
    Returns:
        DocumentRetriever: Ready to use
        
    Example:
        from app.indexing import create_vector_store, get_embeddings
        from app.retrieval import create_retriever
        
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        retriever = create_retriever(store, k=3)
        
        docs = retriever.retrieve("What is RAG?")
    """
    return DocumentRetriever(
        vector_store=vector_store,
        k=k,
        score_threshold=score_threshold
    )