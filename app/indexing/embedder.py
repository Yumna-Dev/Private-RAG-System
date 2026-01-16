"""
Embeddings with Hugging Face

Why Hugging Face embeddings?
- High-quality embeddings for semantic search
- Multilingual support depending on model
- No API key required (local or HF Hub)
"""

from typing import Optional
from langchain_huggingface import HuggingFaceEmbeddings  # ✅ FIXED


class HFEmbedder:
    """
    Wrapper for Hugging Face embeddings.
    
    Provides a clean interface compatible with vector stores.
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize Hugging Face embeddings.
        
        Args:
            model_name: Name of Hugging Face sentence-transformers model
        """
        self.model_name = model_name
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
    
    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """Return embeddings instance for vector store usage."""
        return self.embeddings
    
    def embed_text(self, text: str) -> list[float]:
        """Embed a single text."""
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts at once."""
        return self.embeddings.embed_documents(texts)


def get_embeddings(model_name: Optional[str] = None) -> HuggingFaceEmbeddings:
    """
    Get Hugging Face embeddings instance.
    
    Args:
        model_name: Model to use (default: all-MiniLM-L6-v2)
        
    Returns:
        HuggingFaceEmbeddings
    """
    embedder = HFEmbedder(model_name=model_name or "sentence-transformers/all-MiniLM-L6-v2")
    return embedder.get_embeddings()