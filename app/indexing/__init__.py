"""
Indexing Module (Hugging Face)

Transforms documents into searchable vectors:
Documents → Chunk → Embed → Store

Public API:
    chunk_documents()      → Split into chunks
    get_embeddings()       → Get Hugging Face embeddings
    create_vector_store()  → Create Chroma store
    index_documents()      → Complete pipeline
"""

from .chunker import chunk_documents, DocumentChunker
from .vector_store import create_vector_store, ChromaVectorStore
from typing import List
from langchain_core.documents import Document

# ✅ FIXED: Correct import
from langchain_huggingface import HuggingFaceEmbeddings


def get_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """
    Initialize Hugging Face embeddings.
    
    Args:
        model_name: Hugging Face sentence-transformers model
        
    Returns:
        HuggingFaceEmbeddings instance
    """
    return HuggingFaceEmbeddings(model_name=model_name)


def index_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    collection_name: str = "rag_documents",
    persist_directory: str = "data/chroma",
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    show_progress: bool = True
) -> ChromaVectorStore:
    """
    Complete indexing pipeline using Hugging Face embeddings.
    """
    if not documents:
        raise ValueError("No documents provided")
    
    if show_progress:
        print(f"📚 Starting indexing pipeline...")
        print(f"   Input: {len(documents)} documents")
    
    # Step 1: Chunk
    if show_progress:
        print(f"\n🔪 Step 1: Chunking documents...")
    
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    if show_progress:
        print(f"   Created {len(chunks)} chunks")
        chunker = DocumentChunker()
        stats = chunker.get_stats(chunks)
        print(f"   Avg chunk size: {stats['avg_chunk_size']:.0f} chars")
    
    # Step 2: Get embeddings
    if show_progress:
        print(f"\n🧬 Step 2: Initializing embeddings (Hugging Face)...")
    
    embeddings = get_embeddings(model_name=model_name)
    
    if show_progress:
        print(f"   Using model: {model_name}")
    
    # Step 3: Create vector store
    if show_progress:
        print(f"\n💾 Step 3: Creating vector store...")
    
    store = create_vector_store(
        embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory
    )
    
    # Step 4: Add documents
    if show_progress:
        print(f"\n📥 Step 4: Indexing chunks...")
    
    ids = store.add_documents(chunks)
    
    if show_progress:
        print(f"\n✅ Indexing complete!")
        print(f"   Total chunks indexed: {len(ids)}")
        print(f"   Storage location: {persist_directory}")
        print(f"   Collection: {collection_name}")
    
    return store


__all__ = [
    # Main function
    "index_documents",
    
    # Chunking
    "chunk_documents",
    "DocumentChunker",
    
    # Embeddings
    "get_embeddings",
    
    # Vector store
    "create_vector_store",
    "ChromaVectorStore",
]