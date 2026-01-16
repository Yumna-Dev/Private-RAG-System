"""
Text Chunker

Why chunking matters:
- Large docs don't fit in context window
- Better retrieval precision
- Balanced chunk size = better RAG quality

Strategy: RecursiveCharacterTextSplitter
- Tries to split on paragraphs first
- Then sentences
- Then words
- Preserves semantic meaning

Production Settings:
- chunk_size: 1000 chars (sweet spot for most use cases)
- chunk_overlap: 200 chars (maintains context between chunks)
"""

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """
    Split documents into optimal chunks for RAG.
    
    Why these settings?
    - 1000 chars ≈ 250 tokens (fits in most embedding models)
    - 200 overlap = context continuity
    - Recursive = preserves semantic structure
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        add_start_index: bool = True
    ):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks (for context)
            add_start_index: Track position in original doc
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=add_start_index,
            length_function=len,
            is_separator_regex=False,
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List[Document]: Chunked documents with preserved metadata
            
        Example:
            chunker = DocumentChunker()
            chunks = chunker.chunk_documents(docs)
            print(f"Original: {len(docs)} docs")
            print(f"Chunked: {len(chunks)} chunks")
        """
        if not documents:
            return []
        
        # Split documents
        chunks = self.splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        
        return chunks
    
    def get_stats(self, chunks: List[Document]) -> dict:
        """
        Get chunking statistics.
        
        Returns:
            dict: Statistics about chunks
        """
        if not chunks:
            return {
                "total_chunks": 0,
                "avg_chunk_size": 0,
                "min_chunk_size": 0,
                "max_chunk_size": 0
            }
        
        sizes = [len(chunk.page_content) for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(sizes) / len(sizes),
            "min_chunk_size": min(sizes),
            "max_chunk_size": max(sizes),
            "total_chars": sum(sizes)
        }


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Convenience function to chunk documents.
    
    Args:
        documents: Documents to chunk
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        
    Returns:
        List[Document]: Chunked documents
        
    Example:
        from app.ingestion import load_directory
        from app.indexing import chunk_documents
        
        docs = load_directory("data/raw/")
        chunks = chunk_documents(docs)
        print(f"{len(docs)} docs → {len(chunks)} chunks")
    """
    chunker = DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return chunker.chunk_documents(documents)