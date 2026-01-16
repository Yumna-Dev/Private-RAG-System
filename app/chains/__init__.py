"""
Chains Module

Fast RAG chains for simple Q&A.

Usage:
    from app.chains import create_rag_chain
    
    chain = create_rag_chain(vector_store)
    answer = chain.invoke("What is RAG?")
"""

from .rag_chain import FastRAGChain, create_rag_chain

__all__ = [
    "FastRAGChain",
    "create_rag_chain",
]