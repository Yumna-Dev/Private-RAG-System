"""
Prompts Module

Production-quality prompts for RAG systems.
"""

from .templates import (
    RAG_CHAIN_PROMPT,
    RAG_AGENT_PROMPT,
    CONVERSATIONAL_PROMPT,
    SUMMARIZATION_PROMPT,
    format_docs,
    format_docs_simple,
)

__all__ = [
    "RAG_CHAIN_PROMPT",
    "RAG_AGENT_PROMPT",
    "CONVERSATIONAL_PROMPT",
    "SUMMARIZATION_PROMPT",
    "format_docs",
    "format_docs_simple",
]