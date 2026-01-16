"""
Ingestion Module

Production-grade document loading for RAG systems.

Supported Formats:
- PDF, DOCX
- TXT, MD, PY, JS (and other text files)
- CSV, JSON
- HTML
- Web URLs

Public API:
    load_document(path)     → Load single file
    load_directory(path)    → Load all files from folder
    load_web(urls)          → Load from web
    get_supported_formats() → List supported extensions

Example:
    from app.ingestion import load_directory
    
    docs = load_directory("data/raw/")
    print(f"Loaded {len(docs)} documents")
"""

from .loader_factory import (
    load_document,
    load_directory,
    load_web,
    get_supported_formats
)

__all__ = [
    "load_document",
    "load_directory",
    "load_web",
    "get_supported_formats"
]