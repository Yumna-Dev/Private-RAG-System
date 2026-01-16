"""
Loader Factory

Production-grade multi-format document loader.

Supported formats:
- PDF (.pdf)
- Text (.txt, .md, .py, .js, etc.)
- Word (.docx)
- CSV (.csv)
- JSON (.json)
- HTML (.html, .htm)

Why factory pattern?
- Auto-detect file type
- One function to rule them all
- Easy to extend (just add to LOADERS dict)
- Consistent interface

Usage:
    # Single file
    docs = load_document("data/raw/report.pdf")
    
    # Entire directory
    all_docs = load_directory("data/raw/")
    
    # Web URLs
    web_docs = load_web(["https://example.com"])
"""

from pathlib import Path
from typing import List
from langchain_core.documents import Document

from .pdf_loader import PDFLoader
from .text_loader import TextLoader
from .docx_loader import DocxLoader
from .csv_loader import CSVLoader
from .json_loader import JSONLoader
from .html_loader import HTMLLoader
from .web_loader import load_web


# Mapping: file extension → Loader class
LOADERS = {
    # Documents
    ".pdf": PDFLoader,
    ".docx": DocxLoader,
    
    # Text formats
    ".txt": TextLoader,
    ".md": TextLoader,
    ".markdown": TextLoader,
    ".py": TextLoader,
    ".js": TextLoader,
    ".java": TextLoader,
    ".cpp": TextLoader,
    ".c": TextLoader,
    ".go": TextLoader,
    ".rs": TextLoader,
    
    # Data formats
    ".csv": CSVLoader,
    ".json": JSONLoader,
    
    # Web formats
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
}


def load_document(file_path: str | Path) -> List[Document]:
    """
    Load any supported document.
    
    Auto-detects file type and uses appropriate loader.
    
    Args:
        file_path: Path to document
        
    Returns:
        List[Document]: Loaded documents with metadata
        
    Raises:
        ValueError: If file type not supported
        FileNotFoundError: If file doesn't exist
        
    Example:
        docs = load_document("data/report.pdf")
        print(f"Loaded {len(docs)} documents")
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    extension = file_path.suffix.lower()
    
    # Get appropriate loader
    loader_class = LOADERS.get(extension)
    
    if not loader_class:
        supported = ", ".join(sorted(LOADERS.keys()))
        raise ValueError(
            f"Unsupported file type: {extension}\n"
            f"Supported types: {supported}"
        )
    
    # Load document
    loader = loader_class(file_path)
    return loader.load()


def load_directory(
    dir_path: str | Path,
    glob_pattern: str = "**/*",
    show_progress: bool = True
) -> List[Document]:
    """
    Load all supported documents from a directory.
    
    Args:
        dir_path: Path to directory
        glob_pattern: Pattern to match files (default: all files recursively)
        show_progress: Whether to print progress
        
    Returns:
        List[Document]: All documents from all files
        
    Example:
        # Load all files
        docs = load_directory("data/raw/")
        
        # Load only PDFs
        pdfs = load_directory("data/raw/", glob_pattern="**/*.pdf")
    """
    dir_path = Path(dir_path)
    
    if not dir_path.is_dir():
        raise ValueError(f"Not a directory: {dir_path}")
    
    all_docs = []
    supported_extensions = set(LOADERS.keys())
    
    # Find all files matching pattern
    all_files = list(dir_path.glob(glob_pattern))
    
    # Filter to supported files
    supported_files = [
        f for f in all_files
        if f.is_file() and f.suffix.lower() in supported_extensions
    ]
    
    if not supported_files:
        print(f"⚠️  No supported files found in {dir_path}")
        return []
    
    if show_progress:
        print(f"📂 Found {len(supported_files)} supported files")
    
    # Load each file
    for file in supported_files:
        try:
            docs = load_document(file)
            all_docs.extend(docs)
            
            if show_progress:
                print(f"✓ {file.name}: {len(docs)} documents")
        
        except Exception as e:
            if show_progress:
                print(f"✗ {file.name}: {e}")
    
    if show_progress:
        print(f"\n📊 Total: {len(all_docs)} documents from {len(supported_files)} files")
    
    return all_docs


def get_supported_formats() -> List[str]:
    """
    Get list of supported file formats.
    
    Returns:
        List[str]: Sorted list of extensions
    """
    return sorted(LOADERS.keys())


__all__ = [
    "load_document",
    "load_directory", 
    "load_web",
    "get_supported_formats"
]