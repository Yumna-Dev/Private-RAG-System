"""
Base Loader Interface

Why this exists:
- Every loader must return List[Document]
- Ensures consistent metadata structure
- Makes testing easy
- Production-ready contract

Production principles:
- One loader per file type
- No embeddings here (separation of concerns)
- Always preserve metadata
- Fail fast with clear errors
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
from langchain_core.documents import Document


class BaseLoader(ABC):
    """
    Base class for all document loaders.
    
    Contract:
    - Must implement load() method
    - Must return List[Document]
    - Must include metadata (source, page, etc.)
    """
    
    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        
        # Validation
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {self.file_path}")
    
    @abstractmethod
    def load(self) -> List[Document]:
        """
        Load and parse the document.
        
        Returns:
            List[Document]: Each Document must have:
                - page_content: str
                - metadata: dict (at minimum: source, page)
        """
        pass
    
    def _base_metadata(self) -> dict:
        """Common metadata for all documents"""
        return {
            "source": str(self.file_path),
            "filename": self.file_path.name,
        }