"""
PDF Loader

Why pypdf?
- Lightweight
- Works for most PDFs
- No external dependencies

What it does:
- Extracts text page by page
- Preserves page numbers
- Skips empty pages
"""

from typing import List
from langchain_core.documents import Document
from pypdf import PdfReader

from .base import BaseLoader


class PDFLoader(BaseLoader):
    """
    Load PDF files and extract text.
    
    Each page becomes a separate Document.
    Why? Better for retrieval - more granular context.
    """
    
    def load(self) -> List[Document]:
        """
        Extract text from PDF.
        
        Returns:
            List[Document]: One Document per page
        """
        documents = []
        
        try:
            reader = PdfReader(str(self.file_path))
            
            for page_num, page in enumerate(reader.pages, start=1):
                # Extract text
                text = page.extract_text()
                
                # Skip empty pages
                if not text or not text.strip():
                    continue
                
                # Create metadata
                metadata = self._base_metadata()
                metadata.update({
                    "page": page_num,
                    "total_pages": len(reader.pages),
                })
                
                # Create Document
                doc = Document(
                    page_content=text.strip(),
                    metadata=metadata
                )
                documents.append(doc)
            
            return documents
        
        except Exception as e:
            raise RuntimeError(f"Failed to load PDF {self.file_path}: {e}")