"""
Word Document Loader

Uses: python-docx library

Why paragraph-level?
- Better than page-level (Word doesn't have pages)
- Preserves structure
- Good for retrieval

What we extract:
- Paragraphs
- Basic formatting (bold, italic preserved in text)
"""

from typing import List
from langchain_core.documents import Document
from docx import Document as DocxDocument

from .base import BaseLoader


class DocxLoader(BaseLoader):
    """
    Load Microsoft Word (.docx) files.
    
    Each paragraph becomes a separate Document.
    Why? Maintains logical structure.
    """
    
    def load(self) -> List[Document]:
        """
        Extract text from Word document.
        
        Returns:
            List[Document]: One Document per paragraph
        """
        try:
            doc = DocxDocument(str(self.file_path))
            documents = []
            
            for idx, paragraph in enumerate(doc.paragraphs, start=1):
                text = paragraph.text.strip()
                
                # Skip empty paragraphs
                if not text:
                    continue
                
                metadata = self._base_metadata()
                metadata.update({
                    "paragraph": idx,
                    "file_type": "docx"
                })
                
                documents.append(
                    Document(
                        page_content=text,
                        metadata=metadata
                    )
                )
            
            return documents
        
        except Exception as e:
            raise RuntimeError(f"Failed to load DOCX {self.file_path}: {e}")