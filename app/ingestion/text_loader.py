"""
Text Loader

Handles: .txt, .md, .py, .js, etc.

Why simple?
- Text files are straightforward
- No parsing needed
- Just read and return

Encoding handling:
- UTF-8 first
- Fallback to latin-1 if needed
"""

from typing import List
from langchain_core.documents import Document

from .base import BaseLoader


class TextLoader(BaseLoader):
    """
    Load plain text files.
    
    Returns entire file as single Document.
    """
    
    def load(self) -> List[Document]:
        """
        Read text file.
        
        Returns:
            List[Document]: Single document with full content
        """
        try:
            # Try UTF-8 first
            with open(self.file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        except UnicodeDecodeError:
            # Fallback to latin-1
            with open(self.file_path, 'r', encoding='latin-1') as f:
                text = f.read()
        
        # Skip empty files
        if not text.strip():
            return []
        
        metadata = self._base_metadata()
        metadata.update({
            "file_type": "text",
            "encoding": "utf-8"
        })
        
        doc = Document(
            page_content=text.strip(),
            metadata=metadata
        )
        
        return [doc]