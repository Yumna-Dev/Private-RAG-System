"""
HTML Loader

Uses BeautifulSoup for parsing.

Why BeautifulSoup?
- Robust HTML parsing
- Handles malformed HTML
- Easy text extraction

Strategy:
- Extract text from HTML
- Remove scripts, styles
- Clean whitespace
"""

from typing import List
from langchain_core.documents import Document
from bs4 import BeautifulSoup

from .base import BaseLoader


class HTMLLoader(BaseLoader):
    """
    Load HTML files and extract text.
    
    Cleans up formatting and removes non-text elements.
    """
    
    def load(self) -> List[Document]:
        """
        Parse HTML and extract text.
        
        Returns:
            List[Document]: Single document with cleaned text
        """
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            # Parse HTML
            soup = BeautifulSoup(html_content, 'lxml')
            
            # Remove scripts and styles
            for element in soup(['script', 'style', 'meta', 'link']):
                element.decompose()
            
            # Extract text
            text = soup.get_text(separator='\n', strip=True)
            
            # Clean excessive whitespace
            lines = [line.strip() for line in text.split('\n')]
            text = '\n'.join(line for line in lines if line)
            
            if not text.strip():
                return []
            
            metadata = self._base_metadata()
            metadata.update({
                "file_type": "html"
            })
            
            doc = Document(
                page_content=text,
                metadata=metadata
            )
            
            return [doc]
        
        except Exception as e:
            raise RuntimeError(f"Failed to load HTML {self.file_path}: {e}")