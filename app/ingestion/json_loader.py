"""
JSON Loader

Handles:
- JSON objects
- JSON arrays
- Nested structures

Strategy:
- If array → each item becomes a Document
- If object → entire object becomes one Document
"""

import json
from typing import List
from langchain_core.documents import Document

from .base import BaseLoader


class JSONLoader(BaseLoader):
    """
    Load JSON files.
    
    Handles both objects and arrays intelligently.
    """
    
    def load(self) -> List[Document]:
        """
        Parse JSON into Documents.
        
        Returns:
            List[Document]: Documents based on structure
        """
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            base_metadata = self._base_metadata()
            base_metadata["file_type"] = "json"
            
            # Handle arrays
            if isinstance(data, list):
                for idx, item in enumerate(data):
                    content = json.dumps(item, indent=2)
                    
                    metadata = base_metadata.copy()
                    metadata["index"] = idx
                    
                    documents.append(
                        Document(
                            page_content=content,
                            metadata=metadata
                        )
                    )
            
            # Handle objects
            elif isinstance(data, dict):
                content = json.dumps(data, indent=2)
                documents.append(
                    Document(
                        page_content=content,
                        metadata=base_metadata
                    )
                )
            
            return documents
        
        except Exception as e:
            raise RuntimeError(f"Failed to load JSON {self.file_path}: {e}")