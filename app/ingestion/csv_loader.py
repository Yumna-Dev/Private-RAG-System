"""
CSV Loader

Strategy: Each row becomes a Document

Why?
- Enables row-level retrieval
- Preserves column structure
- Works for Q&A over tabular data

Format: "Column: value, Column: value..."
"""

import csv
from typing import List
from langchain_core.documents import Document

from .base import BaseLoader


class CSVLoader(BaseLoader):
    """
    Load CSV files.
    
    Each row becomes a Document with columns as key-value pairs.
    """
    
    def load(self) -> List[Document]:
        """
        Parse CSV into Documents.
        
        Returns:
            List[Document]: One Document per row
        """
        documents = []
        
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                for row_num, row in enumerate(reader, start=1):
                    # Format: "col1: val1, col2: val2"
                    content = ", ".join(
                        f"{k}: {v}" for k, v in row.items() if v
                    )
                    
                    if not content.strip():
                        continue
                    
                    metadata = self._base_metadata()
                    metadata.update({
                        "row": row_num,
                        "file_type": "csv"
                    })
                    
                    documents.append(
                        Document(
                            page_content=content,
                            metadata=metadata
                        )
                    )
            
            return documents
        
        except Exception as e:
            raise RuntimeError(f"Failed to load CSV {self.file_path}: {e}")