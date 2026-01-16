"""
Web Loader

Load content from URLs using LangChain's WebBaseLoader.

Why WebBaseLoader?
- Built-in support for multiple URLs
- BeautifulSoup integration
- Handles common web patterns

Usage:
    loader = WebLoader(["https://example.com", "https://example.org"])
    docs = loader.load()
"""

from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import WebBaseLoader
import bs4


class WebLoader:
    """
    Load content from web URLs.
    
    Note: This doesn't inherit from BaseLoader since it handles
    multiple URLs instead of a single file.
    """
    
    def __init__(self, urls: List[str], bs_kwargs: dict = None):
        """
        Initialize web loader.
        
        Args:
            urls: List of URLs to load
            bs_kwargs: Optional BeautifulSoup parsing arguments
        """
        self.urls = urls
        self.bs_kwargs = bs_kwargs or {}
    
    def load(self) -> List[Document]:
        """
        Load content from URLs.
        
        Returns:
            List[Document]: One Document per URL
        """
        try:
            loader = WebBaseLoader(
                web_paths=self.urls,
                bs_kwargs=self.bs_kwargs
            )
            
            docs = loader.load()
            
            # Add file_type to metadata
            for doc in docs:
                doc.metadata["file_type"] = "web"
            
            return docs
        
        except Exception as e:
            raise RuntimeError(f"Failed to load web content: {e}")


def load_web(
    urls: List[str],
    parse_only: bs4.SoupStrainer = None
) -> List[Document]:
    """
    Convenience function to load web content.
    
    Args:
        urls: List of URLs
        parse_only: Optional BeautifulSoup strainer to filter content
        
    Returns:
        List[Document]: Loaded documents
        
    Example:
        # Load specific sections
        strainer = bs4.SoupStrainer(class_=("post-content", "article"))
        docs = load_web(["https://blog.example.com"], parse_only=strainer)
    """
    bs_kwargs = {}
    if parse_only:
        bs_kwargs["parse_only"] = parse_only
    
    loader = WebLoader(urls, bs_kwargs)
    return loader.load()