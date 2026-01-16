"""
Retrieval Module

Core RAG functionality:
- Document retrieval
- Answer generation with Groq
- Complete RAG pipeline

Usage:
    from app.retrieval import RAGPipeline
    
    rag = RAGPipeline(vector_store)
    answer = rag.query("What is RAG?")
"""

from typing import Optional, List
from langchain_core.documents import Document

from .retriever import DocumentRetriever, create_retriever
from .generator import AnswerGenerator, create_generator
from app.indexing import ChromaVectorStore
from app.prompts import RAG_CHAIN_PROMPT


class RAGPipeline:
    """
    Complete RAG pipeline.
    
    Combines retrieval + generation.
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        k: int = 4,
        model: str = "llama-3.1-70b-versatile",
        temperature: float = 0.2,
        api_key: Optional[str] = None
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            vector_store: Vector store
            k: Number of documents to retrieve
            model: Groq model
            temperature: Generation temperature
            api_key: Groq API key (optional, uses .env)
        """
        self.retriever = create_retriever(vector_store, k=k)
        self.generator = create_generator(model=model, temperature=temperature, api_key=api_key)
        self.k = k
    
    def query(self, question: str, k: Optional[int] = None) -> str:
        """
        Ask a question (complete RAG).
        
        Args:
            question: User question
            k: Number of docs (optional)
            
        Returns:
            str: Generated answer
            
        Example:
            rag = RAGPipeline(vector_store)
            answer = rag.query("What is RAG?")
        """
        # Step 1: Retrieve
        docs = self.retriever.retrieve(question, k=k)
        
        if not docs:
            return "I don't have any relevant information to answer that question."
        
        # Step 2: Format context
        context = self.retriever._format_context(docs)
        
        # Step 3: Generate
        prompt = f"""Answer the question based ONLY on the following context.

Context:
{context}

Question: {question}

Instructions:
- Answer using ONLY the context above
- If context doesn't contain the answer, say "I don't have enough information"
- Be concise and accurate
- Cite sources when possible

Answer:"""
        
        answer = self.generator.generate(prompt)
        return answer
    
    def stream_query(self, question: str, k: Optional[int] = None):
        """
        Stream answer token by token.
        
        Args:
            question: User question
            k: Number of docs
            
        Yields:
            str: Answer tokens
        """
        # Retrieve
        docs = self.retriever.retrieve(question, k=k)
        
        if not docs:
            yield "I don't have any relevant information to answer that question."
            return
        
        # Format context
        context = self.retriever._format_context(docs)
        
        # Generate (streaming)
        prompt = f"""Answer the question based ONLY on the following context.

Context:
{context}

Question: {question}

Instructions:
- Answer using ONLY the context above
- If context doesn't contain the answer, say "I don't have enough information"
- Be concise and accurate

Answer:"""
        
        for token in self.generator.stream(prompt):
            yield token
    
    def get_sources(self, question: str, k: Optional[int] = None) -> List[Document]:
        """
        Get source documents used for answer.
        
        Args:
            question: User question
            k: Number of docs
            
        Returns:
            List[Document]: Source documents
        """
        return self.retriever.retrieve(question, k=k)


def create_rag_pipeline(
    vector_store: ChromaVectorStore,
    k: int = 4,
    model: str = "llama-3.1-70b-versatile",
    temperature: float = 0.2,
    api_key: Optional[str] = None
) -> RAGPipeline:
    """
    Create complete RAG pipeline.
    
    Args:
        vector_store: Vector store
        k: Number of docs to retrieve
        model: Groq model
        temperature: Generation temperature
        
    Returns:
        RAGPipeline: Ready to use
        
    Example:
        from app.indexing import get_embeddings, create_vector_store
        from app.retrieval import create_rag_pipeline
        
        # Setup
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        
        # Create RAG
        rag = create_rag_pipeline(store)
        
        # Ask questions
        answer = rag.query("What is RAG?")
        print(answer)
        
        # Stream
        for token in rag.stream_query("Explain more"):
            print(token, end="", flush=True)
    """
    return RAGPipeline(
        vector_store=vector_store,
        k=k,
        model=model,
        temperature=temperature,
        api_key=api_key
    )


__all__ = [
    # Main pipeline
    "RAGPipeline",
    "create_rag_pipeline",
    
    # Components
    "DocumentRetriever",
    "AnswerGenerator",
    "create_retriever",
    "create_generator",
]