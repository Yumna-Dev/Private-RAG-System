"""
Fast RAG Chain

Simple, fast RAG implementation:
Query → Retrieve → Generate → Answer

Use this when:
- Simple Q&A needed
- Low latency required
- Straightforward queries

Single LLM call per query.
"""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

from app.prompts import RAG_CHAIN_PROMPT, format_docs
from app.indexing import ChromaVectorStore


class FastRAGChain:
    """
    Fast RAG chain with single LLM call.
    
    Flow:
    1. User asks question
    2. Retrieve relevant docs
    3. Format context
    4. Generate answer
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        llm: Optional[ChatGoogleGenerativeAI] = None,
        k: int = 4,
        api_key: Optional[str] = None
    ):
        """
        Initialize RAG chain.
        
        Args:
            vector_store: Vector store for retrieval
            llm: Language model (optional, creates default)
            k: Number of documents to retrieve
            api_key: Google API key (for LLM)
        """
        self.vector_store = vector_store
        self.k = k
        
        # Initialize LLM
        if llm is None:
            import os
            api_key = api_key or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Google API key required!")
            
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=api_key,
                temperature=0.2,  # Low for factual answers
            )
        else:
            self.llm = llm
        
        # Build chain
        self.chain = self._build_chain()
    
    def _build_chain(self):
        """Build the RAG chain."""
        
        def retrieve(question: str) -> List[Document]:
            """Retrieve relevant documents."""
            return self.vector_store.similarity_search(question, k=self.k)
        
        # Chain: Question → Retrieve → Format → LLM → Parse
        chain = (
            {
                "context": lambda x: format_docs(retrieve(x["question"])),
                "question": lambda x: x["question"]
            }
            | RAG_CHAIN_PROMPT
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def invoke(self, question: str) -> str:
        """
        Ask a question.
        
        Args:
            question: User's question
            
        Returns:
            str: Generated answer
            
        Example:
            chain = FastRAGChain(vector_store)
            answer = chain.invoke("What is RAG?")
            print(answer)
        """
        return self.chain.invoke({"question": question})
    
    def stream(self, question: str):
        """
        Stream the answer token by token.
        
        Args:
            question: User's question
            
        Yields:
            str: Tokens as they're generated
            
        Example:
            for token in chain.stream("What is RAG?"):
                print(token, end="", flush=True)
        """
        for token in self.chain.stream({"question": question}):
            yield token
    
    def get_relevant_docs(self, question: str) -> List[Document]:
        """
        Get relevant documents without generating answer.
        
        Args:
            question: Query
            
        Returns:
            List[Document]: Retrieved documents
        """
        return self.vector_store.similarity_search(question, k=self.k)


def create_rag_chain(
    vector_store: ChromaVectorStore,
    model: str = "gemini-1.5-flash",
    temperature: float = 0.2,
    k: int = 4,
    api_key: Optional[str] = None
) -> FastRAGChain:
    """
    Create a RAG chain with custom settings.
    
    Args:
        vector_store: Vector store
        model: Model name
        temperature: LLM temperature
        k: Number of docs to retrieve
        api_key: Google API key
        
    Returns:
        FastRAGChain: Ready to use
        
    Example:
        from app.indexing import create_vector_store, get_embeddings
        from app.chains import create_rag_chain
        
        # Setup
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        
        # Create chain
        chain = create_rag_chain(store)
        
        # Ask questions
        answer = chain.invoke("What is RAG?")
    """
    import os
    
    api_key = api_key or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Google API key required!")
    
    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
    )
    
    return FastRAGChain(
        vector_store=vector_store,
        llm=llm,
        k=k
    )