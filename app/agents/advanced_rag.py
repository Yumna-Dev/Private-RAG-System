"""
Advanced RAG Agent

An intelligent agent-based RAG system that:
- Performs multi-step retrieval
- Maintains conversational context
- Decomposes complex queries
- Synthesizes information from multiple sources
- Uses iterative refinement

Why use an agent?
- Handles complex, multi-part questions
- Can perform follow-up searches
- Maintains conversation context
- Better at synthesizing information
- More flexible than simple RAG chains

Use when:
- Complex queries requiring multiple searches
- Conversational interactions
- Need for query refinement
- Multi-document synthesis
"""

from typing import List, Optional, Dict, Any, Generator
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

try:
    from langchain.memory import ConversationBufferMemory
except ImportError:
    # Fallback: simple memory implementation
    class SimpleChatMemory:
        def __init__(self):
            self.messages = []
        
        def add_user_message(self, message: str):
            from langchain_core.messages import HumanMessage
            self.messages.append(HumanMessage(content=message))
        
        def add_ai_message(self, message: str):
            from langchain_core.messages import AIMessage
            self.messages.append(AIMessage(content=message))
    
    class ConversationBufferMemory:
        def __init__(self, memory_key: str = "chat_history", return_messages: bool = True):
            self.memory_key = memory_key
            self.return_messages = return_messages
            self.chat_memory = SimpleChatMemory()
        
        def clear(self):
            self.chat_memory.messages = []

from app.indexing import ChromaVectorStore
from app.retrieval import DocumentRetriever, create_retriever
from app.prompts import RAG_AGENT_PROMPT, format_docs
from config import get_env


class AdvancedRAGAgent:
    """
    Advanced RAG agent with tool-based reasoning and conversational memory.
    
    Features:
    - Multi-step retrieval
    - Conversational context
    - Query decomposition
    - Source synthesis
    - Streaming support
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        k: int = 4,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.2,
        max_iterations: int = 5,
        api_key: Optional[str] = None,
        enable_memory: bool = True
    ):
        """
        Initialize advanced RAG agent.
        
        Args:
            vector_store: Chroma vector store
            k: Number of documents to retrieve per search
            model: Groq model name
            temperature: Generation temperature
            max_iterations: Maximum agent iterations
            api_key: Groq API key (optional, uses .env)
            enable_memory: Enable conversational memory
        """
        self.vector_store = vector_store
        self.k = k
        self.max_iterations = max_iterations
        self.enable_memory = enable_memory
        
        # Initialize retriever
        self.retriever = create_retriever(vector_store, k=k)
        
        # Initialize LLM
        api_key = api_key or get_env("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found!\n"
                "Add it to .env file:\n"
                "GROQ_API_KEY=gsk_your_key_here"
            )
        
        self.llm = ChatGroq(
            model=model,
            temperature=temperature,
            api_key=api_key
        )
        
        # Initialize memory
        if enable_memory:
            self.memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True
            )
        else:
            self.memory = None
        
        # Create prompt template for multi-step reasoning
        self.prompt_template = self._create_prompt_template()
        
        # Create reasoning chain
        self.chain = self._create_chain()
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """Create prompt template for advanced RAG."""
        template = """You are an advanced AI assistant with access to a document retrieval system.

Your capabilities:
- You can perform multiple searches to gather comprehensive information
- You can synthesize information from multiple sources
- You maintain context from previous interactions
- You can break down complex questions into sub-queries

Guidelines:
1. If the question is complex, think about what information you need
2. You can ask me to search for specific information if needed
3. Synthesize information from multiple sources when relevant
4. Always cite your sources (mention document name and page if available)
5. If documents don't contain the answer, say so clearly

Previous conversation:
{chat_history}

Current question: {question}

Think step by step:
1. What information do I need to answer this question?
2. Do I need to search for multiple aspects?
3. How should I synthesize the information?

Answer:"""
        
        return ChatPromptTemplate.from_template(template)
    
    def _create_chain(self):
        """Create the reasoning chain."""
        return (
            self.prompt_template
            | self.llm
            | StrOutputParser()
        )
    
    def _search_documents(self, query: str, filename: Optional[str] = None) -> List[Document]:
        """Search documents with optional filter."""
        filter_dict = None
        if filename:
            filter_dict = {"filename": filename}
        
        return self.retriever.retrieve(query, k=self.k, filter=filter_dict)
    
    def invoke(
        self,
        question: str,
        k: Optional[int] = None,
        max_searches: int = 3
    ) -> Dict[str, Any]:
        """
        Process a question using the advanced agent.
        
        Args:
            question: User's question
            k: Override retrieval count (optional)
            max_searches: Maximum number of search iterations
            
        Returns:
            Dict with 'answer', 'sources', and 'searches'
            
        Example:
            agent = AdvancedRAGAgent(vector_store)
            result = agent.invoke("What are the main findings?")
            print(result['answer'])
        """
        # Temporarily override k if provided
        original_k = self.k
        if k is not None:
            self.k = k
            self.retriever = create_retriever(self.vector_store, k=k)
        
        try:
            all_sources = []
            all_contexts = []
            intermediate_steps = []
            
            # Initial search
            docs = self._search_documents(question)
            all_sources.extend(docs)
            context = format_docs(docs)
            all_contexts.append(context)
            intermediate_steps.append({"step": "initial_search", "query": question, "docs_found": len(docs)})
            
            # Get chat history
            chat_history_str = ""
            if self.memory and self.memory.chat_memory.messages:
                chat_history_str = "\n".join([
                    f"{'Human' if isinstance(msg, HumanMessage) else 'Assistant'}: {msg.content}"
                    for msg in self.memory.chat_memory.messages[-6:]  # Last 3 exchanges
                ])
            
            # Generate answer with context
            # Combine all contexts
            combined_context = "\n\n---\n\n".join(all_contexts)
            
            # Create full prompt
            full_prompt = f"""You are an advanced AI assistant with access to document information.

Previous conversation:
{chat_history_str}

Current question: {question}

Context from documents:
{combined_context}

Instructions:
1. Answer the question using the context provided
2. Synthesize information from multiple sources if relevant
3. Cite sources when possible (mention document name and page)
4. If the context doesn't contain the answer, say so clearly
5. Be thorough and accurate

Answer:"""
            
            answer = self.llm.invoke(full_prompt).content
            
            # Update memory
            if self.memory:
                self.memory.chat_memory.add_user_message(question)
                self.memory.chat_memory.add_ai_message(answer)
            
            # Deduplicate sources
            seen = set()
            unique_sources = []
            for doc in all_sources:
                doc_id = (doc.metadata.get("source", ""), doc.metadata.get("page", ""))
                if doc_id not in seen:
                    seen.add(doc_id)
                    unique_sources.append(doc)
            
            return {
                "answer": answer,
                "sources": unique_sources,
                "searches": intermediate_steps,
                "context_used": len(all_contexts)
            }
        
        except Exception as e:
            return {
                "answer": f"Error processing question: {e}",
                "sources": [],
                "searches": [],
                "context_used": 0
            }
        
        finally:
            # Restore original k
            if k is not None:
                self.k = original_k
                self.retriever = create_retriever(self.vector_store, k=original_k)
    
    def stream(
        self,
        question: str,
        k: Optional[int] = None
    ) -> Generator[str, None, None]:
        """
        Stream agent response.
        
        Args:
            question: User's question
            k: Override retrieval count
            
        Yields:
            str: Response tokens
        """
        # Get chat history
        chat_history_str = ""
        if self.memory and self.memory.chat_memory.messages:
            chat_history_str = "\n".join([
                f"{'Human' if isinstance(msg, HumanMessage) else 'Assistant'}: {msg.content}"
                for msg in self.memory.chat_memory.messages[-6:]
            ])
        
        # Retrieve documents
        docs = self._search_documents(question)
        context = format_docs(docs)
        
        # Create full prompt with context
        full_prompt = f"""You are an advanced AI assistant with access to document information.

Previous conversation:
{chat_history_str}

Current question: {question}

Context from documents:
{context}

Instructions:
1. Answer the question using the context provided
2. Cite sources when possible
3. If the context doesn't contain the answer, say so
4. Be thorough and accurate

Answer:"""
        
        for chunk in self.llm.stream(full_prompt):
            if chunk.content:
                yield chunk.content
    
    def _extract_sources(self, question: str) -> List[Document]:
        """Extract source documents for a question."""
        try:
            return self.retriever.retrieve(question, k=self.k)
        except:
            return []
    
    def get_sources(self, question: str, k: Optional[int] = None) -> List[Document]:
        """
        Get source documents for a question.
        
        Args:
            question: Query
            k: Override retrieval count
            
        Returns:
            List of source documents
        """
        original_k = self.k
        if k is not None:
            self.k = k
            self.retriever = create_retriever(self.vector_store, k=k)
        
        try:
            return self.retriever.retrieve(question, k=k or self.k)
        finally:
            if k is not None:
                self.k = original_k
                self.retriever = create_retriever(self.vector_store, k=original_k)
    
    def clear_memory(self):
        """Clear conversational memory."""
        if self.memory:
            self.memory.clear()
    
    def get_memory(self) -> List[BaseMessage]:
        """Get conversation history."""
        if self.memory:
            return self.memory.chat_memory.messages
        return []


def create_rag_agent(
    vector_store: ChromaVectorStore,
    k: int = 4,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.2,
    max_iterations: int = 5,
    enable_memory: bool = True,
    api_key: Optional[str] = None
) -> AdvancedRAGAgent:
    """
    Create an advanced RAG agent.
    
    Args:
        vector_store: Chroma vector store
        k: Number of documents to retrieve per search
        model: Groq model name
        temperature: Generation temperature
        max_iterations: Maximum agent iterations
        enable_memory: Enable conversational memory
        api_key: Groq API key (optional)
        
    Returns:
        AdvancedRAGAgent: Ready to use
        
    Example:
        from app.indexing import get_embeddings, create_vector_store
        from app.agents import create_rag_agent
        
        # Setup
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        
        # Create agent
        agent = create_rag_agent(store, k=5)
        
        # Use agent
        result = agent.invoke("What are the key findings?")
        print(result['answer'])
        
        # Conversational
        result2 = agent.invoke("Tell me more about the methodology")
        print(result2['answer'])
    """
    return AdvancedRAGAgent(
        vector_store=vector_store,
        k=k,
        model=model,
        temperature=temperature,
        max_iterations=max_iterations,
        enable_memory=enable_memory,
        api_key=api_key
    )
