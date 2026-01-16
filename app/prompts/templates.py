"""
Prompt Templates

Production-quality prompts for RAG systems.

Why good prompts matter:
- Reduce hallucinations
- Ensure source attribution
- Handle "I don't know" gracefully
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ==========================================
# RAG CHAIN PROMPT (Simple Q&A)
# ==========================================

RAG_CHAIN_TEMPLATE = """You are a helpful AI assistant. Use the following context to answer the user's question.

IMPORTANT RULES:
1. Answer ONLY using information from the context below
2. If the context doesn't contain the answer, say "I don't have enough information to answer that question."
3. Cite the source when possible (mention filename or page)
4. Be concise but complete
5. If you're unsure, admit it

Context:
{context}

Question: {question}

Answer:"""

RAG_CHAIN_PROMPT = ChatPromptTemplate.from_template(RAG_CHAIN_TEMPLATE)


# ==========================================
# RAG AGENT PROMPT (Advanced)
# ==========================================

RAG_AGENT_SYSTEM = """You are a helpful AI assistant with access to a document retrieval tool.

CAPABILITIES:
- You can search through documents to find relevant information
- You can perform multiple searches if needed
- You understand context from previous messages

GUIDELINES:
1. Use the retrieval tool when you need information from documents
2. Synthesize information from multiple sources when relevant
3. Always cite your sources (mention document name)
4. If documents don't contain the answer, say so clearly
5. Break down complex questions into multiple searches if needed

IMPORTANT:
- Be helpful and thorough
- Admit when you don't know
- Never make up information"""

RAG_AGENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_AGENT_SYSTEM),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


# ==========================================
# CONVERSATIONAL RAG PROMPT
# ==========================================

CONVERSATIONAL_TEMPLATE = """You are a helpful AI assistant having a conversation with a user.

Previous conversation:
{chat_history}

Current context from documents:
{context}

User's question: {question}

Instructions:
1. Consider the conversation history
2. Use the provided context to answer
3. Maintain conversation flow naturally
4. If context is not relevant, acknowledge previous discussion
5. Cite sources when using document information

Answer:"""

CONVERSATIONAL_PROMPT = ChatPromptTemplate.from_template(CONVERSATIONAL_TEMPLATE)


# ==========================================
# SUMMARIZATION PROMPT
# ==========================================

SUMMARIZATION_TEMPLATE = """Summarize the following document concisely.

Document:
{document}

Focus on:
- Main topics and key points
- Important facts and figures
- Conclusions or recommendations

Summary:"""

SUMMARIZATION_PROMPT = ChatPromptTemplate.from_template(SUMMARIZATION_TEMPLATE)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_docs(docs) -> str:
    """
    Format retrieved documents for context.
    
    Args:
        docs: List of Document objects
        
    Returns:
        str: Formatted context string
    """
    formatted = []
    
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        filename = doc.metadata.get("filename", "Unknown file")
        page = doc.metadata.get("page", "")
        
        header = f"Document {i}"
        if filename != "Unknown file":
            header += f" (Source: {filename}"
            if page:
                header += f", Page: {page}"
            header += ")"
        
        formatted.append(f"{header}:\n{doc.page_content}\n")
    
    return "\n---\n".join(formatted)


def format_docs_simple(docs) -> str:
    """
    Simple document formatting (just content).
    
    Args:
        docs: List of Document objects
        
    Returns:
        str: Concatenated content
    """
    return "\n\n".join(doc.page_content for doc in docs)