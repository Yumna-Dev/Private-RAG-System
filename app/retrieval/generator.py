"""
Answer Generator with Groq

Generates answers using Groq LLM.

Uses .env config for API key management.
"""

from typing import Optional, Generator
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import get_env


class AnswerGenerator:
    """
    Generates answers using Groq LLM.
    
    Features:
    - Configurable models
    - Streaming support
    - Temperature control
    """
    
    def __init__(
        self,
        model: str = "llama-3.1-70b-versatile",
        temperature: float = 0.2,
        api_key: Optional[str] = None
    ):
        """
        Initialize generator.
        
        Args:
            model: Groq model name
            temperature: Generation temperature (0-1)
            api_key: Groq API key (optional, uses .env)
        """
        # Get API key from config
        self.api_key = api_key or get_env("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found!\n"
                "Add it to .env file:\n"
                "GROQ_API_KEY=gsk_your_key_here"
            )
        
        # Initialize Groq LLM
        self.llm = ChatGroq(
            model=model,
            temperature=temperature,
            api_key=self.api_key
        )
        
        self.model = model
        self.temperature = temperature
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None
    ) -> str:
        """
        Generate answer.
        
        Args:
            prompt: User question or prompt
            context: Retrieved context (optional)
            
        Returns:
            str: Generated answer
        """
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
        else:
            full_prompt = prompt
        
        response = self.llm.invoke(full_prompt)
        return response.content
    
    def generate_with_template(
        self,
        template: ChatPromptTemplate,
        **kwargs
    ) -> str:
        """
        Generate using a prompt template.
        
        Args:
            template: ChatPromptTemplate
            **kwargs: Template variables
            
        Returns:
            str: Generated answer
        """
        chain = template | self.llm | StrOutputParser()
        return chain.invoke(kwargs)
    
    def stream(
        self,
        prompt: str,
        context: Optional[str] = None
    ) -> Generator[str, None, None]:
        """
        Stream answer token by token.
        
        Args:
            prompt: User question
            context: Retrieved context
            
        Yields:
            str: Tokens
            
        Example:
            for token in generator.stream("What is RAG?"):
                print(token, end="", flush=True)
        """
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
        else:
            full_prompt = prompt
        
        for chunk in self.llm.stream(full_prompt):
            if chunk.content:
                yield chunk.content


def create_generator(
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.2,
    api_key: Optional[str] = None
) -> AnswerGenerator:
    """
    Create an answer generator.
    
    Args:
        model: Groq model name
        temperature: Generation temperature
        api_key: API key (optional, uses .env)
        
    Returns:
        AnswerGenerator: Ready to use
        
    Available Models:
    - llama-3.1-70b-versatile (recommended, smart)
    - llama-3.1-8b-instant (fast)
    - mixtral-8x7b-32768 (balanced)
    - gemma2-9b-it (efficient)
    
    Example:
        from app.retrieval import create_generator
        
        generator = create_generator()
        answer = generator.generate(
            prompt="What is RAG?",
            context="RAG stands for..."
        )
    """
    return AnswerGenerator(
        model=model,
        temperature=temperature,
        api_key=api_key
    )