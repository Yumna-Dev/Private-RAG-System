"""
Test Retrieval Module

Tests complete RAG pipeline with Groq.

Requirements:
1. GROQ_API_KEY in .env
2. Documents indexed in data/chroma

Run:
    python tests/test_retrieval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_env
from app.indexing import get_embeddings, create_vector_store
from app.retrieval import create_rag_pipeline, create_retriever, create_generator


def check_setup():
    """Verify setup"""
    print("🔍 Checking setup...\n")
    
    # Check API key
    api_key = get_env("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY not found in .env!")
        print("\nAdd to .env file:")
        print("GROQ_API_KEY=gsk_your_key_here")
        return False
    print(f"✓ API key found: {api_key[:20]}...")
    
    # Check vector store
    if not Path("data/chroma").exists():
        print("\n❌ No vector store found!")
        print("   Run: python tests/test_indexing.py")
        return False
    print("✓ Vector store exists\n")
    
    return True


def test_1_retriever():
    """Test: Document retrieval"""
    print("=== Test 1: Document Retrieval ===\n")
    
    try:
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        retriever = create_retriever(store, k=2)
        
        query = "AI and RAG"
        print(f"Query: '{query}'")
        
        docs = retriever.retrieve(query)
        print(f"✓ Retrieved {len(docs)} documents\n")
        
        if docs:
            print("📄 First document:")
            print(f"   Source: {docs[0].metadata.get('filename', 'Unknown')}")
            print(f"   Content: {docs[0].page_content[:100]}...\n")
    
    except Exception as e:
        print(f"✗ Error: {e}\n")


def test_2_generator():
    """Test: Answer generation"""
    print("=== Test 2: Answer Generator ===\n")
    
    try:
        generator = create_generator()
        print(f"✓ Generator initialized (model: {generator.model})\n")
        
        prompt = "What is 2+2?"
        print(f"Simple test: '{prompt}'")
        
        answer = generator.generate(prompt)
        print(f"Answer: {answer}\n")
    
    except Exception as e:
        print(f"✗ Error: {e}\n")


def test_3_rag_pipeline():
    """Test: Complete RAG"""
    print("=== Test 3: Complete RAG Pipeline ===\n")
    
    try:
        # Setup
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        rag = create_rag_pipeline(store, k=3)
        
        print("✓ RAG pipeline ready\n")
        
        # Ask question
        question = "What topics are covered in the documents?"
        print(f"❓ Question: {question}\n")
        print("🤔 Generating answer...\n")
        
        answer = rag.query(question)
        
        print("💡 Answer:")
        print("-" * 60)
        print(answer)
        print("-" * 60)
        
        # Show sources
        sources = rag.get_sources(question)
        print(f"\n📚 Used {len(sources)} source documents")
        for i, doc in enumerate(sources, 1):
            filename = doc.metadata.get('filename', 'Unknown')
            print(f"   {i}. {filename}")
        
        print("\n✅ RAG pipeline works!\n")
    
    except Exception as e:
        print(f"✗ Error: {e}\n")
        import traceback
        traceback.print_exc()


def test_4_streaming():
    """Test: Streaming responses"""
    print("=== Test 4: Streaming ===\n")
    
    try:
        embeddings = get_embeddings()
        store = create_vector_store(embeddings)
        rag = create_rag_pipeline(store, k=2)
        
        question = "Give a brief summary"
        print(f"❓ Question: {question}\n")
        print("💬 Streaming answer:")
        print("-" * 60)
        
        for token in rag.stream_query(question):
            print(token, end="", flush=True)
        
        print("\n" + "-" * 60)
        print("\n✅ Streaming works!\n")
    
    except Exception as e:
        print(f"✗ Error: {e}\n")


if __name__ == "__main__":
    print("🧪 Testing Retrieval Module\n")
    print("=" * 60)
    print()
    
    if not check_setup():
        print("\n❌ Setup incomplete! Fix the issues above.\n")
        sys.exit(1)
    
    # Run tests
    test_1_retriever()
    test_2_generator()
    test_3_rag_pipeline()
    test_4_streaming()
    
    print("=" * 60)
    print("✅ All retrieval tests complete!")
    print("\n🎯 Next: Try the complete example!")
    print("   python examples/complete_rag.py")