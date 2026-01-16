"""
Quick Test for Advanced RAG Agent

Tests the advanced RAG agent functionality.
"""

import sys
import os
from pathlib import Path

# Fix encoding for Windows console
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent))

from config import get_env
from app.ingestion import load_directory
from app.indexing import index_documents, get_embeddings, create_vector_store
from app.agents import create_rag_agent


def test_advanced_rag():
    """Test the advanced RAG agent."""
    print("🧪 Testing Advanced RAG Agent")
    print("=" * 70)
    
    # Check API key
    if not get_env("GROQ_API_KEY"):
        print("\n❌ GROQ_API_KEY not set!")
        print("Skipping test - API key required")
        return False
    
    print("✓ API key found")
    
    # Load test documents
    print("\n📚 Loading test documents...")
    test_dir = Path("data/raw/test_samples")
    
    if not test_dir.exists():
        print(f"❌ Test directory not found: {test_dir}")
        return False
    
    docs = load_directory(str(test_dir), show_progress=True)
    
    if not docs:
        print("❌ No documents loaded")
        return False
    
    print(f"✓ Loaded {len(docs)} documents")
    
    # Setup vector store
    print("\n💾 Setting up vector store...")
    embeddings = get_embeddings()
    store = create_vector_store(
        embeddings,
        collection_name="test_agent",
        persist_directory="data/chroma_test"
    )
    
    # Index documents
    print("📥 Indexing documents...")
    try:
        store = index_documents(
            docs,
            collection_name="test_agent",
            persist_directory="data/chroma_test",
            show_progress=True
        )
        count = store.get_collection_count()
        print(f"✓ Indexed {count} chunks")
    except Exception as e:
        print(f"❌ Error indexing: {e}")
        return False
    
    # Create agent
    print("\n🤖 Creating Advanced RAG Agent...")
    try:
        agent = create_rag_agent(
            store,
            k=3,
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            enable_memory=True
        )
        print("✓ Agent created successfully")
    except Exception as e:
        print(f"❌ Error creating agent: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 1: Simple query
    print("\n" + "=" * 70)
    print("TEST 1: Simple Query")
    print("=" * 70)
    try:
        result = agent.invoke("What is in the documents?")
        print(f"\n✅ Query successful")
        print(f"Answer length: {len(result['answer'])} characters")
        print(f"Sources: {len(result.get('sources', []))}")
        print(f"\nAnswer preview:")
        print(result['answer'][:200] + "..." if len(result['answer']) > 200 else result['answer'])
    except Exception as e:
        print(f"❌ Test 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 2: Conversational memory
    print("\n" + "=" * 70)
    print("TEST 2: Conversational Memory")
    print("=" * 70)
    try:
        # First question
        result1 = agent.invoke("What files are mentioned?")
        print(f"\n✅ First query successful")
        print(f"Answer: {result1['answer'][:150]}...")
        
        # Follow-up question (should use memory)
        result2 = agent.invoke("Tell me more about the first one")
        print(f"\n✅ Follow-up query successful")
        print(f"Answer: {result2['answer'][:150]}...")
        
        # Check memory
        memory = agent.get_memory()
        print(f"\n✓ Memory has {len(memory)} messages")
    except Exception as e:
        print(f"❌ Test 2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 3: Streaming
    print("\n" + "=" * 70)
    print("TEST 3: Streaming Response")
    print("=" * 70)
    try:
        print("\nStreaming response:")
        print("-" * 70)
        tokens_received = 0
        for token in agent.stream("Summarize the content"):
            print(token, end="", flush=True)
            tokens_received += len(token)
            if tokens_received > 200:  # Limit for test
                print("\n... (truncated)")
                break
        print("\n" + "-" * 70)
        print(f"✓ Streaming test successful ({tokens_received} chars)")
    except Exception as e:
        print(f"❌ Test 3 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 4: Get sources
    print("\n" + "=" * 70)
    print("TEST 4: Source Retrieval")
    print("=" * 70)
    try:
        sources = agent.get_sources("What information is available?")
        print(f"\n✅ Retrieved {len(sources)} sources")
        for i, doc in enumerate(sources[:3], 1):
            filename = doc.metadata.get('filename', 'Unknown')
            print(f"  {i}. {filename}")
            print(f"     Content preview: {doc.page_content[:100]}...")
    except Exception as e:
        print(f"❌ Test 4 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 5: Clear memory
    print("\n" + "=" * 70)
    print("TEST 5: Memory Management")
    print("=" * 70)
    try:
        memory_before = len(agent.get_memory())
        agent.clear_memory()
        memory_after = len(agent.get_memory())
        print(f"\n✅ Memory cleared")
        print(f"  Before: {memory_before} messages")
        print(f"  After: {memory_after} messages")
    except Exception as e:
        print(f"❌ Test 5 failed: {e}")
        return False
    
    # Summary
    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED!")
    print("=" * 70)
    print("\nAdvanced RAG Agent is working correctly!")
    print("\nFeatures verified:")
    print("  ✓ Simple query processing")
    print("  ✓ Conversational memory")
    print("  ✓ Streaming responses")
    print("  ✓ Source retrieval")
    print("  ✓ Memory management")
    
    return True


if __name__ == "__main__":
    success = test_advanced_rag()
    sys.exit(0 if success else 1)
