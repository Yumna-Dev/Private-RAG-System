"""
Advanced RAG Agent Example

Demonstrates the advanced RAG agent with:
- Multi-step retrieval
- Conversational memory
- Complex query handling

Run:
    python examples/advanced_rag_agent.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_env
from app.ingestion import load_directory
from app.indexing import index_documents, get_embeddings, create_vector_store
from app.agents import create_rag_agent


def main():
    print("🚀 Advanced RAG Agent Demo")
    print("=" * 70)
    
    # Check API key
    if not get_env("GROQ_API_KEY"):
        print("\n❌ GROQ_API_KEY not set!")
        print("\nAdd to .env file:")
        print("GROQ_API_KEY=gsk_your_key_here")
        return
    
    print("✓ Groq API key found")
    
    # Setup vector store
    print("\n💾 Setting up vector store...")
    
    embeddings = get_embeddings()
    store = create_vector_store(
        embeddings,
        collection_name="rag_demo",
        persist_directory="data/chroma"
    )
    
    count = store.get_collection_count()
    
    if count == 0:
        print("   Indexing documents (first time)...")
        data_dir = Path("data/raw")
        if not data_dir.exists():
            print(f"\n❌ No documents in {data_dir}/")
            print("Add some files there first!")
            return
        
        docs = load_directory("data/raw")
        if not docs:
            print("\n❌ No supported documents found!")
            return
        
        store = index_documents(
            docs,
            collection_name="rag_demo",
            show_progress=True
        )
    else:
        print(f"✓ Using existing index ({count} chunks)")
    
    # Create advanced RAG agent
    print("\n🤖 Creating Advanced RAG Agent...")
    agent = create_rag_agent(
        store,
        k=3,
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        enable_memory=True
    )
    print("✓ Agent ready!")
    
    # Interactive Q&A
    print("\n" + "=" * 70)
    print("💬 Advanced RAG Agent Ready!")
    print("=" * 70)
    print("\nFeatures:")
    print("  - Multi-step retrieval")
    print("  - Conversational memory")
    print("  - Complex query handling")
    print("\nCommands:")
    print("  - Type your question")
    print("  - 'clear' - Clear conversation history")
    print("  - 'quit' - Exit")
    
    while True:
        print("\n" + "-" * 70)
        question = input("\n❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if question.lower() == 'clear':
            agent.clear_memory()
            print("✓ Conversation history cleared")
            continue
        
        if not question:
            continue
        
        print("\n🤔 Processing with advanced agent...")
        
        try:
            # Get response
            result = agent.invoke(question)
            
            print("\n💡 Answer:")
            print("-" * 70)
            print(result['answer'])
            print("-" * 70)
            
            # Show sources
            sources = result.get('sources', [])
            if sources:
                print(f"\n📚 Used {len(sources)} source(s):")
                for i, doc in enumerate(sources[:5], 1):  # Show first 5
                    filename = doc.metadata.get('filename', 'Unknown')
                    page = doc.metadata.get('page', '')
                    print(f"   {i}. {filename}", end="")
                    if page:
                        print(f" (Page {page})", end="")
                    print()
            
            # Show search steps
            searches = result.get('searches', [])
            if len(searches) > 1:
                print(f"\n🔍 Performed {len(searches)} search(es)")
        
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()
