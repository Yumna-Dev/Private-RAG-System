"""
Complete RAG System with Groq

End-to-end example:
1. Load documents
2. Index them
3. Create RAG pipeline (Groq)
4. Interactive Q&A

Requirements:
- Documents in data/raw/
- GROQ_API_KEY in .env

Run:
    python examples/complete_rag.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_env
from app.ingestion import load_directory
from app.indexing import index_documents, get_embeddings, create_vector_store
from app.retrieval import create_rag_pipeline


def main():
    print("🚀 Complete RAG System (Groq + Hugging Face)")
    print("=" * 70)
    
    # Check API key
    if not get_env("GROQ_API_KEY"):
        print("\n❌ GROQ_API_KEY not set!")
        print("\nAdd to .env file:")
        print("GROQ_API_KEY=gsk_your_key_here")
        print("\nGet free key: https://console.groq.com/keys")
        return
    
    print("✓ Groq API key found")
    
    # Check for documents
    data_dir = Path("data/raw")
    if not data_dir.exists() or not list(data_dir.glob("**/*")):
        print("\n❌ No documents in data/raw/")
        print("Add some files there first!")
        return
    
    # ==========================================
    # STEP 1: Setup Vector Store
    # ==========================================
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
        docs = load_directory("data/raw")
        store = index_documents(
            docs,
            collection_name="rag_demo",
            show_progress=True
        )
    else:
        print(f"✓ Using existing index ({count} chunks)")
    
    # ==========================================
    # STEP 2: Create RAG Pipeline
    # ==========================================
    print("\n🔗 Creating RAG pipeline (Groq LLM)...")
    rag = create_rag_pipeline(
        store,
        k=3,
        model="llama-3.3-70b-versatile"
    )
    print("✓ RAG ready!")
    
    # ==========================================
    # STEP 3: Interactive Q&A
    # ==========================================
    print("\n" + "=" * 70)
    print("💬 RAG System Ready! Ask questions about your documents")
    print("=" * 70)
    
    print("\n📝 Commands:")
    print("   - Type your question")
    print("   - 'sources' - Show last sources")
    print("   - 'quit' - Exit")
    
    last_question = None
    
    while True:
        print("\n" + "-" * 70)
        question = input("\n❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if question.lower() == 'sources':
            if last_question:
                sources = rag.get_sources(last_question)
                print(f"\n📚 Sources for: '{last_question}'")
                for i, doc in enumerate(sources, 1):
                    filename = doc.metadata.get('filename', 'Unknown')
                    page = doc.metadata.get('page', '')
                    print(f"   {i}. {filename}", end="")
                    if page:
                        print(f" (Page {page})", end="")
                    print()
            else:
                print("⚠️  Ask a question first!")
            continue
        
        if not question:
            continue
        
        last_question = question
        
        print("\n🤔 Thinking...")
        
        try:
            # Stream answer
            print("\n💡 Answer:")
            print("-" * 70)
            
            for token in rag.stream_query(question):
                print(token, end="", flush=True)
            
            print("\n" + "-" * 70)
            
            # Show source count
            sources = rag.get_sources(question)
            print(f"\n📚 Used {len(sources)} sources (type 'sources' to see)")
        
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()