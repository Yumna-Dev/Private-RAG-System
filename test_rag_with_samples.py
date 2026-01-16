"""
Test RAG System with Sample Files

Tests the RAG system with realistic sample files and questions.
"""

import sys
import os
from pathlib import Path

# Fix encoding for Windows console
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).parent))

from config import get_env
from app.ingestion import load_directory, load_document
from app.indexing import index_documents, get_embeddings, create_vector_store
from app.retrieval import create_rag_pipeline
from app.agents import create_rag_agent


def test_questions(rag_system, questions, system_name="RAG"):
    """Test a set of questions."""
    print(f"\n{'='*70}")
    print(f"Testing {system_name}")
    print('='*70)
    
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n[Question {i}/{len(questions)}]")
        print(f"Q: {question}")
        print("-" * 70)
        
        try:
            if hasattr(rag_system, 'invoke'):
                # Advanced agent
                result = rag_system.invoke(question)
                answer = result.get('answer', 'No answer')
                sources = result.get('sources', [])
            else:
                # Simple RAG pipeline
                answer = rag_system.query(question)
                sources = rag_system.get_sources(question)
            
            print(f"A: {answer[:300]}..." if len(answer) > 300 else f"A: {answer}")
            print(f"\n📚 Sources: {len(sources)} document(s)")
            
            results.append({
                'question': question,
                'answer': answer,
                'sources': len(sources),
                'success': True
            })
            
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append({
                'question': question,
                'answer': f"Error: {e}",
                'sources': 0,
                'success': False
            })
    
    return results


def main():
    print("🧪 RAG System Test with Sample Files")
    print("=" * 70)
    
    # Check API key
    if not get_env("GROQ_API_KEY"):
        print("\n❌ GROQ_API_KEY not set!")
        print("Please set GROQ_API_KEY in .env file")
        return
    
    print("✓ API key found")
    
    # Load documents
    print("\n📚 Loading sample documents...")
    data_dir = Path("data/raw")
    
    # Load specific files
    files_to_load = [
        "MacBook_Company_Policy.pdf",
        "customer_inventory_medicines.csv",
        "foundation_knowledge_base.txt"
    ]
    
    all_docs = []
    for filename in files_to_load:
        filepath = data_dir / filename
        if filepath.exists():
            try:
                docs = load_document(str(filepath))
                all_docs.extend(docs)
                print(f"✓ Loaded {filename}: {len(docs)} document(s)")
            except Exception as e:
                print(f"⚠️  Could not load {filename}: {e}")
        else:
            print(f"⚠️  File not found: {filename}")
    
    if not all_docs:
        print("\n❌ No documents loaded. Trying to load all files from directory...")
        all_docs = load_directory(str(data_dir), show_progress=True)
    
    if not all_docs:
        print("\n❌ No documents found!")
        return
    
    print(f"\n✓ Total documents loaded: {len(all_docs)}")
    
    # Index documents
    print("\n💾 Indexing documents...")
    try:
        embeddings = get_embeddings()
        store = create_vector_store(
            embeddings,
            collection_name="test_samples",
            persist_directory="data/chroma_test"
        )
        
        store = index_documents(
            all_docs,
            collection_name="test_samples",
            persist_directory="data/chroma_test",
            show_progress=True
        )
        
        count = store.get_collection_count()
        print(f"✓ Indexed {count} chunks")
    except Exception as e:
        print(f"❌ Error indexing: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test questions
    pdf_questions = [
        "Who owns the MacBooks issued to employees?",
        "What security features must be enabled on company MacBooks?",
        "What should an employee do if a MacBook is damaged or lost?",
        "Is installing unapproved software allowed?",
        "When must a MacBook be returned?"
    ]
    
    csv_questions = [
        "Which medicines are supplied by ABC Pharma?",
        "What is the quantity of Ibuprofen in stock?",
        "Which medicine will expire first?",
        "List all medicines under the Antibiotic category.",
        "How many total medicines are currently in inventory?"
    ]
    
    txt_questions = [
        "What are the operating hours of the business?",
        "What is the rule for handling expired medicines?",
        "Within how many hours must customer complaints be resolved?",
        "Is sharing customer data with third parties allowed?",
        "What type of business is HealthPlus Medical Store?"
    ]
    
    cross_doc_questions = [
        "Can an employee store customer inventory data on their MacBook?",
        "What happens if expired medicines are found during business hours?",
        "Which policies apply when handling confidential customer data?",
        "Does company policy support compliance with drug authority regulations?",
        "Summarize security and privacy responsibilities for employees."
    ]
    
    # Create RAG systems
    print("\n🤖 Creating RAG systems...")
    
    # Simple RAG
    simple_rag = create_rag_pipeline(
        store,
        k=5,
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )
    print("✓ Simple RAG pipeline created")
    
    # Advanced Agent
    advanced_agent = create_rag_agent(
        store,
        k=5,
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        enable_memory=True
    )
    print("✓ Advanced RAG agent created")
    
    # Test with Simple RAG
    print("\n" + "="*70)
    print("TESTING WITH SIMPLE RAG PIPELINE")
    print("="*70)
    
    print("\n📄 PDF Policy Questions:")
    pdf_results_simple = test_questions(simple_rag, pdf_questions[:3], "Simple RAG - PDF")
    
    print("\n📊 CSV Inventory Questions:")
    csv_results_simple = test_questions(simple_rag, csv_questions[:3], "Simple RAG - CSV")
    
    print("\n📝 TXT Foundation Questions:")
    txt_results_simple = test_questions(simple_rag, txt_questions[:3], "Simple RAG - TXT")
    
    print("\n🔗 Cross-Document Questions:")
    cross_results_simple = test_questions(simple_rag, cross_doc_questions[:2], "Simple RAG - Cross-Doc")
    
    # Test with Advanced Agent
    print("\n" + "="*70)
    print("TESTING WITH ADVANCED RAG AGENT")
    print("="*70)
    
    print("\n📄 PDF Policy Questions:")
    pdf_results_advanced = test_questions(advanced_agent, pdf_questions[:3], "Advanced Agent - PDF")
    
    print("\n📊 CSV Inventory Questions:")
    csv_results_advanced = test_questions(advanced_agent, csv_questions[:3], "Advanced Agent - CSV")
    
    print("\n📝 TXT Foundation Questions:")
    txt_results_advanced = test_questions(advanced_agent, txt_questions[:3], "Advanced Agent - TXT")
    
    print("\n🔗 Cross-Document Questions:")
    cross_results_advanced = test_questions(advanced_agent, cross_doc_questions[:2], "Advanced Agent - Cross-Doc")
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    all_simple = pdf_results_simple + csv_results_simple + txt_results_simple + cross_results_simple
    all_advanced = pdf_results_advanced + csv_results_advanced + txt_results_advanced + cross_results_advanced
    
    simple_success = sum(1 for r in all_simple if r['success'])
    advanced_success = sum(1 for r in all_advanced if r['success'])
    
    print(f"\nSimple RAG: {simple_success}/{len(all_simple)} questions answered successfully")
    print(f"Advanced Agent: {advanced_success}/{len(all_advanced)} questions answered successfully")
    
    print("\n✅ Testing complete!")
    print("\nYou can now use the Streamlit UI to interact with these documents:")
    print("  uv run streamlit run main.py")


if __name__ == "__main__":
    main()
