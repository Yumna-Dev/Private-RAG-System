"""
Test Indexing Pipeline (Hugging Face)
- Splits documents into chunks
- Creates embeddings using Hugging Face
- Stores them in Chroma vector store
- Runs a sample similarity search
"""

import sys
from pathlib import Path

# ✅ ADD THIS - Fix import issue
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document
from app.indexing import chunk_documents, get_embeddings, index_documents   
from app.indexing.chunker import DocumentChunker

print("🚀 Starting indexing test...\n")

# -----------------------------
# 1️⃣ Load documents
# -----------------------------
# For testing, we create dummy documents
docs = [
    Document(page_content="This is the first test document. It talks about AI and RAG systems."),
    Document(page_content="Second document talks about Python and Hugging Face embeddings."),
    Document(page_content="Third document mentions vector stores and semantic search."),
]

print(f"✓ Loaded {len(docs)} documents\n")

# -----------------------------
# 2️⃣ Chunk documents
# -----------------------------
print("🔪 Chunking documents...")
chunker = DocumentChunker(chunk_size=50, chunk_overlap=10)  # small for test
chunks = chunker.chunk_documents(docs)
print(f"✓ Chunked into {len(chunks)} chunks")

stats = chunker.get_stats(chunks)
print(f"✓ Chunk stats: {stats}\n")

# -----------------------------
# 3️⃣ Initialize embeddings
# -----------------------------
print("🧬 Initializing Hugging Face embeddings...")
embeddings = get_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("✓ Embeddings ready!\n")

# -----------------------------
# 4️⃣ Create vector store & index
# -----------------------------
print("💾 Indexing documents...\n")
store = index_documents(
    docs,
    chunk_size=50,
    chunk_overlap=10,
    collection_name="test_rag",
    persist_directory="data/chroma_test",
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    show_progress=True
)

# -----------------------------
# 5️⃣ Run similarity search
# -----------------------------
print("\n🔍 Testing similarity search...")
query = "Tell me about AI"
results = store.similarity_search(query, k=3)

print(f"\n📊 Top {len(results)} results for query: '{query}'\n")
print("-" * 60)
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")
    print()

print("-" * 60)
print("\n✅ Indexing test complete!")
print(f"\n📂 Vector store saved at: data/chroma_test")
