# ✨ RAG Gold

<div align="center">

**A Production-Ready Retrieval-Augmented Generation (RAG) System**

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52+-red.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-1.2+-green.svg)](https://www.langchain.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Features](#-features) • [Installation](#-installation) • [Quick Start](#-quick-start) • [Documentation](#-documentation) • [Examples](#-examples)

</div>

---

## 📖 Overview

**RAG Gold** is a comprehensive, production-ready Retrieval-Augmented Generation system that enables you to build intelligent Q&A applications over your documents. It combines state-of-the-art embedding models, vector databases, and large language models to provide accurate, context-aware answers with source citations.

### Why RAG Gold?

- 🚀 **Fast & Efficient**: Powered by Groq's ultra-fast LLM inference
- 📚 **Multi-Format Support**: Handles PDF, DOCX, CSV, JSON, HTML, and more
- 🎯 **Accurate Retrieval**: Semantic search with Hugging Face embeddings
- 💾 **Persistent Storage**: ChromaDB for reliable vector storage
- 🎨 **Modern UI**: Beautiful Streamlit interface for easy interaction
- 🔧 **Production-Ready**: Modular architecture, error handling, and best practices

---

## ✨ Features

### Core Capabilities

- **📥 Document Ingestion**
  - Support for multiple file formats (PDF, DOCX, TXT, MD, CSV, JSON, HTML)
  - Batch processing from directories
  - Web URL loading
  - Automatic format detection

- **🔍 Intelligent Indexing**
  - Text chunking with configurable overlap
  - Embedding generation using Hugging Face models
  - Vector storage with ChromaDB
  - Persistent index management

- **💬 Interactive Q&A**
  - Streaming responses for real-time feedback
  - Source citation and attribution
  - Context-aware answers
  - Chat history management

- **⚙️ Flexible Configuration**
  - Multiple LLM model support (Llama, Mixtral, Gemma)
  - Adjustable temperature and retrieval parameters
  - Customizable chunking strategies
  - Environment-based configuration

### Technical Highlights

- **Modular Architecture**: Clean separation of concerns (ingestion, indexing, retrieval, generation)
- **Type Safety**: Full type hints throughout the codebase
- **Error Handling**: Robust error handling and user feedback
- **Extensibility**: Easy to add new loaders, models, or features
- **Performance**: Optimized for speed with batch processing and streaming

---

## 🚀 Installation

### Prerequisites

- Python 3.13 or higher
- pip or uv package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/rag_gold.git
cd rag_gold
```

### Step 2: Install Dependencies

Using **uv** (recommended):

```bash
uv sync
```

Using **pip**:

```bash
pip install -r requirements.txt
```

### Step 3: Set Up Environment Variables

Create a `.env` file in the project root:

```env
# Required: Groq API Key (get one free at https://console.groq.com/keys)
GROQ_API_KEY=gsk_your_groq_api_key_here

# Optional: Google API Key (if using Gemini models)
GOOGLE_API_KEY=your_google_api_key_here
```

### Step 4: Verify Installation

```bash
python -c "from app.ingestion import get_supported_formats; print(get_supported_formats())"
```

---

## 🎯 Quick Start

### Option 1: Streamlit UI (Recommended)

Launch the interactive web interface:

```bash
streamlit run streamlit_app.py
```

Then:
1. Navigate to the **Upload Documents** tab
2. Upload your documents or load from `data/raw/` directory
3. Wait for indexing to complete
4. Switch to the **Chat** tab and start asking questions!

### Option 2: Command Line

Run the complete RAG example:

```bash
python examples/complete_rag.py
```

This will:
1. Load documents from `data/raw/`
2. Index them (if not already indexed)
3. Start an interactive Q&A session

### Option 3: Python API

```python
from app.ingestion import load_directory
from app.indexing import index_documents
from app.retrieval import create_rag_pipeline

# Load documents
docs = load_directory("data/raw/")

# Index documents
store = index_documents(docs, collection_name="my_docs")

# Create RAG pipeline
rag = create_rag_pipeline(store, model="llama-3.3-70b-versatile")

# Ask questions
answer = rag.query("What is the main topic?")
print(answer)

# Stream responses
for token in rag.stream_query("Tell me more"):
    print(token, end="", flush=True)
```

---

## 📚 Documentation

### Project Structure

```
rag_gold/
├── app/
│   ├── ingestion/          # Document loaders
│   │   ├── pdf_loader.py
│   │   ├── docx_loader.py
│   │   ├── csv_loader.py
│   │   └── loader_factory.py
│   ├── indexing/           # Embedding & vector storage
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   └── vector_store.py
│   ├── retrieval/          # RAG pipeline
│   │   ├── retriever.py
│   │   └── generator.py
│   ├── chains/             # LangChain integrations
│   │   └── rag_chain.py
│   └── prompts/            # Prompt templates
│       └── templates.py
├── config/                 # Configuration
│   └── config.py
├── data/                   # Data storage
│   ├── raw/               # Input documents
│   └── chroma/            # Vector database
├── examples/               # Example scripts
│   └── complete_rag.py
├── tests/                  # Test suite
├── streamlit_app.py       # Streamlit UI
└── README.md
```

### Key Components

#### 1. Document Ingestion (`app/ingestion/`)

Load documents from various formats:

```python
from app.ingestion import load_document, load_directory, load_web

# Single file
docs = load_document("report.pdf")

# Directory
docs = load_directory("data/raw/")

# Web URLs
docs = load_web(["https://example.com/article"])
```

**Supported Formats:**
- Documents: `.pdf`, `.docx`
- Text: `.txt`, `.md`, `.py`, `.js`, `.java`, `.cpp`, `.c`, `.go`, `.rs`
- Data: `.csv`, `.json`
- Web: `.html`, `.htm`

#### 2. Indexing (`app/indexing/`)

Transform documents into searchable vectors:

```python
from app.indexing import index_documents, get_embeddings, create_vector_store

# Get embeddings
embeddings = get_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create vector store
store = create_vector_store(embeddings, collection_name="my_docs")

# Index documents
store = index_documents(
    documents=docs,
    chunk_size=1000,
    chunk_overlap=200,
    collection_name="my_docs"
)
```

#### 3. Retrieval & Generation (`app/retrieval/`)

Query your documents:

```python
from app.retrieval import create_rag_pipeline

# Create pipeline
rag = create_rag_pipeline(
    vector_store=store,
    k=3,  # Number of documents to retrieve
    model="llama-3.3-70b-versatile",
    temperature=0.2
)

# Query
answer = rag.query("What is the main topic?")

# Stream
for token in rag.stream_query("Explain more"):
    print(token, end="")

# Get sources
sources = rag.get_sources("What is RAG?")
```

#### 4. RAG Chain (`app/chains/`)

Use LangChain-based RAG chain:

```python
from app.chains import create_rag_chain

chain = create_rag_chain(
    vector_store=store,
    model="gemini-1.5-flash",
    k=4
)

answer = chain.invoke("What is RAG?")
```

---

## 🎨 Streamlit UI Features

The Streamlit interface provides a user-friendly way to interact with RAG Gold:

### 💬 Chat Tab
- Interactive Q&A interface
- Streaming responses
- Source citation display
- Chat history management

### 📤 Upload Documents Tab
- File uploader for multiple formats
- Directory loading
- Progress tracking
- Automatic indexing

### 📊 System Status Tab
- Index statistics
- Configuration overview
- Supported formats list
- System information

### ⚙️ Sidebar Settings
- Model selection (Llama, Mixtral, Gemma)
- Temperature control
- Retrieval parameters (k)
- Chunking configuration
- Vector store management

---

## 🔧 Configuration

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Groq API key for LLM inference |
| `GOOGLE_API_KEY` | No | Google API key (for Gemini models) |

### Model Options

**Groq Models:**
- `llama-3.3-70b-versatile` - Recommended, best quality
- `llama-3.1-70b-versatile` - High quality
- `llama-3.1-8b-instant` - Fast inference
- `mixtral-8x7b-32768` - Balanced performance
- `gemma2-9b-it` - Efficient

**Google Models:**
- `gemini-1.5-flash` - Fast and efficient
- `gemini-1.5-pro` - Higher quality

### Embedding Models

Default: `sentence-transformers/all-MiniLM-L6-v2`

You can use any Hugging Face sentence-transformers model:
- `all-mpnet-base-v2` - Higher quality, slower
- `all-MiniLM-L6-v2` - Fast, good quality (default)
- `paraphrase-multilingual-MiniLM-L12-v2` - Multilingual

---

## 📝 Examples

### Example 1: Basic RAG Pipeline

```python
from app.ingestion import load_directory
from app.indexing import index_documents
from app.retrieval import create_rag_pipeline

# Load and index
docs = load_directory("data/raw/")
store = index_documents(docs)

# Create RAG
rag = create_rag_pipeline(store)

# Query
answer = rag.query("What are the key findings?")
print(answer)
```

### Example 2: Custom Configuration

```python
from app.indexing import index_documents, get_embeddings, create_vector_store
from app.retrieval import create_rag_pipeline

# Custom embeddings
embeddings = get_embeddings("all-mpnet-base-v2")

# Custom vector store
store = create_vector_store(
    embeddings,
    collection_name="research_papers",
    persist_directory="data/chroma_research"
)

# Index with custom chunking
store = index_documents(
    docs,
    chunk_size=1500,
    chunk_overlap=300,
    collection_name="research_papers"
)

# Custom RAG pipeline
rag = create_rag_pipeline(
    store,
    k=5,
    model="llama-3.1-70b-versatile",
    temperature=0.1
)
```

### Example 3: Streaming Responses

```python
rag = create_rag_pipeline(store)

question = "Explain the methodology in detail"

print("Answer: ", end="", flush=True)
for token in rag.stream_query(question):
    print(token, end="", flush=True)
print()  # New line
```

### Example 4: Source Citation

```python
rag = create_rag_pipeline(store)

answer = rag.query("What is the conclusion?")
sources = rag.get_sources("What is the conclusion?")

print("Answer:", answer)
print("\nSources:")
for i, doc in enumerate(sources, 1):
    filename = doc.metadata.get('filename', 'Unknown')
    page = doc.metadata.get('page', '')
    print(f"{i}. {filename} (Page {page})")
```

---

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_ingestion.py

# With coverage
python -m pytest tests/ --cov=app
```

---

## 🛠️ Development

### Adding a New Document Loader

1. Create a new loader in `app/ingestion/`:

```python
from app.ingestion.base import BaseLoader
from langchain_core.documents import Document

class MyCustomLoader(BaseLoader):
    def load(self) -> List[Document]:
        # Your loading logic
        return documents
```

2. Register it in `loader_factory.py`:

```python
LOADERS[".myext"] = MyCustomLoader
```

### Adding a New LLM Provider

1. Create a generator in `app/retrieval/`:

```python
from langchain_core.language_models import BaseChatModel

class MyLLMGenerator:
    def __init__(self, model: str):
        self.llm = YourLLM(model=model)
    
    def generate(self, prompt: str) -> str:
        return self.llm.invoke(prompt)
```

2. Integrate with RAG pipeline in `app/retrieval/retriever.py`

---

## 📊 Performance Tips

1. **Chunk Size**: Optimal range is 500-1500 characters
2. **Chunk Overlap**: 10-20% of chunk size works well
3. **Retrieval Count (k)**: Start with 3-5 documents
4. **Embedding Model**: Use `all-MiniLM-L6-v2` for speed, `all-mpnet-base-v2` for quality
5. **Batch Processing**: Process documents in batches for large datasets

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [LangChain](https://www.langchain.com/) for the RAG framework
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [Hugging Face](https://huggingface.co/) for embeddings
- [Groq](https://groq.com/) for fast LLM inference
- [Streamlit](https://streamlit.io/) for the UI framework

---

## 📧 Support

For questions, issues, or feature requests, please open an issue on GitHub.

---

<div align="center">

**Made with ❤️ using RAG Gold**

[⭐ Star this repo](https://github.com/yourusername/rag_gold) • [🐛 Report Bug](https://github.com/yourusername/rag_gold/issues) • [💡 Request Feature](https://github.com/yourusername/rag_gold/issues)

</div>
"# Rag-Gold" 
