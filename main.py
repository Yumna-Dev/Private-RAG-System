"""
RAG Gold - Streamlit UI

A beautiful, modern interface for the RAG Gold system.
Features:
- Document upload and management
- Automatic indexing
- Interactive Q&A with streaming
- Source citation
- Settings configuration
"""

import streamlit as st
import sys
from pathlib import Path
import os
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import get_env
from app.ingestion import load_directory, load_document, get_supported_formats
from app.indexing import index_documents, get_embeddings, create_vector_store
from app.retrieval import create_rag_pipeline, RAGPipeline
from app.agents import create_rag_agent, AdvancedRAGAgent


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAG Gold",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        border-left: 4px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "indexed_count" not in st.session_state:
    st.session_state.indexed_count = 0

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "sources" not in st.session_state:
    st.session_state.sources = []

if "last_settings" not in st.session_state:
    st.session_state.last_settings = {}

if "advanced_agent" not in st.session_state:
    st.session_state.advanced_agent = None

if "use_advanced_agent" not in st.session_state:
    st.session_state.use_advanced_agent = False

if "api_key" not in st.session_state:
    st.session_state.api_key = None


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def initialize_vector_store():
    """Initialize or load vector store."""
    try:
        embeddings = get_embeddings()
        store = create_vector_store(
            embeddings,
            collection_name="rag_demo",
            persist_directory="data/chroma"
        )
        return store
    except Exception as e:
        st.error(f"Error initializing vector store: {e}")
        return None


def check_api_key():
    """Check if API key is configured."""
    # First check session state (user input)
    if "api_key" in st.session_state and st.session_state.api_key:
        return True, st.session_state.api_key
    
    # Then check environment variable
    api_key = get_env("GROQ_API_KEY")
    if api_key:
        return True, api_key
    
    return False, None


def format_sources(docs):
    """Format source documents for display."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        filename = doc.metadata.get('filename', 'Unknown')
        page = doc.metadata.get('page', '')
        source = doc.metadata.get('source', '')
        
        info = f"**Source {i}:** {filename}"
        if page:
            info += f" (Page {page})"
        if source and source != filename:
            info += f" - {source}"
        
        formatted.append({
            "header": info,
            "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content
        })
    return formatted


# ==========================================
# SIDEBAR - SETTINGS
# ==========================================

with st.sidebar:
    st.title("⚙️ Settings")
    
    # API Key Input Section
    st.subheader("🔑 API Configuration")
    
    # Check if API key exists
    api_configured, api_key_value = check_api_key()
    
    if not api_configured:
        st.warning("⚠️ API Key Required")
        st.info("Enter your Groq API key to use the RAG system")
        
        # API Key Input
        api_key_input = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_your_api_key_here",
            help="Get your free API key from https://console.groq.com/keys"
        )
        
        if api_key_input:
            # Save to session state
            st.session_state.api_key = api_key_input
            st.success("✅ API key saved!")
            st.rerun()
        else:
            st.stop()
    else:
        st.success("✅ API key configured")
        
        # Show option to change key
        if st.button("🔄 Change API Key", use_container_width=True):
            if "api_key" in st.session_state:
                del st.session_state.api_key
            st.rerun()
        
        # Show key info (masked)
        if "api_key" in st.session_state:
            masked_key = st.session_state.api_key[:8] + "..." + st.session_state.api_key[-4:] if len(st.session_state.api_key) > 12 else "***"
            st.caption(f"Key: {masked_key}")
    
    st.divider()
    
    # Agent Mode Selection
    st.subheader("🔧 Agent Mode")
    
    use_advanced = st.checkbox(
        "Use Advanced RAG Agent",
        value=st.session_state.use_advanced_agent,
        help="Advanced agent supports multi-step retrieval and conversational memory"
    )
    
    if use_advanced != st.session_state.use_advanced_agent:
        st.session_state.use_advanced_agent = use_advanced
        st.session_state.advanced_agent = None  # Reset agent
        st.session_state.rag_pipeline = None  # Reset pipeline
    
    if use_advanced:
        st.info("✨ Advanced mode: Multi-step retrieval, conversational memory, and complex query handling")
    else:
        st.info("⚡ Simple mode: Fast, single-step retrieval")
    
    st.divider()
    
    # Model Settings
    st.subheader("🤖 Model Settings")
    
    model_options = {
        "llama-3.3-70b-versatile": "Llama 3.3 70B (Recommended)",
        "llama-3.1-70b-versatile": "Llama 3.1 70B",
        "llama-3.1-8b-instant": "Llama 3.1 8B (Fast)",
        "mixtral-8x7b-32768": "Mixtral 8x7B",
        "gemma2-9b-it": "Gemma 2 9B"
    }
    
    selected_model = st.selectbox(
        "LLM Model",
        options=list(model_options.keys()),
        format_func=lambda x: model_options[x],
        index=0
    )
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
        help="Lower = more focused, Higher = more creative"
    )
    
    k_retrieval = st.slider(
        "Documents to Retrieve (k)",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="Number of document chunks to retrieve for context"
    )
    
    st.divider()
    
    # Indexing Settings
    st.subheader("📚 Indexing Settings")
    
    chunk_size = st.slider(
        "Chunk Size",
        min_value=200,
        max_value=2000,
        value=1000,
        step=100,
        help="Size of text chunks for indexing"
    )
    
    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=500,
        value=200,
        step=50,
        help="Overlap between chunks to maintain context"
    )
    
    st.divider()
    
    # Vector Store Info
    st.subheader("💾 Vector Store")
    
    if st.session_state.vector_store:
        count = st.session_state.vector_store.get_collection_count()
        st.metric("Indexed Chunks", count)
    else:
        st.info("No vector store initialized")
    
    if st.button("🔄 Refresh Store", use_container_width=True):
        st.session_state.vector_store = initialize_vector_store()
        if st.session_state.vector_store:
            st.rerun()


# ==========================================
# MAIN INTERFACE
# ==========================================

st.markdown('<p class="main-header">✨ RAG Gold</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Retrieval-Augmented Generation System with Modern UI</p>', unsafe_allow_html=True)

# Check if API key is configured
api_configured, api_key_value = check_api_key()

# If no API key, show welcome message
if not api_configured:
    st.info("👋 Welcome! Please enter your Groq API key in the sidebar to get started.")
    st.markdown("""
    ### Getting Started:
    1. **Get your API key**: Visit [Groq Console](https://console.groq.com/keys) to get a free API key
    2. **Enter API key**: Use the sidebar on the left to enter your key
    3. **Start using**: Once configured, you can upload documents and start asking questions!
    
    ### Features:
    - 📄 Multi-format document support (PDF, CSV, TXT, DOCX, JSON, HTML)
    - 🤖 Advanced RAG Agent with conversational memory
    - 💬 Interactive chat interface
    - 📚 Source citation and document retrieval
    """)
    st.stop()

# Tabs for different functionalities
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📤 Upload Documents", "📊 System Status"])


# ==========================================
# TAB 1: CHAT INTERFACE
# ==========================================

with tab1:
    st.header("Ask Questions About Your Documents")
    
    # Initialize vector store if needed
    if st.session_state.vector_store is None:
        with st.spinner("Initializing vector store..."):
            st.session_state.vector_store = initialize_vector_store()
    
    # Check if documents are indexed
    if st.session_state.vector_store:
        count = st.session_state.vector_store.get_collection_count()
        
        if count == 0:
            st.warning("⚠️ No documents indexed yet! Please upload and index documents first.")
        else:
            st.success(f"✅ {count} document chunks ready for querying")
            
            # Initialize or recreate RAG pipeline/agent if needed or settings changed
            current_settings = {
                "k": k_retrieval,
                "model": selected_model,
                "temperature": temperature,
                "use_advanced": st.session_state.use_advanced_agent
            }
            
            settings_changed = (
                (st.session_state.use_advanced_agent and st.session_state.advanced_agent is None) or
                (not st.session_state.use_advanced_agent and st.session_state.rag_pipeline is None) or
                st.session_state.last_settings != current_settings
            )
            
            if settings_changed:
                with st.spinner("Initializing..."):
                    try:
                        # Get API key from session state or env
                        api_key = st.session_state.api_key or get_env("GROQ_API_KEY")
                        
                        if st.session_state.use_advanced_agent:
                            st.session_state.advanced_agent = create_rag_agent(
                                st.session_state.vector_store,
                                k=k_retrieval,
                                model=selected_model,
                                temperature=temperature,
                                enable_memory=True,
                                api_key=api_key
                            )
                            st.session_state.rag_pipeline = None  # Clear simple pipeline
                        else:
                            st.session_state.rag_pipeline = create_rag_pipeline(
                                st.session_state.vector_store,
                                k=k_retrieval,
                                model=selected_model,
                                temperature=temperature,
                                api_key=api_key
                            )
                            st.session_state.advanced_agent = None  # Clear advanced agent
                        st.session_state.last_settings = current_settings
                    except Exception as e:
                        st.error(f"Error initializing: {e}")
                        if "API key" in str(e) or "GROQ_API_KEY" in str(e):
                            st.info("Please enter a valid API key in the sidebar")
            
            # Chat interface
            st.divider()
            
            # Display chat history
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "sources" in message and message["sources"]:
                        with st.expander("📚 View Sources"):
                            for source in message["sources"]:
                                st.markdown(f"**{source['header']}**")
                                st.text(source["content"])
            
            # Chat input
            if prompt := st.chat_input("Ask a question about your documents..."):
                # Add user message to history
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": prompt
                })
                
                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Generate response
                if st.session_state.use_advanced_agent and st.session_state.advanced_agent:
                    # Use advanced agent
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        try:
                            # Get full result (includes answer and sources)
                            result = st.session_state.advanced_agent.invoke(prompt, k=k_retrieval)
                            answer = result.get('answer', '')
                            
                            # Stream the answer for better UX
                            words = answer.split()
                            for word in words:
                                full_response += word + " "
                                message_placeholder.markdown(full_response + "▌")
                            
                            message_placeholder.markdown(full_response)
                            
                            # Get sources from result
                            sources = result.get('sources', [])
                            formatted_sources = format_sources(sources)
                            
                            # Display sources
                            if formatted_sources:
                                with st.expander("📚 View Sources"):
                                    for source in formatted_sources:
                                        st.markdown(f"**{source['header']}**")
                                        st.text(source["content"])
                            
                            # Show search steps if multiple
                            searches = result.get('searches', [])
                            if len(searches) > 1:
                                st.caption(f"🔍 Performed {len(searches)} search(es)")
                            
                            # Add assistant message to history
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": formatted_sources
                            })
                            
                        except Exception as e:
                            error_msg = f"Error generating response: {e}"
                            st.error(error_msg)
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": error_msg
                            })
                
                elif st.session_state.rag_pipeline:
                    # Use simple RAG pipeline
                    with st.chat_message("assistant"):
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        try:
                            # Stream response
                            for token in st.session_state.rag_pipeline.stream_query(prompt, k=k_retrieval):
                                full_response += token
                                message_placeholder.markdown(full_response + "▌")
                            
                            message_placeholder.markdown(full_response)
                            
                            # Get sources
                            sources = st.session_state.rag_pipeline.get_sources(prompt, k=k_retrieval)
                            formatted_sources = format_sources(sources)
                            
                            # Display sources
                            if formatted_sources:
                                with st.expander("📚 View Sources"):
                                    for source in formatted_sources:
                                        st.markdown(f"**{source['header']}**")
                                        st.text(source["content"])
                            
                            # Add assistant message to history
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": full_response,
                                "sources": formatted_sources
                            })
                            
                        except Exception as e:
                            error_msg = f"Error generating response: {e}"
                            st.error(error_msg)
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": error_msg
                            })
                else:
                    st.warning("⚠️ RAG system not initialized. Please check settings.")
            
            # Clear chat button
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()
    else:
        st.error("Failed to initialize vector store. Please check your configuration.")


# ==========================================
# TAB 2: DOCUMENT UPLOAD
# ==========================================

with tab2:
    st.header("Upload and Index Documents")
    
    # Initialize vector store
    if st.session_state.vector_store is None:
        with st.spinner("Initializing vector store..."):
            st.session_state.vector_store = initialize_vector_store()
    
    # Supported formats
    supported_formats = get_supported_formats()
    st.info(f"📄 Supported formats: {', '.join(supported_formats)}")
    
    st.divider()
    
    # File uploader
    st.subheader("📤 Upload Files")
    
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=[ext.lstrip('.') for ext in supported_formats],
        accept_multiple_files=True,
        help="Upload one or more documents to index"
    )
    
    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) selected**")
        
        if st.button("📥 Upload and Index Files", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            all_docs = []
            
            # Save and load uploaded files
            upload_dir = Path("data/raw/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")
                
                # Save file
                file_path = upload_dir / uploaded_file.name
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Load document
                try:
                    docs = load_document(str(file_path))
                    all_docs.extend(docs)
                    st.success(f"✅ {uploaded_file.name}: {len(docs)} document(s)")
                except Exception as e:
                    st.error(f"❌ {uploaded_file.name}: {e}")
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            # Index documents
            if all_docs:
                status_text.text("Indexing documents...")
                try:
                    store = index_documents(
                        all_docs,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        collection_name="rag_demo",
                        persist_directory="data/chroma",
                        show_progress=False
                    )
                    
                    st.session_state.vector_store = store
                    st.session_state.rag_pipeline = None  # Reset pipeline
                    st.session_state.indexed_count = store.get_collection_count()
                    
                    st.success(f"✅ Successfully indexed {len(all_docs)} documents!")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"Error indexing documents: {e}")
            
            status_text.empty()
            progress_bar.empty()
    
    st.divider()
    
    # Load from directory
    st.subheader("📂 Load from Directory")
    
    data_dir = Path("data/raw")
    if data_dir.exists():
        st.info(f"Loading from: `{data_dir}`")
        
        if st.button("📚 Load All Documents from Directory", use_container_width=True):
            with st.spinner("Loading documents..."):
                try:
                    docs = load_directory(str(data_dir), show_progress=False)
                    
                    if docs:
                        st.success(f"✅ Loaded {len(docs)} documents from directory")
                        
                        # Index
                        with st.spinner("Indexing documents..."):
                            store = index_documents(
                                docs,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                                collection_name="rag_demo",
                                persist_directory="data/chroma",
                                show_progress=False
                            )
                            
                            st.session_state.vector_store = store
                            st.session_state.rag_pipeline = None
                            st.session_state.indexed_count = store.get_collection_count()
                            
                            st.success(f"✅ Successfully indexed {len(docs)} documents!")
                            st.balloons()
                    else:
                        st.warning("No supported documents found in directory")
                        
                except Exception as e:
                    st.error(f"Error loading documents: {e}")
    else:
        st.warning(f"Directory `{data_dir}` does not exist")


# ==========================================
# TAB 3: SYSTEM STATUS
# ==========================================

with tab3:
    st.header("System Status & Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Statistics")
        
        if st.session_state.vector_store:
            count = st.session_state.vector_store.get_collection_count()
            st.metric("Indexed Chunks", count)
        else:
            st.metric("Indexed Chunks", 0)
        
        st.metric("Chat Messages", len(st.session_state.chat_history))
        
        st.metric("Current Model", selected_model)
    
    with col2:
        st.subheader("⚙️ Configuration")
        
        st.json({
            "Model": selected_model,
            "Temperature": temperature,
            "Retrieval Count (k)": k_retrieval,
            "Chunk Size": chunk_size,
            "Chunk Overlap": chunk_overlap,
            "API Key Configured": api_configured
        })
    
    st.divider()
    
    st.subheader("📚 Supported File Formats")
    
    formats = get_supported_formats()
    cols = st.columns(4)
    for i, fmt in enumerate(formats):
        with cols[i % 4]:
            st.code(fmt, language=None)
    
    st.divider()
    
    st.subheader("🔧 System Information")
    
    st.info("""
    **RAG Gold** is a production-ready Retrieval-Augmented Generation system.
    
    **Features:**
    - Multi-format document ingestion
    - Vector-based semantic search
    - Streaming LLM responses
    - Source citation
    - Persistent vector storage
    
    **Tech Stack:**
    - LangChain for RAG pipeline
    - ChromaDB for vector storage
    - Hugging Face for embeddings
    - Groq for fast LLM inference
    - Streamlit for UI
    """)