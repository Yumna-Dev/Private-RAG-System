"""
Comprehensive Ingestion Tests

Tests all supported formats and edge cases.

Run:
    python tests/test_ingestion.py
"""

from pathlib import Path
import sys
import json

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.ingestion import (
    load_document,
    load_directory,
    load_web,
    get_supported_formats
)


def create_test_files():
    """Create sample test files if they don't exist"""
    test_dir = Path("data/raw/test_samples")
    test_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample text file
    txt_file = test_dir / "sample.txt"
    if not txt_file.exists():
        txt_file.write_text("This is a sample text file for testing.")
    
    # Create sample markdown file
    md_file = test_dir / "sample.md"
    if not md_file.exists():
        md_file.write_text("# Sample Markdown\n\nThis is a test.")
    
    # Create sample JSON file
    json_file = test_dir / "sample.json"
    if not json_file.exists():
        data = [
            {"id": 1, "name": "Item 1", "value": 100},
            {"id": 2, "name": "Item 2", "value": 200}
        ]
        json_file.write_text(json.dumps(data, indent=2))
    
    # Create sample CSV file
    csv_file = test_dir / "sample.csv"
    if not csv_file.exists():
        csv_file.write_text("name,age,city\nAlice,30,NYC\nBob,25,LA\n")
    
    return test_dir


def test_supported_formats():
    """Test: List supported formats"""
    print("\n=== Test: Supported Formats ===")
    
    formats = get_supported_formats()
    print(f"✓ Supports {len(formats)} formats:")
    
    # Group by category
    documents = [f for f in formats if f in ['.pdf', '.docx']]
    text = [f for f in formats if f in ['.txt', '.md', '.py', '.js']]
    data = [f for f in formats if f in ['.csv', '.json']]
    web = [f for f in formats if f in ['.html', '.htm']]
    
    print(f"  Documents: {', '.join(documents)}")
    print(f"  Text: {', '.join(text)}")
    print(f"  Data: {', '.join(data)}")
    print(f"  Web: {', '.join(web)}")


def test_text_file():
    """Test: Load text file"""
    print("\n=== Test: Text File ===")
    
    test_dir = create_test_files()
    txt_file = test_dir / "sample.txt"
    
    try:
        docs = load_document(txt_file)
        print(f"✓ Loaded {len(docs)} document(s)")
        print(f"  Content: {docs[0].page_content[:50]}...")
        print(f"  Metadata: {docs[0].metadata}")
    except Exception as e:
        print(f"✗ Error: {e}")


def test_json_file():
    """Test: Load JSON file"""
    print("\n=== Test: JSON File ===")
    
    test_dir = create_test_files()
    json_file = test_dir / "sample.json"
    
    try:
        docs = load_document(json_file)
        print(f"✓ Loaded {len(docs)} document(s)")
        print(f"  First item preview: {docs[0].page_content[:100]}...")
    except Exception as e:
        print(f"✗ Error: {e}")


def test_csv_file():
    """Test: Load CSV file"""
    print("\n=== Test: CSV File ===")
    
    test_dir = create_test_files()
    csv_file = test_dir / "sample.csv"
    
    try:
        docs = load_document(csv_file)
        print(f"✓ Loaded {len(docs)} row(s)")
        print(f"  First row: {docs[0].page_content}")
    except Exception as e:
        print(f"✗ Error: {e}")


def test_pdf_file():
    """Test: Load PDF file (if exists)"""
    print("\n=== Test: PDF File ===")
    
    pdf_path = Path("data/raw/test.pdf")
    
    if not pdf_path.exists():
        print("⚠️  No test PDF found")
        print("   Add a PDF to data/raw/test.pdf to test")
        return
    
    try:
        docs = load_document(pdf_path)
        print(f"✓ Loaded {len(docs)} page(s)")
        print(f"  First page preview: {docs[0].page_content[:100]}...")
    except Exception as e:
        print(f"✗ Error: {e}")


def test_directory_loading():
    """Test: Load entire directory"""
    print("\n=== Test: Directory Loading ===")
    
    test_dir = create_test_files()
    
    try:
        docs = load_directory(test_dir, show_progress=False)
        print(f"✓ Loaded {len(docs)} total documents")
        
        # Show breakdown by type
        types = {}
        for doc in docs:
            file_type = doc.metadata.get("file_type", "unknown")
            types[file_type] = types.get(file_type, 0) + 1
        
        print("  Breakdown:")
        for file_type, count in types.items():
            print(f"    {file_type}: {count}")
    
    except Exception as e:
        print(f"✗ Error: {e}")


def test_web_loading():
    """Test: Load from web (optional - requires internet)"""
    print("\n=== Test: Web Loading ===")
    print("⚠️  Skipping web test (requires internet)")
    print("   To test, uncomment the code below")
    
    # Uncomment to test web loading:
    # try:
    #     import bs4
    #     strainer = bs4.SoupStrainer(class_=("post-content", "post-title"))
    #     docs = load_web(
    #         ["https://lilianweng.github.io/posts/2023-06-23-agent/"],
    #         parse_only=strainer
    #     )
    #     print(f"✓ Loaded {len(docs)} document(s) from web")
    # except Exception as e:
    #     print(f"✗ Error: {e}")


def test_unsupported_file():
    """Test: Error handling for unsupported files"""
    print("\n=== Test: Unsupported File ===")
    
    try:
        # This should raise an error
        load_document("test.xyz")
    except ValueError as e:
        print(f"✓ Correctly rejected unsupported file")
        print(f"  Message: {str(e)[:60]}...")
    except FileNotFoundError:
        print("✓ File not found (expected)")


def test_empty_directory():
    """Test: Handle empty directory"""
    print("\n=== Test: Empty Directory ===")
    
    empty_dir = Path("data/raw/empty_test")
    empty_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        docs = load_directory(empty_dir, show_progress=False)
        print(f"✓ Handled empty directory: {len(docs)} documents")
    except Exception as e:
        print(f"✗ Error: {e}")


if __name__ == "__main__":
    print("🧪 Testing Multi-Format Ingestion Module\n")
    print("=" * 60)
    
    # Run all tests
    test_supported_formats()
    test_text_file()
    test_json_file()
    test_csv_file()
    test_pdf_file()
    test_directory_loading()
    test_web_loading()
    test_unsupported_file()
    test_empty_directory()
    
    print("\n" + "=" * 60)
    print("✅ Ingestion tests complete!")
    print("\n📝 Next steps:")
    print("   1. Add your own test files to data/raw/")
    print("   2. Run: python tests/test_ingestion.py")
    print("   3. Verify all formats load correctly")