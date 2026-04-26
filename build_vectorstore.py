"""
Build vector store from PDF documents for MedAssist
Uses LangChain and ChromaDB with OpenAI embeddings
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Updated imports for latest LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_openai import OpenAIEmbeddings
# from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter  # NEW import path
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# Load environment variables
load_dotenv()

# Configuration
DATA_DIR = Path(__file__).parent / "data" / "drug_guides"
CHROMA_DB_DIR = Path(__file__).parent / "chroma_db_medassist"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def build_vectorstore():
    """Build vector store from PDF documents"""
    
    print("🏗️  Building MedAssist Vector Store...")
    print(f"📂 Data directory: {DATA_DIR}")
    print(f"💾 ChromaDB directory: {CHROMA_DB_DIR}")
    
    # Check if data directory exists
    if not DATA_DIR.exists():
        print(f"❌ Error: Data directory not found at {DATA_DIR}")
        return False
    
    # Get all PDF files
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"⚠️  Warning: No PDF files found in {DATA_DIR}")
        print("Vector store will be created but empty")
        print("Add PDFs and run this script again to populate")
        return True
    
    print(f"📄 Found {len(pdf_files)} PDF files")
    
    # Check OpenAI API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ Error: OPENAI_API_KEY not found in environment")
        print("Create a .env file with: OPENAI_API_KEY=your-key-here")
        return False
    
    print("✅ OpenAI API key found")
    
    # Load and process documents
    print("\n📖 Loading PDFs...")
    all_documents = []
    
    for pdf_file in pdf_files:
        try:
            print(f"  Loading: {pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()
            all_documents.extend(documents)
            print(f"    ✓ Loaded {len(documents)} pages")
        except Exception as e:
            print(f"    ✗ Error loading {pdf_file.name}: {e}")
    
    if not all_documents:
        print("❌ No documents were successfully loaded")
        return False
    
    print(f"\n✅ Total pages loaded: {len(all_documents)}")
    
    # Split documents into chunks
    print(f"\n✂️  Splitting documents (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )
    
    chunks = text_splitter.split_documents(all_documents)
    print(f"✅ Created {len(chunks)} text chunks")
    
    # Create embeddings and vector store
    print("\n🔮 Creating embeddings and building vector store...")
    print("   (This may take a few minutes...)")
    
    try:
        # embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        # Replace the embeddings line with this:

        
        embeddings = OpenAIEmbeddings(
            openai_api_base="https://models.inference.ai.azure.com",
            openai_api_key=os.environ.get("OPENAI_API_KEY")
        )
        
        # Remove existing vector store if it exists
        if CHROMA_DB_DIR.exists():
            import shutil
            print(f"   Removing existing vector store at {CHROMA_DB_DIR}")
            shutil.rmtree(CHROMA_DB_DIR)
        
        # Create new vector store
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(CHROMA_DB_DIR)
        )
        
        print(f"✅ Vector store created at: {CHROMA_DB_DIR}")
        print(f"📊 Total vectors: {len(chunks)}")
        
        # Test the vector store
        print("\n🧪 Testing vector store...")
        test_results = vectorstore.similarity_search("medicine", k=1)
        if test_results:
            print("✅ Vector store is working correctly")
        else:
            print("⚠️  Warning: Vector store test returned no results")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating vector store: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("MedAssist Vector Store Builder")
    print("=" * 60)
    print()
    
    success = build_vectorstore()
    
    print()
    print("=" * 60)
    if success:
        print("✅ Vector store build SUCCESSFUL!")
        print()
        print("Next steps:")
        print("1. Deploy to Azure Functions")
        print("2. The vector store will be included in the deployment")
    else:
        print("❌ Vector store build FAILED")
        print()
        print("Please fix the errors above and try again")
    print("=" * 60)
