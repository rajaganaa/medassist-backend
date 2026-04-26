"""
Tool 1: RAG Database Search
============================

This is your EXISTING RAG pipeline wrapped as a LangChain tool.

What changed from original:
- Added @tool decorator
- Added detailed description (LLM reads this to decide when to use)
- Returns formatted string instead of raw results

This tool searches your ChromaDB vector store containing medical PDFs.
"""

import os
from langchain.tools import tool
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma


# ============================================================
# CONFIGURATION
# ============================================================

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)  # Go up from tools/ to backend/

DATA_DIR = os.environ.get("MEDASSIST_DATA_DIR", os.path.join(BACKEND_DIR, "data", "drug_guides"))
CHROMA_PATH = os.environ.get("MEDASSIST_CHROMA_PATH", os.path.join(BACKEND_DIR, "chroma_db_medassist"))
COLLECTION_NAME = "medassist_drugs"

# Global vector store (cached)
_vector_store = None


# ============================================================
# VECTOR STORE MANAGEMENT
# ============================================================

def get_vector_store():
    """
    Load or create the vector store.
    
    This is your existing RAG setup - unchanged logic.
    """
    global _vector_store
    
    if _vector_store is not None:
        return _vector_store
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Try to load existing
    if os.path.exists(CHROMA_PATH):
        print(f"   [Loading] Loading existing vector store from {CHROMA_PATH}")
        _vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        return _vector_store
    
    # Build new vector store
    print(f"\n[RAG] Building vector store from {DATA_DIR}...")
    
    if not os.path.exists(DATA_DIR):
        print(f"   [Warning] Data directory not found: {DATA_DIR}")
        print("   Creating empty vector store...")
        _vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        return _vector_store
    
    # Load PDFs
    loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    
    if not documents:
        print("   [Warning] No PDF documents found")
        _vector_store = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        return _vector_store
    
    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)
    
    # Create vector store
    _vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name=COLLECTION_NAME
    )
    
    print(f"   [OK] Created vector store with {len(chunks)} chunks")
    return _vector_store


# ============================================================
# THE TOOL
# ============================================================

@tool
def search_drug_database(query: str) -> str:
    """
    Search the MedAssist drug database for information about medications.
    
    Use this tool when you need to find:
    - Drug uses and indications (what the medicine is used for)
    - Side effects and adverse reactions
    - Contraindications (when NOT to use)
    - Drug composition and ingredients
    - General information about a medication
    - Warnings and precautions
    
    Input: Drug name (generic or brand) or search terms
           Examples: "paracetamol", "amoxicillin side effects", 
                     "ibuprofen contraindications"
    
    Output: Relevant information from our medical PDF database
    
    Note: This searches our curated medical documents. For real-world
    adverse event reports, use the get_fda_adverse_events tool instead.
    """
    print(f"\n   [Tool] Tool: search_drug_database('{query}')")
    
    try:
        vector_store = get_vector_store()
        
        # Search with scores
        results = vector_store.similarity_search_with_score(query, k=3)
        
        if not results:
            return f"No information found for '{query}' in the drug database."
        
        # Check relevance
        best_score = results[0][1]
        
        # Format results
        formatted_results = []
        
        for doc, score in results:
            # Get source file name
            source = os.path.basename(doc.metadata.get('source', 'Unknown'))
            
            # Determine relevance level (lower score = better match)
            if score < 0.8:
                relevance = "HIGH"
            elif score < 1.2:
                relevance = "MEDIUM"
            else:
                relevance = "LOW"
            
            formatted_results.append(
                f"[Source: {source}] [Relevance: {relevance}]\n{doc.page_content}"
            )
        
        result = "\n\n---\n\n".join(formatted_results)
        
        # Add note only for very low relevance
        if best_score > 1.5:
            result = (
                f"[Note] Partial match found:\n\n"
                f"{result}"
            )
        
        print(f"   [Result] Found {len(results)} results (best score: {best_score:.3f})")
        
        return result
        
    except Exception as e:
        error_msg = f"Error searching drug database: {str(e)}"
        print(f"   [Error] {error_msg}")
        return error_msg


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("RAG SEARCH TOOL TEST")
    print("=" * 60)
    
    # Test queries
    test_queries = [
        "paracetamol uses",
        "amoxicillin side effects",
        "ibuprofen dosage"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print("=" * 60)
        
        result = search_drug_database.invoke(query)
        print(f"\nResult:\n{result[:500]}...")
