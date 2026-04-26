"""
Tools Package for MedAssist Agentic Chatbot
===========================================

Contains 4 tools that the agent can use:

1. search_drug_database (RAG)
   - Searches ChromaDB vector store
   - Your existing RAG wrapped as a tool

2. get_fda_adverse_events (API)
   - Calls OpenFDA API
   - Real-world adverse event reports

3. calculate_dosage (Computation)
   - Python function
   - Weight-based dosage calculation

4. check_medicine_expiry (Computation)
   - Python function
   - Date parsing and expiry checking
"""

from tools.rag_search import search_drug_database, get_vector_store
from tools.fda_api import get_fda_adverse_events
from tools.dosage_calc import calculate_dosage
from tools.expiry_check import check_medicine_expiry

# List of all tools for easy import
ALL_TOOLS = [
    search_drug_database,
    get_fda_adverse_events,
    calculate_dosage,
    check_medicine_expiry
]

__all__ = [
    "search_drug_database",
    "get_fda_adverse_events", 
    "calculate_dosage",
    "check_medicine_expiry",
    "get_vector_store",
    "ALL_TOOLS"
]
