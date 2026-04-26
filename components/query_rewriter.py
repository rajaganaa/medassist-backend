"""
Query Rewriter for MedAssist Agentic Chatbot
=============================================

Transforms ambiguous follow-up questions into clear, standalone queries.

This is KEY for multi-turn conversation:
- "Is it expired?" → "Is Paracetamol 650mg expired? The expiry date is Dec 2025"
- "Safe for kids?" → "Is Paracetamol 650mg safe for children?"

The rewriter uses conversation memory to resolve:
- Pronouns: "it", "this", "that" → actual medicine name
- Implicit context: adds expiry date, strength, etc. when relevant
"""

from langchain_openai import ChatOpenAI
from components.memory import ConversationMemory


class QueryRewriter:
    """
    Rewrites ambiguous queries into standalone questions using conversation context.
    
    This enables natural multi-turn conversation where users can say
    "Is it expired?" instead of "Is Paracetamol 650mg expired?"
    """
    
    def __init__(self, model: str = "gpt-4o", temperature: float = 0):
        self.llm = ChatOpenAI(model=model, temperature=temperature)
    
    def rewrite(self, raw_query: str, memory: ConversationMemory) -> str:
        """
        Rewrite a query using conversation memory.
        
        Args:
            raw_query: The user's original question
            memory: Conversation memory with context
            
        Returns:
            Rewritten standalone query
        """
        # If no context, return as-is
        if not memory.has_medicine_context() and not memory.chat_history:
            print(f"   [Query] No context: '{raw_query}'")
            return raw_query
        
        # Get context from memory
        context = memory.get_context_for_rewriter()
        
        # Build rewriter prompt
        prompt = f"""Your task is to rewrite follow-up questions into clear, standalone questions.

{context}

USER'S NEW QUESTION: "{raw_query}"

INSTRUCTIONS:
1. If the question contains pronouns like "it", "this", "that", "the medicine" - replace them with the actual medicine name from context
2. If the question is about expiry and we have an expiry date in context, include it
3. If the question is about dosage and we have strength info, include it
4. If the question is already clear and standalone, return it unchanged
5. Keep the rewritten question natural and concise

IMPORTANT: Return ONLY the rewritten question, nothing else. No explanations.

REWRITTEN QUESTION:"""

        # Call LLM
        response = self.llm.invoke(prompt)
        rewritten = response.content.strip()
        
        # Remove quotes if present
        rewritten = rewritten.strip('"\'')
        
        # Log the rewriting
        if rewritten.lower() != raw_query.lower():
            print(f"   [Query] Rewritten:")
            print(f"      Original:  '{raw_query}'")
            print(f"      Rewritten: '{rewritten}'")
        else:
            print(f"   [Query] Unchanged: '{raw_query}'")
        
        return rewritten
    
    def needs_rewriting(self, query: str, memory: ConversationMemory) -> bool:
        """
        Quick check if query likely needs rewriting.
        
        Uses simple heuristics before calling LLM.
        """
        # No context = no rewriting needed
        if not memory.has_medicine_context():
            return False
        
        # Check for pronouns and implicit references
        query_lower = query.lower()
        
        indicators = [
            # Pronouns
            " it ", " it?", " it.", "is it", "does it", "can it",
            " this ", " this?", " that ", " that?",
            # Implicit references
            "the medicine", "the drug", "the tablet", "the pill",
            # Questions that need context
            "what about", "how about", "and the", "also the",
            # Expiry related without date
            "expired", "expiry", "valid",
            # Dosage without drug name
            "how much", "dose", "dosage",
        ]
        
        for indicator in indicators:
            if indicator in query_lower:
                return True
        
        # Short queries often need context
        if len(query.split()) <= 4:
            return True
        
        return False


def create_query_rewriter() -> QueryRewriter:
    """Factory function to create a query rewriter."""
    return QueryRewriter()


# Example usage and testing
if __name__ == "__main__":
    from components.memory import ConversationMemory
    
    # Create components
    memory = ConversationMemory()
    rewriter = QueryRewriter()
    
    # Simulate image extraction
    extraction = {
        "generic_name": "Paracetamol",
        "brand_name": "Dolo",
        "strength": "650mg",
        "form": "Tablet",
        "expiry_date": "Dec 2025",
        "manufacturer": "Micro Labs"
    }
    memory.update_medicine_context(extraction)
    
    # Add some conversation history
    memory.add_turn(
        "What is this medicine?",
        "This is Paracetamol 650mg (Dolo), used for pain and fever."
    )
    
    # Test queries
    test_queries = [
        "Is it safe for children?",
        "What about expiry?",
        "How much should I give my 20kg child?",
        "Any side effects?",
        "Can I take it with ibuprofen?",
        "What is the capital of France?",  # Unrelated - should not change much
    ]
    
    print("=" * 60)
    print("QUERY REWRITER TEST")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\n--- Testing: '{query}' ---")
        rewritten = rewriter.rewrite(query, memory)
        print(f"Result: '{rewritten}'")
