"""
Memory Component for MedAssist Agentic Chatbot
==============================================

Handles:
- Medicine context (extracted from image)
- Conversation history (for multi-turn chat)
- Context retrieval for query rewriting
"""

from typing import Optional
from dataclasses import dataclass, field


@dataclass
class MedicineContext:
    """Stores extracted medicine information from image."""
    
    generic_name: str = ""
    brand_name: str = ""
    strength: str = ""
    form: str = ""
    composition: str = ""
    manufacturer: str = ""
    expiry_date: str = ""
    manufacturing_date: str = ""
    batch_number: str = ""
    warnings: str = ""
    
    def is_empty(self) -> bool:
        """Check if any medicine context exists."""
        return not self.generic_name and not self.brand_name
    
    def get_display_name(self) -> str:
        """Get the best available name for display."""
        if self.generic_name and self.generic_name != "Not visible":
            name = self.generic_name
        elif self.brand_name and self.brand_name != "Not visible":
            name = self.brand_name
        else:
            return "Unknown medicine"
        
        if self.strength and self.strength != "Not visible":
            name += f" {self.strength}"
        
        return name
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "generic_name": self.generic_name,
            "brand_name": self.brand_name,
            "strength": self.strength,
            "form": self.form,
            "composition": self.composition,
            "manufacturer": self.manufacturer,
            "expiry_date": self.expiry_date,
            "manufacturing_date": self.manufacturing_date,
            "batch_number": self.batch_number,
            "warnings": self.warnings
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "MedicineContext":
        """Create from dictionary (e.g., from vision extraction)."""
        return cls(
            generic_name=data.get("generic_name", ""),
            brand_name=data.get("brand_name", ""),
            strength=data.get("strength", ""),
            form=data.get("form", ""),
            composition=data.get("composition", ""),
            manufacturer=data.get("manufacturer", ""),
            expiry_date=data.get("expiry_date", ""),
            manufacturing_date=data.get("manufacturing_date", ""),
            batch_number=data.get("batch_number", ""),
            warnings=data.get("warnings", "")
        )


@dataclass
class ConversationTurn:
    """Single turn in conversation."""
    user_message: str
    assistant_message: str
    rewritten_query: Optional[str] = None  # Store the rewritten version


class ConversationMemory:
    """
    Manages conversation state for multi-turn chat.
    
    This is the MEMORY block of our Agentic AI system.
    
    Responsibilities:
    - Store current medicine context (from image extraction)
    - Track conversation history
    - Provide context for query rewriting
    - Enable "it" → "Paracetamol" resolution
    """
    
    def __init__(self):
        self.medicine_context: MedicineContext = MedicineContext()
        self.chat_history: list[ConversationTurn] = []
        self.max_history_turns: int = 10  # Keep last N turns
    
    def update_medicine_context(self, extraction: dict):
        """
        Update medicine context from vision extraction.
        
        Called when user uploads a new image.
        """
        self.medicine_context = MedicineContext.from_dict(extraction)
        print(f"   [Memory] Updated: {self.medicine_context.get_display_name()}")
    
    def add_turn(self, user_message: str, assistant_message: str, 
                 rewritten_query: Optional[str] = None):
        """Add a conversation turn to history."""
        turn = ConversationTurn(
            user_message=user_message,
            assistant_message=assistant_message,
            rewritten_query=rewritten_query
        )
        self.chat_history.append(turn)
        
        # Trim history if too long
        if len(self.chat_history) > self.max_history_turns:
            self.chat_history = self.chat_history[-self.max_history_turns:]
    
    def get_context_for_rewriter(self) -> str:
        """
        Get context string for the query rewriter.
        
        This helps the rewriter understand:
        - What medicine we're discussing
        - Recent conversation topics
        """
        parts = []
        
        # Medicine context
        if not self.medicine_context.is_empty():
            parts.append("CURRENT MEDICINE CONTEXT:")
            parts.append(f"- Medicine: {self.medicine_context.get_display_name()}")
            
            if self.medicine_context.brand_name and self.medicine_context.brand_name != "Not visible":
                parts.append(f"- Brand: {self.medicine_context.brand_name}")
            
            if self.medicine_context.expiry_date and self.medicine_context.expiry_date != "Not visible":
                parts.append(f"- Expiry Date: {self.medicine_context.expiry_date}")
            
            if self.medicine_context.manufacturing_date and self.medicine_context.manufacturing_date != "Not visible":
                parts.append(f"- Manufacturing Date: {self.medicine_context.manufacturing_date}")
            
            if self.medicine_context.form and self.medicine_context.form != "Not visible":
                parts.append(f"- Form: {self.medicine_context.form}")
            
            parts.append("")
        
        # Recent conversation
        if self.chat_history:
            parts.append("RECENT CONVERSATION:")
            # Get last 3 turns
            recent = self.chat_history[-3:]
            for turn in recent:
                parts.append(f"User: {turn.user_message}")
                # Truncate long responses
                response = turn.assistant_message[:200]
                if len(turn.assistant_message) > 200:
                    response += "..."
                parts.append(f"Assistant: {response}")
                parts.append("")
        
        return "\n".join(parts)
    
    def get_context_for_agent(self) -> str:
        """
        Get context string for the agent.
        
        This provides the agent with:
        - Current medicine details
        - Key information extracted from image
        """
        if self.medicine_context.is_empty():
            return "No medicine context available. User has not uploaded an image yet."
        
        parts = ["MEDICINE CONTEXT (extracted from image):"]
        
        ctx = self.medicine_context
        parts.append(f"- Name: {ctx.get_display_name()}")
        
        if ctx.brand_name and ctx.brand_name != "Not visible":
            parts.append(f"- Brand: {ctx.brand_name}")
        
        if ctx.form and ctx.form != "Not visible":
            parts.append(f"- Form: {ctx.form}")
        
        if ctx.composition and ctx.composition != "Not visible":
            parts.append(f"- Composition: {ctx.composition}")
        
        if ctx.manufacturer and ctx.manufacturer != "Not visible":
            parts.append(f"- Manufacturer: {ctx.manufacturer}")
        
        if ctx.expiry_date and ctx.expiry_date != "Not visible":
            parts.append(f"- Expiry Date: {ctx.expiry_date}")
        
        if ctx.manufacturing_date and ctx.manufacturing_date != "Not visible":
            parts.append(f"- Manufacturing Date: {ctx.manufacturing_date}")
        
        if ctx.warnings and ctx.warnings != "Not visible":
            parts.append(f"- Warnings: {ctx.warnings}")
        
        return "\n".join(parts)
    
    def get_medicine_name(self) -> str:
        """Get the current medicine name (for tool calls)."""
        return self.medicine_context.get_display_name()
    
    def get_expiry_date(self) -> Optional[str]:
        """Get expiry date if available."""
        if self.medicine_context.expiry_date and self.medicine_context.expiry_date != "Not visible":
            return self.medicine_context.expiry_date
        return None
    
    def clear(self):
        """Clear all memory (start fresh conversation)."""
        self.medicine_context = MedicineContext()
        self.chat_history = []
        print("   🗑️ Memory cleared")
    
    def has_medicine_context(self) -> bool:
        """Check if we have medicine context."""
        return not self.medicine_context.is_empty()
    
    def __str__(self) -> str:
        """String representation for debugging."""
        return (
            f"ConversationMemory(\n"
            f"  medicine={self.medicine_context.get_display_name()},\n"
            f"  turns={len(self.chat_history)}\n"
            f")"
        )


# Simple test
if __name__ == "__main__":
    # Create memory
    memory = ConversationMemory()
    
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
    
    # Add conversation turns
    memory.add_turn(
        "What is this medicine?",
        "This is Paracetamol 650mg, a pain reliever and fever reducer."
    )
    
    memory.add_turn(
        "Is it safe?",
        "Yes, Paracetamol is generally safe when taken as directed."
    )
    
    # Get context
    print("\n=== Context for Rewriter ===")
    print(memory.get_context_for_rewriter())
    
    print("\n=== Context for Agent ===")
    print(memory.get_context_for_agent())
    
    print("\n=== Memory State ===")
    print(memory)
