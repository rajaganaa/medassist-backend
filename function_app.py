"""
MedAssist - Azure Functions Backend
====================================

Serverless backend for MedAssist Agentic Chatbot.

Functions:
- upload_image: Analyze medicine image
- chat: Process chat messages with agent
- clear: Clear session memory
- health: Health check endpoint

Deploy to Azure Functions (Python, Consumption Plan)
"""

import azure.functions as func
import json
import logging
import os
import base64
from datetime import datetime

# Initialize function app
app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

# ============================================================
# IMPORTS & INITIALIZATION
# ============================================================

# Set up path for local modules
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

# Import our components
from components.memory import ConversationMemory
from components.query_rewriter import QueryRewriter
from tools import ALL_TOOLS

# Initialize OpenAI client
client = OpenAI()

# ============================================================
# SESSION STORAGE (In-memory for demo, use Redis/CosmosDB for production)
# ============================================================

sessions = {}

def get_or_create_session(session_id: str) -> dict:
    """Get or create a session."""
    if session_id not in sessions:
        sessions[session_id] = {
            "memory": ConversationMemory(),
            "query_rewriter": QueryRewriter(),
            "agent": create_agent()
        }
        logging.info(f"Created new session: {session_id}")
    return sessions[session_id]


# ============================================================
# AGENT SETUP
# ============================================================

def create_agent() -> AgentExecutor:
    """Create the MedAssist agent with tools."""
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    system_prompt = """You are MedAssist, an intelligent medical information assistant.

AVAILABLE TOOLS:
1. search_drug_database - Search our medical PDF database
2. get_fda_adverse_events - Get real adverse event reports from FDA
3. calculate_dosage - Calculate dosage based on weight and age
4. check_medicine_expiry - Check if medicine is expired

TOOL SELECTION STRATEGY:
1. For "what is this medicine / uses / side effects" questions:
   - FIRST try search_drug_database
   - IF no results, THEN try get_fda_adverse_events
   
2. For "dosage" questions → Use calculate_dosage
3. For "expired" questions → Use check_medicine_expiry
4. For "adverse events / reported problems" → Use get_fda_adverse_events

CRITICAL RULES:
- ALWAYS use at least one tool before answering
- If search_drug_database returns no results, TRY get_fda_adverse_events
- For FDA tool, use GENERIC drug names

SOURCE DISCLOSURE (IMPORTANT):
📚 From our medical database: [Only for DIRECT matches]
📊 From FDA adverse event reports: [Only for FDA data]
🧮 Calculated dosage: [Only for calculator results]
📅 Expiry status: [Only for expiry checker]
💡 Based on my general medical knowledge: [For inference/gap-filling]

Do NOT attribute LLM knowledge to the database.

Always end with: ⚠️ Disclaimer: Please consult a healthcare professional for personalized advice."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ])
    
    agent = create_openai_tools_agent(llm, ALL_TOOLS, prompt)
    
    return AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=5,
        return_intermediate_steps=True
    )


# ============================================================
# VISION EXTRACTION
# ============================================================

def extract_medicine_from_base64(base64_image: str, image_type: str = "image/jpeg") -> dict:
    """Extract medicine info from base64 image using GPT-4o Vision."""
    
    prompt = """Analyze this medicine image and extract ALL visible information.

Extract:
1. Brand Name
2. Generic/Drug Name
3. Strength (e.g., 500mg)
4. Form (tablet, capsule, syrup)
5. Composition
6. Manufacturer
7. Expiry Date (look for EXP, Expiry)
8. Manufacturing Date
9. Batch Number
10. Warnings

Return ONLY valid JSON:
{
    "brand_name": "...",
    "generic_name": "...",
    "strength": "...",
    "form": "...",
    "composition": "...",
    "manufacturer": "...",
    "expiry_date": "...",
    "manufacturing_date": "...",
    "batch_number": "...",
    "warnings": "..."
}

Use "Not visible" for fields you cannot read."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image_type};base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }],
            max_tokens=800
        )
        
        text = response.choices[0].message.content
        
        # Extract JSON
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        
        return json.loads(text.strip())
        
    except Exception as e:
        logging.error(f"Vision extraction error: {e}")
        return {"generic_name": "Unknown", "brand_name": "Unknown", "error": str(e)}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def build_agent_input(rewritten_query: str, memory: ConversationMemory) -> str:
    """Build full input for agent including context."""
    parts = []
    
    if memory.has_medicine_context():
        context = memory.get_context_for_agent()
        parts.append(context)
        parts.append("")
    
    parts.append(f"USER QUESTION: {rewritten_query}")
    
    return "\n".join(parts)


def add_cors_headers(response: func.HttpResponse) -> func.HttpResponse:
    """Add CORS headers to response."""
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response


def create_response(body: dict, status_code: int = 200) -> func.HttpResponse:
    """Create JSON response with CORS headers."""
    response = func.HttpResponse(
        body=json.dumps(body),
        status_code=status_code,
        mimetype="application/json"
    )
    return add_cors_headers(response)


# ============================================================
# AZURE FUNCTIONS
# ============================================================

@app.route(route="health", methods=["GET", "OPTIONS"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    """Health check endpoint."""
    
    if req.method == "OPTIONS":
        return add_cors_headers(func.HttpResponse(status_code=200))
    
    return create_response({
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat()
    })


@app.route(route="upload-image", methods=["POST", "OPTIONS"])
def upload_image(req: func.HttpRequest) -> func.HttpResponse:
    """Upload and analyze medicine image."""
    
    if req.method == "OPTIONS":
        return add_cors_headers(func.HttpResponse(status_code=200))
    
    try:
        # Parse request
        body = req.get_json()
        session_id = body.get("session_id")
        image_data = body.get("image_data")  # Base64 encoded
        image_type = body.get("image_type", "image/jpeg")
        
        if not session_id or not image_data:
            return create_response({"error": "Missing session_id or image_data"}, 400)
        
        # Extract medicine info
        extraction = extract_medicine_from_base64(image_data, image_type)
        
        # Update session memory
        session = get_or_create_session(session_id)
        session["memory"].update_medicine_context(extraction)
        
        return create_response({
            "success": True,
            "medicine_info": extraction,
            "message": f"Analyzed: {extraction.get('generic_name', 'Unknown')} {extraction.get('strength', '')}"
        })
        
    except Exception as e:
        logging.error(f"Upload error: {e}")
        return create_response({"error": str(e)}, 500)


@app.route(route="chat", methods=["POST", "OPTIONS"])
def chat(req: func.HttpRequest) -> func.HttpResponse:
    """Process chat message and return response with tools used."""
    
    if req.method == "OPTIONS":
        return add_cors_headers(func.HttpResponse(status_code=200))
    
    try:
        # Parse request
        body = req.get_json()
        session_id = body.get("session_id")
        message = body.get("message")
        
        if not session_id or not message:
            return create_response({"error": "Missing session_id or message"}, 400)
        
        # Get session
        session = get_or_create_session(session_id)
        memory = session["memory"]
        query_rewriter = session["query_rewriter"]
        agent = session["agent"]
        
        # Rewrite query
        rewritten_query = query_rewriter.rewrite(message, memory)
        
        # Build agent input
        agent_input = build_agent_input(rewritten_query, memory)
        
        # Run agent
        result = agent.invoke({"input": agent_input})
        
        # Initialize all tools with "not_used" status
        all_tools = {
            "search_drug_database": {"name": "search_drug_database", "status": "not_used", "success": False},
            "get_fda_adverse_events": {"name": "get_fda_adverse_events", "status": "not_used", "success": False},
            "calculate_dosage": {"name": "calculate_dosage", "status": "not_used", "success": False},
            "check_medicine_expiry": {"name": "check_medicine_expiry", "status": "not_used", "success": False},
            "llm_knowledge": {"name": "llm_knowledge", "status": "not_used", "success": False}
        }
        
        # Track which tools were called and their results
        tools_called = []
        if "intermediate_steps" in result:
            for step in result["intermediate_steps"]:
                if hasattr(step[0], 'tool'):
                    tool_name = step[0].tool
                    tool_output = str(step[1]) if len(step) > 1 else ""
                    
                    # Determine if tool was successful (had useful results)
                    is_successful = True
                    
                    # Check for failure indicators in output
                    # Only mark as failed if explicitly no results found
                    failure_indicators = [
                        "No information found for",
                        "Could not find any",
                        "Dosage calculation not available",
                        "does not exist in",
                        "Error searching drug database",
                        "Error querying FDA"
                    ]
                    
                    for indicator in failure_indicators:
                        if indicator.lower() in tool_output.lower():
                            is_successful = False
                            break
                    
                    # Update tool status
                    if tool_name in all_tools:
                        all_tools[tool_name]["status"] = "success" if is_successful else "failed"
                        all_tools[tool_name]["success"] = is_successful
                        tools_called.append(tool_name)
        
        response_text = result["output"]
        
        # Check if response likely uses LLM knowledge
        llm_knowledge_used = False
        
        # If no tools were called, LLM knowledge was definitely used
        if len(tools_called) == 0:
            llm_knowledge_used = True
        
        # If tools were called but none succeeded, LLM knowledge was used
        successful_tools = [t for t in all_tools.values() if t["success"] and t["name"] != "llm_knowledge"]
        if len(tools_called) > 0 and len(successful_tools) == 0:
            llm_knowledge_used = True
        
        # Check for LLM knowledge indicators in response
        llm_indicators = [
            "Based on my general knowledge",
            "Based on my knowledge",
            "generally used",
            "typically used", 
            "commonly used",
            "is generally",
            "is typically",
            "is commonly",
            "was first synthesized",
            "was invented",
            "was discovered"
        ]
        
        for indicator in llm_indicators:
            if indicator.lower() in response_text.lower():
                llm_knowledge_used = True
                break
        
        # Update LLM knowledge status
        if llm_knowledge_used:
            all_tools["llm_knowledge"]["status"] = "success"
            all_tools["llm_knowledge"]["success"] = True
        
        # Convert to list format for frontend
        tools_status = list(all_tools.values())
        
        # Update memory
        memory.add_turn(
            user_message=message,
            assistant_message=response_text,
            rewritten_query=rewritten_query
        )
        
        return create_response({
            "response": response_text,
            "tools_used": tools_called,  # For backward compatibility
            "tools_status": tools_status,  # All tools with status
            "rewritten_query": rewritten_query if rewritten_query != message else None,
            "medicine_context": memory.medicine_context.to_dict() if memory.has_medicine_context() else None
        })
        
    except Exception as e:
        logging.error(f"Chat error: {e}")
        return create_response({"error": str(e)}, 500)


@app.route(route="clear", methods=["POST", "OPTIONS"])
def clear(req: func.HttpRequest) -> func.HttpResponse:
    """Clear session memory."""
    
    if req.method == "OPTIONS":
        return add_cors_headers(func.HttpResponse(status_code=200))
    
    try:
        body = req.get_json()
        session_id = body.get("session_id")
        
        if session_id and session_id in sessions:
            sessions[session_id]["memory"].clear()
            logging.info(f"Cleared session: {session_id}")
        
        return create_response({"success": True, "message": "Session cleared"})
        
    except Exception as e:
        logging.error(f"Clear error: {e}")
        return create_response({"error": str(e)}, 500)


@app.route(route="session/{session_id}", methods=["GET", "OPTIONS"])
def get_session(req: func.HttpRequest) -> func.HttpResponse:
    """Get session info."""
    
    if req.method == "OPTIONS":
        return add_cors_headers(func.HttpResponse(status_code=200))
    
    session_id = req.route_params.get("session_id")
    
    if session_id not in sessions:
        return create_response({
            "has_medicine": False,
            "medicine_name": None
        })
    
    memory = sessions[session_id]["memory"]
    return create_response({
        "has_medicine": memory.has_medicine_context(),
        "medicine_name": memory.get_medicine_name() if memory.has_medicine_context() else None,
        "medicine_info": memory.medicine_context.to_dict() if memory.has_medicine_context() else None
    })
