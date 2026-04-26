# 🏥 MedAssist Backend — Azure Functions API

Serverless backend for the MedAssist Agentic Medical Chatbot, powered by Azure Functions (Python).

## 🏗️ Architecture

```
backend/
├── function_app.py          # Azure Functions entry point (4 HTTP endpoints)
├── components/
│   ├── memory.py            # Conversation state & medicine context
│   ├── query_rewriter.py    # Multi-turn query resolution
│   └── vision_extractor.py  # GPT-4o Vision for medicine images
├── tools/
│   ├── rag_search.py        # Tool 1: ChromaDB vector search
│   ├── fda_api.py           # Tool 2: OpenFDA adverse events API
│   ├── dosage_calc.py       # Tool 3: Weight-based dosage calculator
│   └── expiry_check.py      # Tool 4: Medicine expiry checker
├── data/drug_guides/        # Medical PDF documents for RAG
├── build_vectorstore.py     # Utility to build ChromaDB from PDFs
├── host.json                # Azure Functions host config
└── requirements.txt         # Python dependencies
```

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- [Azure Functions Core Tools v4](https://learn.microsoft.com/en-us/azure/azure-functions/functions-run-local)

### Setup
```bash
# Clone
git clone https://github.com/rajaganaa/medassist-backend.git
cd medassist-backend

# Virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Environment variables
cp .env.example .env
# Edit .env with your GitHub Models API key

# Build vector store from PDFs
python build_vectorstore.py

# Run locally
func start
```

The API will be available at `http://localhost:7071/api/`

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/chat` | POST | Send message to agent |
| `/api/upload-image` | POST | Analyze medicine image |
| `/api/clear` | POST | Clear session memory |
| `/api/session/{id}` | GET | Get session info |

## 🔑 Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | GitHub Models API key |
| `OPENAI_BASE_URL` | `https://models.inference.ai.azure.com` |
| `OPENAI_MODEL` | Model name (default: `gpt-4o-mini`) |

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

*Part of the [MedAssist](https://github.com/rajaganaa/medassist-frontend) project by RAJAGANAPATHY M*
