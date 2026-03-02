# AI/ML Chatbot (Local, Production-Ready)

A production-ready **100% local** AI/ML chatbot built for AI/ML Engineer portfolios. It uses open-source Hugging Face models for generation, embeddings, and sentiment, plus a modern web UI.

**No OpenAI, no paid APIs, no cloud inference** — everything runs locally using models downloaded from the Hugging Face Hub at runtime.

---

## Features

- **Local LLM**: `google/flan-t5-base` for question answering and chat (no API keys required)
- **Semantic Search**: `sentence-transformers/all-MiniLM-L6-v2` + **FAISS** for context retrieval
- **Sentiment Analysis**: DistilBERT SST-2 model for positive/negative classification
- **Intent Classification**: Rule-based intents: Greeting, Question, Technical, Casual
- **Conversation Memory**: Sliding window + semantic similarity for coherent multi-turn chat
- **Performance Monitoring**: `/metrics` and `/health` endpoints for observability
- **Modern UI**: React + Tailwind dark theme, chat bubbles, loading state, metadata chips
- **GPU Optional**: Automatically uses GPU (`torch.cuda.is_available()`) when available, falls back to CPU

---

## Tech Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, Pydantic, logging
- **ML / AI**: Hugging Face Transformers, Sentence-Transformers, Torch, FAISS
- **Frontend**: React (Vite), Tailwind CSS, Axios, standalone HTML fallback
- **DevOps**: Dockerfile (backend), `.env` support, structured logging

---

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌──────────────────┐
│   React     │────▶│   FastAPI   │────▶│  Chat Service    │
│   Frontend  │     │   Backend   │     │  (Orchestrator)  │
└─────────────┘     └─────────────┘     └────────┬─────────┘
                                                 │
                    ┌────────────────────────────┼────────────────────────────┐
                    │                            │                            │
                    ▼                            ▼                            ▼
             ┌─────────────┐             ┌─────────────┐             ┌─────────────┐
             │  Flan-T5    │             │  Embeddings │             │  Sentiment  │
             │  (LLM)      │             │  + FAISS    │             │  DistilBERT │
             └─────────────┘             └─────────────┘             └─────────────┘
```

## Model Selection Reasoning

| Model | Purpose | Rationale |
|-------|---------|-----------|
| **google/flan-t5-base** | Text generation | Instruction-tuned, efficient on CPU, good balance of quality/speed |
| **all-MiniLM-L6-v2** | Embeddings | Fast, 384-dim, strong semantic similarity for retrieval |
| **distilbert-sst-2** | Sentiment | Lightweight BERT variant, 97% accuracy on SST-2 |

## ML Pipeline

1. **User Input** → Frontend sends the user message to `/chat`.
2. **Sentiment & Intent** → DistilBERT predicts sentiment; rule-based classifier predicts intent.
3. **Context Retrieval** → Sentence-Transformers embeds the input, FAISS searches similar past turns.
4. **Conversation Memory** → A sliding window of recent user/assistant pairs is kept.
5. **Structured Prompting** → Chat service builds a ChatGPT-style prompt with:
   - System instructions (polite, neutral, no personal preferences)
   - Retrieved semantic context
   - Conversation history window
6. **Generation (Flan-T5)** → LLMService generates a response using Flan-T5 with safe token limits and sampling.
7. **Storage** → The new exchange is appended to conversation history and added to the FAISS index.

## Project Structure

```
Chatbot/
├── app.py                     # Main entry point (uvicorn runner)
├── requirements.txt           # Points to backend/requirements.txt
├── README.md
├── .gitignore
├── .env.example               # Root example env (optional)
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI app, lifespan, CORS
│   │   ├── config.py         # Settings from .env (models, tokens, CORS)
│   │   ├── models/           # Pydantic request/response schemas
│   │   ├── services/
│   │   │   ├── llm_service.py        # Flan-T5 text generation (GPU/CPU auto)
│   │   │   ├── chat_service.py       # Full chat pipeline + memory
│   │   │   ├── sentiment_service.py  # DistilBERT sentiment (GPU/CPU auto)
│   │   │   └── intent_service.py     # Rule-based intent classifier
│   │   ├── routes/           # API endpoints (chat, sentiment, classify, health/metrics)
│   │   ├── embeddings/       # FAISS + Sentence-Transformers store
│   │   └── utils/            # Logger, metrics
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── components/
    │   │   └── ChatUI.jsx    # ChatGPT-style UI
    │   ├── App.jsx
    │   └── main.jsx
    ├── standalone.html       # Pure-HTML fallback UI (no Node.js)
    ├── package.json
    └── vite.config.js
```

## Installation & Setup

### Prerequisites

- **Python**: 3.10 or later
- **RAM**: 4GB+ recommended (models download on first run)
- **Optional**: Node.js 18+ (only needed for the React UI)

> All models are downloaded dynamically from Hugging Face on first run. No model weights are stored in the repo.

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd Chatbot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

From the project root:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Optional) Configure environment variables

By default, sensible values are baked into `backend/app/config.py`. To override:

```bash
cd backend
copy .env.example .env   # Windows
# or
cp .env.example .env     # macOS / Linux
```

Then edit `backend/.env` to change model names, token limits, or CORS origins.

### 5. Run the chatbot backend

From the project root (`Chatbot/`), with the virtual environment active:

```bash
python app.py
```

The API will start at `http://localhost:8000`.

- Swagger docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Health: `http://localhost:8000/health`
- Metrics: `http://localhost:8000/metrics`

### 6. Run the frontend (React UI, optional)

**Requires Node.js 18+**.

```bash
cd frontend
npm install
npm run dev
```

Then open `http://localhost:5173` in your browser. The Vite dev server proxies API calls to the backend.

### 7. Run the standalone HTML UI (no Node.js)

If you don’t want to install Node.js, you can still use a basic UI:

```bash
cd frontend
python -m http.server 3000
```

Then open `http://localhost:3000/standalone.html` in your browser.

> Make sure `python app.py` is running in another terminal so the backend is available on port 8000.

### Docker (Backend only)

```bash
cd backend
docker build -t ai-chatbot-backend .
docker run -p 8000:8000 ai-chatbot-backend
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Send message, get response + sentiment + intent + response_time_ms |
| DELETE | `/chat` | Clear conversation history |
| POST | `/sentiment` | Analyze sentiment of text |
| POST | `/classify` | Classify intent of text |
| GET | `/health` | Health check, models_loaded status |
| GET | `/metrics` | total_requests, avg_response_time_ms, uptime_seconds |

## Configuration

See `.env.example` files at the root and in `backend/`. Key variables:

- `MAX_NEW_TOKENS` / `MIN_NEW_TOKENS`: Control response length
- `MEMORY_WINDOW_SIZE`: Number of past exchanges in prompt
- `FAISS_SIMILARITY_THRESHOLD`: Min similarity for context retrieval

## GPU Support

- The code automatically checks `torch.cuda.is_available()` and uses GPU when present.
- If no GPU is available, it falls back to CPU without any code changes required.
- You can still force CPU-only installs by installing the CPU build of PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Example Usage

Once the backend is running (`python app.py`):

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"Explain transformers in NLP\"}"
```

You should see a JSON response containing:

- `response`: Model-generated answer
- `sentiment`: Detected sentiment of your question
- `intent`: Detected intent (e.g., technical)
- `response_time_ms`: Inference latency

## Future Improvements

- [ ] GPU-optimized batching and streaming responses (SSE/WebSockets)
- [ ] RAG with external documents (PDFs, knowledge base)
- [ ] User authentication and per-user conversation history
- [ ] Fine-tune Flan-T5 on custom domain data
- [ ] Replace rule-based intent with a trained classifier

## License

This project is released under the **MIT License**. You are free to use, modify, and distribute it, provided you retain the license and attribution.
