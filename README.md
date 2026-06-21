# 🎧 SupportFlow AI

A production-oriented **agentic customer-support system** that investigates cases, retrieves
company knowledge, researches live product updates, drafts grounded responses, and performs
approved operational actions.

![Status](https://img.shields.io/badge/Status-Portfolio%20Ready-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1c3c3c)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-dc244c)

---

> **Controlled autonomy:** SupportFlow executes safe read-only operations automatically.
> Risky responses and external write actions pause for authenticated human approval.

All included customer, order, ticket, and policy records are synthetic.

---

## ✨ Features

### 🧠 Agentic Workflow
- Stateful LangGraph orchestration
- Risk classification and human-in-the-loop approval
- Multi-tool workflows with complete audit history
- Persistent workflow checkpoints and customer memory

### 🔎 Knowledge and Research
- Contextual RAG over PDF policies and CSV FAQs
- Gemini embeddings with Qdrant Cloud retrieval
- Customer, order, and ticket-history context
- Tavily web research with domain allowlisting and caching

### 🛠️ Operational Tools
- Validated customer, order, and ticket lookup tools
- Jira issue preparation and creation
- Approval gates and duplicate-action prevention
- Combined Tavily research to approved Jira workflow

### 🛡️ Security and Reliability
- Prompt-injection and encoded-attack detection
- RAG and web-content poisoning quarantine
- Output credential and sensitive-data checks
- Customer-ticket ownership and memory isolation
- LangSmith tracing with PII and secret redaction

### 💬 Staff Interface
- Streamlit chat workspace
- Policy citations, web sources, and customer memory
- Jira payload preview and approve/edit/reject controls
- Risk signals, security flags, and workflow timeline

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Groq API key
- Gemini API key
- Qdrant Cloud cluster
- Optional: Redis Cloud, Tavily, Jira Cloud, and LangSmith

### 1. Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

### 2. Configure

Add the required credentials to `.env`:

```env
GROQ_API_KEY=
GROQ_GENERATION_MODEL=

GEMINI_API_KEY=
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=supportflow_knowledge
```

Optional integrations are documented in `.env.example`. Never commit `.env`.

### 3. Ingest Knowledge

```powershell
python scripts/ingest.py
```

### 4. Start the API

```powershell
uvicorn supportflow.api:app --reload
```

### 5. Start the Staff UI

```powershell
streamlit run ui/app.py
```

### 6. Open
- Staff UI: http://localhost:8501
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## ☁️ Deployment

SupportFlow uses two services: FastAPI hosts the agent, and Streamlit hosts the staff UI.

### 1. Deploy FastAPI

Push the repository to GitHub and create a Render Blueprint from `render.yaml`. In Render,
provide the secret environment variables requested by the Blueprint, using the same values
from local `.env`. Set a long random `STAFF_API_KEY`, then verify:

```text
https://your-api-host/health
```

### 2. Deploy Streamlit

In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from the same
GitHub repository and use `ui/app.py` as the entrypoint. In **Advanced settings → Secrets**,
add:

```toml
SUPPORTFLOW_API_URL = "https://your-api-host"
STAFF_API_KEY = "the-same-random-key-configured-on-the-api"
```

The browser never receives provider, database, Jira, or tracing credentials. Those remain
on the FastAPI host. Keep Jira and Tavily mock modes enabled for the first deployment, then
enable each real integration separately after testing.

## 🏗️ Architecture

```text
┌──────────────────┐       ┌──────────────────┐
│  Streamlit Staff │──────▶│  FastAPI Service │
│     Workspace    │       └────────┬─────────┘
└──────────────────┘                │
                           ┌────────▼─────────┐
                           │ LangGraph Agent  │
                           │ Risk + Approvals │
                           └────────┬─────────┘
                                    │
          ┌──────────────┬──────────┼──────────┬──────────────┐
          ▼              ▼          ▼          ▼              ▼
   Qdrant + Gemini     Redis      Tavily      Jira         LangSmith
   RAG + Embeddings    Memory     Research    Actions      Tracing
```

### Tech Stack
- **Agent orchestration:** LangGraph
- **API:** FastAPI
- **Interface:** Streamlit
- **Generation:** Groq Cloud
- **Embeddings:** Gemini
- **Vector database:** Qdrant Cloud
- **Memory/checkpoints:** Redis
- **Tools:** Tavily and Jira Cloud
- **Observability:** LangSmith

## 📁 Project Structure

```text
supportflow-ai/
├── src/supportflow/
│   ├── agent/              # LangGraph state, nodes, and routing
│   ├── tools/              # Jira, Tavily, and data tools
│   ├── api.py              # FastAPI endpoints
│   ├── contextual_rag.py   # Qdrant retrieval pipeline
│   ├── memory.py           # Redis and local memory
│   ├── observability.py    # LangSmith tracing and redaction
│   └── security.py         # Input, source, and output guardrails
├── ui/app.py               # Streamlit staff workspace
├── data/data/              # Synthetic knowledge and support records
├── scripts/                # Ingestion and evaluation commands
└── tests/                  # Workflow, tool, security, and API tests
```

## 🧪 Testing

```powershell
python -m pytest -q
python scripts/security_evaluate.py
python -u scripts/evaluate.py --dataset heldout
```

## 🔒 Security

- Store credentials only in environment variables or deployment secrets.
- Keep Jira write actions behind staff authentication and human approval.
- Keep `LANGSMITH_CAPTURE_CONTENT=false` for real customer data.
- Review deployment privacy, retention, CORS, authentication, and rate limits before
  processing production customer information.

Credits to : https://github.com/NirDiamant/agents-towards-production
