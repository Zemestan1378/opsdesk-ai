# OpsDesk AI
### RAG-Powered IT Helpdesk & Incident Management Agent

OpsDesk AI is an AI-powered IT support assistant that combines **Retrieval-Augmented Generation (RAG)**, **LLM Tool Calling**, and **Human-in-the-Loop approval** to help employees troubleshoot IT issues and manage support tickets.

The system retrieves relevant IT documentation, checks service status, prepares support ticket drafts, and tracks existing tickets through a conversational interface.

---

## Key Features

- **Knowledge-Based Question Answering:** Retrieves relevant IT documentation using semantic search.
- **Multilingual Embeddings:** Uses Sentence Transformers for semantic representations of English and multilingual queries.
- **LLM Agent:** Uses Qwen 2.5 through Ollama with native function calling.
- **Tool Execution:** Supports knowledge search, service status checks, ticket creation, and ticket lookup.
- **Human-in-the-Loop:** Requires explicit user approval before creating a support ticket.
- **Ticket Management:** Stores and tracks support tickets using SQLite and SQLAlchemy.
- **REST API:** Exposes functionality through FastAPI.
- **RAG Evaluation:** Measures retrieval performance using Hit Rate@K and Mean Reciprocal Rank (MRR).
- **Automated Testing:** Includes Pytest tests for RAG components and ticket management.

## Architecture

```mermaid
flowchart TD
    A[User Request] --> B[FastAPI]
    B --> C[Support Agent]
    C <--> D[Qwen 2.5 / Ollama]

    C --> E[Tool Calling]

    E --> F[RAG Search]
    E --> G[Service Status]
    E --> H[Ticket Management]

    F --> I[Embedding Model]
    I --> J[ChromaDB]

    H --> K[Ticket Draft]
    K --> L[Human Approval]
    L --> M[SQLite]

    G --> N[Simulated Service Registry]

    J --> C
    N --> C
    M --> C

    C --> O[Final Response]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | Qwen 2.5 3B |
| LLM Runtime | Ollama |
| Embedding Model | paraphrase-multilingual-MiniLM-L12-v2 |
| Vector Database | ChromaDB |
| RAG | Custom RAG Pipeline |
| Agent | Native LLM Tool Calling |
| Backend | FastAPI |
| Database | SQLite |
| ORM | SQLAlchemy |
| Data Validation | Pydantic |
| Testing | Pytest |

## Project Structure

```text
opsdesk-ai/
│
├── app/
│   ├── agent/
│   │   ├── agent.py
│   │   ├── approval.py
│   │   └── tools.py
│   │
│   ├── api/
│   │   ├── routes.py
│   │   └── schemas.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── db/
│   │   ├── database.py
│   │   ├── models.py
│   │   └── ticket_service.py
│   │
│   ├── llm/
│   │   └── ollama_client.py
│   │
│   └── rag/
│       ├── answer_evaluation.py
│       ├── chunker.py
│       ├── embeddings.py
│       ├── evaluation.py
│       ├── loader.py
│       ├── pipeline.py
│       ├── qa.py
│       ├── retriever.py
│       └── vector_store.py
│
├── data/
│   ├── knowledge_base/
│   ├── evaluation_set.json
│   └── answer_evaluation_set.json
│
├── tests/
│   ├── test_rag.py
│   ├── test_ticket_service.py
│   ├── diagnose_retrieval.py
│   └── evaluate_answers.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Zemestan1378/opsdesk-ai.git
cd opsdesk-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Update the configuration if necessary.

### 5. Install and start Ollama

Download Ollama:

https://ollama.com/download

Pull the Qwen model:

```bash
ollama pull qwen2.5:3b
```

The application is configured to run LLM inference on CPU to reduce GPU memory requirements.

## Configuration

The main configuration is managed through environment variables.

| Variable | Description |
|---|---|
| `OLLAMA_BASE_URL` | Ollama API endpoint |
| `OLLAMA_MODEL` | LLM model name |
| `EMBEDDING_MODEL` | Sentence Transformer model |
| `CHROMA_PERSIST_DIR` | ChromaDB storage path |
| `KNOWLEDGE_BASE_DIR` | IT documentation directory |
| `DATABASE_URL` | SQLite database connection |
| `CHUNK_SIZE` | Maximum chunk size in characters |
| `CHUNK_OVERLAP` | Overlap between chunks |
| `TOP_K` | Number of retrieved chunks |

## Knowledge Base Ingestion

OpsDesk AI supports PDF, TXT, and Markdown documents.

Place IT support documents in:

```text
data/knowledge_base/
```

Run the ingestion pipeline:

```powershell
python -c "from app.rag.pipeline import get_document_pipeline; print(get_document_pipeline().ingest_directory())"
```

The pipeline performs:

1. Document loading and text extraction.
2. Text chunking with overlap.
3. Embedding generation.
4. Vector storage in ChromaDB.

## Running the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

Health check:

http://127.0.0.1:8000/health

## API Endpoints

### 1. Run the Support Agent

`POST /api/v1/agent/run`

Example request:

```json
{
  "message": "My VPN authentication is failing. Please help me troubleshoot the issue."
}
```

The agent can retrieve relevant documentation and select appropriate tools.

### 2. Confirm or Reject a Support Ticket

`POST /api/v1/tickets/confirm`

Example approval request:

```json
{
  "approval_token": "YOUR_APPROVAL_TOKEN",
  "approved": true
}
```

Ticket creation is performed only after explicit user approval.

### 3. Ticket Tracking

Ticket tracking is available through the agent using the `get_ticket_status` tool.

## Agent Tools

| Tool | Responsibility |
|---|---|
| `search_knowledge_base` | Semantic search over IT documentation |
| `check_service_status` | Check simulated service status |
| `create_support_ticket` | Prepare a support ticket draft |
| `get_ticket_status` | Retrieve an existing ticket |

## Retrieval Evaluation

The retrieval component was evaluated using a manually curated dataset of 8 IT support queries across four categories:

- VPN
- Email
- Network
- Account Access

### Evaluation Results

| Metric | Result |
|---|---:|
| Hit Rate@3 | 1.00 |
| MRR@3 | 0.9375 |
| Evaluation Queries | 8 |

These results represent an initial evaluation on a small test dataset and should not be interpreted as production-level performance guarantees.

The evaluation implementation is available in:

```text
app/rag/evaluation.py
```

## Automated Testing

Run the test suite:

```bash
python -m pytest tests/ -v
```

The tests cover:

- Document loading
- Text chunking
- Metadata preservation
- Retriever behavior
- Empty knowledge base handling
- Ticket creation and retrieval
- Ticket status updates
- Input validation

## Current Limitations

This repository is an experimental MVP rather than a production-ready enterprise helpdesk.

- Service status information is simulated and is not connected to real monitoring infrastructure.
- Pending ticket approvals are stored in memory and are lost when the application restarts.
- User authentication and authorization have not yet been implemented.
- SQLite and local ChromaDB are