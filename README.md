# MaskingLens: An Agentic RAG Research Assistant

## Project Overview

MaskingLens is an AI-powered research assistant designed to investigate ADHD masking behaviors among women through academic literature. The project aims to address challenges in identifying gender-specific findings, comparing research outcomes, and recognizing gaps in existing literature.

The system will implement and compare traditional Retrieval-Augmented Generation (RAG) and Agentic RAG to evaluate whether adaptive retrieval, query refinement, and evidence verification improve the quality and reliability of research responses.

## Objectives

- Retrieve relevant information from academic research papers.
- Identify gender-specific findings and statistics related to ADHD masking.
- Compare findings across multiple studies.
- Identify contradictory findings and potential research gaps within the available literature.
- Generate evidence-grounded responses with traceable source citations.
- Evaluate traditional RAG against Agentic RAG.

## System Architecture

```text
Research Papers (PDFs)
         |
    Text Extraction
         |
    Text Chunking
         |
  Embedding Generation
         |
   ChromaDB Storage
         |
   Semantic Retrieval
         |
    +----+----+
    |         |
 Basic RAG  Agentic RAG
    |         |
    +----+----+
         |
   Response Evaluation
         |
    User Interface
```

## Technologies

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenAI API | Language generation and embeddings |
| PyMuPDF | PDF text extraction |
| ChromaDB | Persistent vector storage |
| LangChain | Text chunking and RAG components |
| LangGraph | Planned agentic workflow orchestration |
| Streamlit | Planned user interface |
| Pandas | Planned evaluation and results analysis |
| GitHub | Version control |

## Dataset

The initial development corpus consists of three academic research papers related to ADHD and masking behaviors. The corpus will be expanded after the initial retrieval pipeline has been validated.

| Research Paper | Pages |
|---|---:|
| Ai et al. | 15 |
| Wicherkiewicz et al. | 9 |
| Wurth et al. | 10 |
| **Total** | **34** |

Research papers are not included in the public repository due to potential copyright and redistribution restrictions.

## Document Ingestion

The ingestion pipeline performs the following operations:

1. Loads academic research papers in PDF format.
2. Extracts text at the page level using PyMuPDF.
3. Splits extracted text into overlapping chunks.
4. Assigns unique identifiers and source metadata to each chunk.
5. Generates embeddings using OpenAI's embedding model.
6. Stores embeddings, document text, and metadata in ChromaDB.
7. Skips previously indexed chunks to reduce duplicate storage and unnecessary API usage.

### Configuration

| Parameter | Value |
|---|---|
| Language model | `gpt-6-luna` |
| Embedding model | `text-embedding-3-small` |
| Embedding dimensions | 1,536 |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Embedding batch size | 50 |
| Retrieval Top-K | 5 |
| Maximum additional retrieval attempts | 3 |

### Initial Ingestion Results

| Metric | Result |
|---|---:|
| Research papers processed | 3 |
| Pages extracted | 34 |
| Text chunks generated | 317 |
| Chunks successfully stored | 317 |
| Missing chunks | 0 |
| Storage completion rate | 100% |

The database count was independently verified after ingestion, confirming that all 317 chunks were successfully stored.

## Project Structure

```text
maskinglens/
├── adhd-agent/
│   └── papers/
├── lit-review-data/
├── vector_db/
├── .venv/
├── .env
├── .env.example
├── .gitignore
├── config.py
├── test_api.py
├── ingest.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

| File | Description |
|---|---|
| `config.py` | Centralized project configuration |
| `test_api.py` | Verifies language model and embedding API connectivity |
| `ingest.py` | Handles PDF extraction, chunking, embedding, and storage |
| `requirements.txt` | Project dependencies |
| `requirements-lock.txt` | Installed dependency versions |
| `.env.example` | Environment variable configuration template |
| `vector_db/` | Locally generated persistent vector database |

## Installation and Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd maskinglens
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Add your OpenAI API key to the `.env` file:

```text
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-6-luna
EMBEDDING_MODEL=text-embedding-3-small
```

An OpenAI API account with available credits and access to the configured models is required.

### 5. Test API connectivity

```bash
python test_api.py
```

### 6. Add research papers

Place authorized PDF documents in:

```text
adhd-agent/papers/
```

### 7. Run document ingestion

```bash
python ingest.py
```

The vector database will automatically be created in the `vector_db/` directory.

## Evaluation Plan

The project will compare traditional RAG and Agentic RAG using the same research corpus and evaluation questions.

Proposed evaluation metrics include:

- Answer accuracy
- Retrieval relevance
- Citation accuracy
- Evidence completeness
- Unsupported claim frequency
- Ability to identify contradictory findings
- Response latency
- API token consumption and cost

The evaluation will investigate whether additional agentic reasoning and retrieval improve response quality enough to justify their computational cost.

## Development Roadmap

- [x] Project environment setup
- [x] Dependency installation and verification
- [x] OpenAI API configuration
- [x] PDF text extraction
- [x] Document chunking and metadata assignment
- [x] Embedding generation
- [x] Persistent vector database
- [ ] Semantic similarity retrieval
- [ ] Traditional RAG implementation
- [ ] Agentic RAG implementation
- [ ] Adaptive query refinement
- [ ] Evidence and citation verification
- [ ] Research corpus expansion
- [ ] Streamlit interface
- [ ] Comparative evaluation
- [ ] Final documentation

## Current Limitations

- PDF extraction may introduce formatting issues, including excessive whitespace, merged words, and incorrect reading order.
- Statistical tables may require additional preprocessing.
- The initial corpus contains only three research papers.
- The ingestion pipeline does not currently remove outdated chunks when source documents are modified or deleted.
- Retrieval quality and answer accuracy have not yet been evaluated.
- API usage requires available credits.

## Ethical Considerations

MaskingLens is intended to support academic research rather than provide medical diagnoses or clinical recommendations. Generated responses should be verified against original publications, particularly when interpreting statistical findings.

The system should distinguish findings specific to women with ADHD from findings involving broader populations or other neurodevelopmental conditions. Missing evidence within the available corpus should not be interpreted as evidence that a finding does not exist in the broader literature.

API credentials, copyrighted research documents, and locally generated vector databases are excluded from version control.

## Project Status

**In development — Phase 1: Document Ingestion Complete**

The initial document ingestion pipeline has been successfully implemented and validated. The next development phase focuses on semantic retrieval and establishing a traditional RAG baseline.

## Phase 2: Corpus ingestion (parsing, chunking, storage)

**Goal:** Turn the local PDF corpus into searchable text and cached structured storage that both the baseline RAG (condition A) and the agent (condition C) use.

**Scope change from the proposal:** The corpus is a fixed set of 20-30 PDFs I collected myself, so the agent's search tool queries this local corpus instead of live literature APIs. The agent extracts a broader set of study characteristics (sample size, age range, sample type, diagnostic method, masking measure, and female/male counts when reported), because not every paper reports a sex/gender breakdown. Papers without one serve as "not found" test cases.

**Pipeline**
1. Parse each PDF into text with PyMuPDF. pdfplumber is the second parser the agent can retry with when a table fails.
2. Split the text into chunks with metadata (paper ID, section, page).
3. Embed the chunks with a small local sentence-transformers model and store them in ChromaDB.
4. Cache parsed text and the paper manifest in SQLite so nothing is re-parsed or re-paid for.

**Design decisions**
- 5 papers are held out and not used during development, only for the final evaluation.
- Development starts on 3 papers (one with counts in the text, one with counts only in a table, one with no breakdown) before widening to the full corpus.

## Phase 3: Implement adaptive agentic RAG workflow using LangGraph
- Add evidence sufficiency assessment
- Implement adaptive query refinement
- Enable source-specific retrieval
- Accumulate and deduplicate research evidence
- Implement conditional routing and retry limits
- Track latency, token usage, and retrieval operations
- Conduct preliminary functional evaluation

## Phase 4: Research Verification and Corpus Expansion
-Citation ID extraction and validation.
-LLM-based factual claim verification.
-Numerical accuracy and research population verification.
-Integration of verification into the LangGraph workflow.
-Improved evidence sufficiency assessment and early stopping.
-Adaptive, source-specific query refinement.
-Expanded research corpus from 3 to 20 documents.
-Automated comparative evaluation and experimental logging.

## Phase 5: Interactive research app with Streamlit

-Baseline RAG with fixed semantic retrieval.
-Agentic RAG with adaptive retrieval and evidence assessment.
-Side-by-side architecture comparison.
-Research answers with traceable evidence citations.
-Expandable research passages and source information.
-Adaptive search history and query refinement transparency.
-Individual claim verification results.
-Computational performance metrics and comparison charts.
-Research corpus and model configuration overview.
-Session-based result persistence.
-Custom navy and teal interface.

How to run on local host:
1. source .venv-mask/bin/activate
2. python3 -m pip install -r requirements.txt
3. python3 -m streamlit run app.py