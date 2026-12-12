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


## Formal Experimental Evaluation

### Experimental Design

MaskingLens was evaluated through a comparative experiment between traditional RAG and agentic RAG to investigate whether adaptive retrieval improves the quality and completeness of academic research responses.

Both architectures were evaluated using the same research corpus, language model, embedding model, and initial retrieval configuration.

| Parameter | Configuration |
|---|---|
| Research documents | 20 |
| Indexed chunks | 2,803 |
| Evaluation questions | 20 |
| Question categories | 5 |
| Total experimental runs | 40 |
| Language model | gpt-6-luna |
| Embedding model | text-embedding-3-small |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Top-k retrieval | 5 |
| Maximum retrieval retries | 3 |

### Experimental Results

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Human-evaluated answer quality | 76% | 81% |
| Mean automated claim support | 98.06% | 93.74% |
| Average unique evidence chunks | 5.0 | 10.5 |
| Average retrieval calls | 1.0 | 3.1 |
| Average response time | 7.83 s | 17.51 s |
| Average LLM tokens | 3,833 | 15,145 |
| Invalid citation IDs | 0 | 0 |
| Successful executions | 20/20 | 20/20 |

### Human Evaluation

Generated responses were evaluated using a 10-point rubric consisting of correctness, completeness, population precision, and acknowledgment of evidence limitations.

![Overall answer quality](evaluation/figures/01_answer_quality.png)

Agentic RAG achieved an overall score of 81%, compared with 76% for baseline RAG, representing a five-percentage-point improvement.

![Category performance](evaluation/figures/02_category_quality.png)

The largest improvement occurred in cross-study comparison, where agentic RAG increased answer quality from 72.5% to 92.5%. This suggests that adaptive retrieval may be particularly beneficial for research tasks requiring evidence integration across multiple academic publications.

### Automated Verification versus Human Evaluation

![Grounding versus answer quality](evaluation/figures/03_grounding_vs_quality.png)

Although baseline RAG achieved a higher automated claim support rate, agentic RAG achieved higher human-evaluated answer quality.

This demonstrates an important distinction between evidence grounding and answer completeness. A response can be fully supported by retrieved evidence while failing to answer the original research question.

### Evidence Coverage

![Retrieval coverage](evaluation/figures/04_retrieval_coverage.png)

Agentic RAG retrieved an average of 10.5 unique evidence chunks per question, compared with 5.0 for baseline RAG, representing a 110% increase in retrieved evidence volume.

However, increased retrieval volume does not necessarily establish increased evidence relevance.

### Computational Trade-offs

![Token consumption](evaluation/figures/05a_tokens.png)

![Response latency](evaluation/figures/05b_latency.png)

Agentic RAG consumed approximately 3.95 times as many LLM tokens and required 2.24 times the response time of baseline RAG.

These findings highlight the trade-off between research answer completeness and computational efficiency.

### Limitations

- The evaluation corpus contains only 20 academic publications.
- Some evaluation questions overlap with questions used during development.
- Each question was evaluated once per architecture.
- Automated verification uses the same language model rather than an independent evaluator.
- Human evaluation was conducted by a single reviewer without blinded architecture labels.
- Some reference answers remain provisional pending full corpus validation.
- PDF preprocessing introduced non-substantive chunks, including repetitive article headers.
- Retrieval volume does not independently measure evidence relevance.
- Recorded token consumption excludes embedding tokens.
- Latency measurements have slightly different timing boundaries between architectures.
- The reported improvements are descriptive and do not establish statistical significance.

### Future Development

Future iterations of MaskingLens will investigate:

- Improved PDF preprocessing and removal of repetitive headers.
- Hybrid semantic and keyword-based retrieval.
- Evidence relevance reranking.
- Dynamic retrieval budgets based on question complexity.
- Independent claim verification.
- Larger evaluation datasets and multiple human reviewers.
- Expansion of the academic research corpus.

### Conclusion

The experimental results suggest that agentic RAG can improve the completeness and overall quality of academic research responses, particularly for cross-study comparisons. However, these improvements introduce substantial computational overhead and do not necessarily improve automated claim support.

MaskingLens demonstrates the potential of adaptive retrieval as a research assistance tool while highlighting the importance of evidence quality, population-specific reasoning, and responsible acknowledgment of research limitations.

The system is intended to support academic researchers rather than replace independent literature review, clinical judgment, or scientific interpretation.