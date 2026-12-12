# MaskingLens: An Agentic RAG Research Assistant

**Adaptive retrieval, evidence verification, and population-specific reasoning for academic research.**

## Project Overview

MaskingLens is an AI-powered research assistant designed to investigate ADHD masking behaviors among women through academic literature.

The system addresses challenges researchers encounter when identifying gender-specific findings, comparing research outcomes across publications, interpreting statistical evidence, and recognizing potential gaps in existing literature.

MaskingLens implements and evaluates two retrieval-augmented generation architectures:

- **Baseline RAG:** Traditional semantic retrieval with a fixed evidence retrieval budget.
- **Agentic RAG:** Adaptive retrieval with evidence sufficiency assessment, iterative query refinement, source-specific retrieval, and conditional stopping.

Both architectures generate evidence-grounded responses with traceable citations and are evaluated using automated claim verification and human answer scoring.

**Project status:** Version 1.0 — Implementation and comparative experimental evaluation complete.

---

## Key Experimental Findings

A comparative evaluation was conducted using 20 research questions across five categories, resulting in 40 experimental runs.

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Human-evaluated answer quality | 76% | **81%** |
| Cross-study comparison quality | 72.5% | **92.5%** |
| Mean automated claim support | **98.06%** | 93.74% |
| Average unique evidence chunks | 5.0 | **10.5** |
| Average retrieval calls | 1.0 | 3.1 |
| Average response time | **7.83 s** | 17.51 s |
| Average LLM tokens per response | **3,833** | 15,145 |
| Invalid citation IDs | 0 | 0 |
| Successful experimental runs | 20/20 | 20/20 |

### Key Takeaways

- **20-percentage-point improvement** in cross-study comparison quality.
- **110% increase** in unique retrieved evidence chunks.
- **5-percentage-point improvement** in overall human-evaluated answer quality.
- Agentic RAG matched or exceeded baseline answer quality on 19 of 20 questions.
- Adaptive retrieval required approximately 3.95 times as many LLM tokens and 2.24 times the response time.

These results suggest that agentic RAG can improve complex research synthesis while introducing substantial computational overhead.

The findings are descriptive and do not establish statistical significance.

---

## Research Motivation

Academic research on ADHD masking among women presents several challenges:

- Gender-specific findings may be distributed across multiple publications.
- Research populations differ in diagnostic criteria, demographic composition, and methodology.
- Findings from autism research may not directly generalize to individuals with ADHD.
- Relevant statistical information may be difficult to locate within lengthy academic publications.
- Traditional literature review requires considerable time and manual effort.

MaskingLens was developed to investigate whether adaptive AI retrieval systems can assist researchers in navigating these challenges while maintaining transparency and evidence grounding.

### Research Question

Does an agentic retrieval-augmented generation architecture improve the completeness and evidence coverage of academic research answers compared with traditional RAG in the context of ADHD masking research?

### Research Objectives

- Retrieve relevant evidence from academic publications.
- Identify gender-specific research findings and statistics.
- Compare findings across multiple studies.
- Distinguish research populations and methodological differences.
- Identify potential contradictions and evidence gaps within the available corpus.
- Generate responses with traceable research citations.
- Evaluate answer quality, evidence grounding, and computational efficiency.

---

## Application Features

### Traditional RAG

- Semantic similarity retrieval using ChromaDB.
- Fixed top-k evidence retrieval.
- Evidence-grounded response generation.
- Source-level and page-level citations.

### Agentic RAG

- Evidence sufficiency assessment.
- Adaptive query reformulation.
- Source-specific research retrieval.
- Iterative evidence collection.
- Evidence deduplication.
- Conditional workflow routing.
- Configurable retrieval limits and early stopping.
- Transparent search history.

### Evidence Verification

- Citation ID extraction and validation.
- LLM-based factual claim verification.
- Numerical accuracy assessment.
- Research population and methodology assessment.
- Identification of unsupported and partially supported claims.

### Interactive Research Interface

The Streamlit application provides:

- Baseline RAG mode.
- Agentic RAG mode.
- Side-by-side architecture comparison.
- Expandable research evidence and source metadata.
- Adaptive retrieval history.
- Individual claim verification results.
- Computational performance metrics.
- Research corpus and model configuration overview.
- Session-based result persistence.

---

## System Architecture

MaskingLens consists of four primary components: document ingestion, semantic retrieval, response generation, and evidence verification.

### Document Ingestion Pipeline

```mermaid
flowchart TD
    A[Academic Research PDFs] --> B[PyMuPDF Text Extraction]
    B --> C[Overlapping Text Chunks]
    C --> D[Source and Page Metadata]
    D --> E[OpenAI Embedding Generation]
    E --> F[ChromaDB Vector Database]
    F --> G[Semantic Retrieval]
```

The ingestion pipeline extracts academic text at the page level, divides documents into overlapping chunks, generates embeddings, and stores the resulting vectors and metadata in a persistent ChromaDB database.

Unique chunk identifiers allow previously indexed content to be skipped during subsequent ingestion runs.

### Baseline RAG Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Query Embedding]
    B --> C[Semantic Retrieval: Top 5]
    C --> D[Evidence Context]
    D --> E[LLM Response Generation]
    E --> F[Research Answer]
    F --> G[Evidence Verification]
    G --> H[Evaluated Response]
```

Baseline RAG performs one retrieval operation and generates an answer using the retrieved evidence.

Evidence verification is applied during comparative evaluation and through the research application.

### Agentic RAG Architecture

```mermaid
flowchart TD
    A[Research Question] --> B[Retrieve Evidence]
    B --> C[Accumulate and Deduplicate Evidence]
    C --> D[Assess Evidence Sufficiency]
    D --> E{Additional Retrieval Needed and Allowed?}
    E -->|Yes| F[Refine Query and Select Source]
    F --> B
    E -->|No| G[Generate Research Answer]
    G --> H[Validate Citations]
    H --> I[Verify Factual Claims]
    I --> J[Final Response and Verification Results]
```

The agentic workflow is implemented using LangGraph.

Unlike baseline RAG, the agent evaluates whether retrieved evidence sufficiently addresses the research question before deciding whether additional retrieval is necessary.

The workflow terminates when:

- Sufficient evidence has been retrieved.
- The maximum retrieval retry limit has been reached.
- Additional retrieval is unlikely to provide useful information.
- Repeated retrieval operations fail to produce new evidence.
- A proposed query duplicates a previous retrieval operation.

The verifier assesses the generated response but does not automatically rewrite or correct unsupported claims.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| OpenAI API | Language generation and text embeddings |
| PyMuPDF | Academic PDF text extraction |
| ChromaDB | Persistent vector database and semantic retrieval |
| LangChain | Recursive text splitting |
| LangGraph | Stateful agentic workflow orchestration |
| Streamlit | Interactive research application |
| Pandas | Experimental data analysis and comparison |
| Matplotlib | Experimental visualizations |
| Git and GitHub | Version control |

---

## Research Corpus

The research corpus contains academic publications related to ADHD, masking, autistic camouflaging, impression management, gender differences, diagnostic disparities, stigma, and psychological well-being.

Development began with three academic publications before expanding to a broader research corpus.

| Corpus Metric | Initial Corpus | Final Corpus |
|---|---:|---:|
| Research documents | 3 | 20 |
| Pages processed | 34 | 266 |
| Indexed text chunks | 317 | 2,803 |

### Core Research Publications

The initial development corpus included:

- Ai et al. — Impression management, neurodevelopmental traits, and psychological outcomes.
- Wicherkiewicz et al. — Social camouflaging and psychological well-being among women with ADHD.
- Wurth et al. — Masking across social contexts among young adults with ADHD, autism, or both.

The expanded corpus incorporates additional research on diagnostic disparities, gender differences, stigma, and related neurodevelopmental experiences.

The corpus is fixed during formal experimental evaluation. MaskingLens does not perform live literature searches or retrieve publications from external academic databases.

Research PDFs are not distributed with the repository due to potential copyright and redistribution restrictions.

### Model and Retrieval Configuration

| Parameter | Value |
|---|---|
| Language model | `gpt-6-luna` |
| Embedding model | `text-embedding-3-small` |
| Embedding dimensions | 1,536 |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Embedding batch size | 50 |
| Initial retrieval top-k | 5 |
| Maximum additional retrieval attempts | 3 |
| Maximum total agentic retrieval operations | 4 |
| Vector database | ChromaDB |
| Distance metric | Squared Euclidean distance (L2) |

---

## Project Structure

```text
maskinglens/
├── adhd-agent/
│   └── papers/                    # Local research PDFs
├── vector_db/                     # Local persistent vector database
├── evaluation/
│   ├── formal/
│   │   ├── reference_answers.md
│   │   └── manual_scores.csv
│   ├── preliminary/
│   ├── results/
│   ├── figures/
│   │   ├── 01_answer_quality.png
│   │   ├── 02_category_quality.png
│   │   ├── 03_grounding_vs_quality.png
│   │   ├── 04_retrieval_coverage.png
│   │   ├── 05a_tokens.png
│   │   └── 05b_latency.png
│   └── plot_results.py
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── config.py
├── test_api.py
├── ingest.py
├── retriever.py
├── baseline.py
├── agent.py
├── verifier.py
├── test_verifier.py
├── evaluation.py
├── app.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

### Core Modules

| Module | Responsibility |
|---|---|
| `config.py` | Centralized model and retrieval configuration |
| `test_api.py` | Language model and embedding API connectivity testing |
| `ingest.py` | PDF extraction, chunking, embedding, and storage |
| `retriever.py` | Semantic retrieval and source-specific filtering |
| `baseline.py` | Traditional RAG response generation |
| `agent.py` | Adaptive LangGraph retrieval workflow |
| `verifier.py` | Citation validation and factual claim verification |
| `test_verifier.py` | Functional testing of evidence verification |
| `evaluation.py` | Comparative experimental execution and logging |
| `app.py` | Interactive Streamlit research application |
| `evaluation/plot_results.py` | Experimental figure generation |

Local research documents, vector databases, virtual environments, API credentials, and detailed evidence-containing experimental logs are excluded from the current tracked project files.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Kloepetr/maskinglens.git
cd maskinglens
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv-mask
source .venv-mask/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `requirements-lock.txt` file records installed dependency versions for improved reproducibility.

### 4. Configure Environment Variables

Create a local environment configuration file:

```bash
cp .env.example .env
```

Add the required API credentials and model configuration:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-6-luna
EMBEDDING_MODEL=text-embedding-3-small
```

An OpenAI API account with available credits and access to the configured models is required.

Never commit API credentials to version control.

### 5. Verify API Connectivity

```bash
python test_api.py
```

This test verifies connectivity to the configured language model and embedding model.

### 6. Prepare the Research Corpus

Create the research document directory if necessary:

```bash
mkdir -p adhd-agent/papers
```

Place authorized academic research PDFs inside:

```text
adhd-agent/papers/
```

### 7. Run Document Ingestion

```bash
python ingest.py
```

The persistent ChromaDB database will be generated locally in the `vector_db/` directory.

---

## Running the Application

Activate the project environment:

```bash
source .venv-mask/bin/activate
```

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the application in a web browser:

```text
http://localhost:8501
```

### Example Research Questions

- What are the psychological consequences of masking among women with ADHD?
- Why are females with ADHD frequently underdiagnosed?
- Compare the findings of Wicherkiewicz et al. and Wurth et al. regarding ADHD masking.
- What evidence links social stigma to masking among women with ADHD?
- Does the available literature establish masking prevalence specifically among women with ADHD?

The application allows researchers to select an architecture, submit a research question, inspect retrieved evidence, and compare computational performance.

---

## Reproducing the Evaluation

The comparative evaluation pipeline executes the same research questions against both RAG architectures.

### Run the Evaluation

```bash
python evaluation.py
```

The evaluation generates timestamped experimental outputs in:

```text
evaluation/results/
```

### Experimental Outputs

- `*_summary.csv`: Structured performance metrics for each experimental run.
- `*_details.json`: Generated answers, retrieved evidence, search histories, verification results, and computational metrics.

Detailed JSON outputs remain local because they may contain excerpts from copyrighted academic publications.

### Human Evaluation

Reference answers and human evaluation scores are maintained in:

```text
evaluation/formal/reference_answers.md
evaluation/formal/manual_scores.csv
```

The plotting script is located at:

```text
evaluation/plot_results.py
```

It uses experimental results and human evaluation scores to generate the comparative research figures.

Exact experimental reproduction requires access to the same research documents, model configuration, evaluation questions, and compatible dependency versions.

Language model responses may vary across repeated executions. Running ingestion and evaluation also incurs API usage costs.

---

## Experimental Methodology

### Experimental Design

The formal evaluation investigates whether adaptive retrieval improves research answer quality relative to traditional RAG.

Both architectures were evaluated using:

- The same 20-document research corpus.
- The same language and embedding models.
- The same initial retrieval configuration.
- The same 20 research questions.
- The same automated evidence verification methodology.

Each research question was evaluated once per architecture, resulting in 40 experimental runs.

### Evaluation Categories

| Category | Questions | Purpose |
|---|---:|---|
| Factual retrieval | 4 | Retrieve specific numerical or factual information |
| Research synthesis | 4 | Integrate research findings into coherent explanations |
| Cross-study comparison | 4 | Compare findings and methodologies across publications |
| Population reasoning | 4 | Distinguish research populations and avoid inappropriate generalizations |
| Insufficient evidence | 4 | Evaluate responsible acknowledgment of missing information |
| **Total** | **20** | |

### Research Hypotheses

- **H1:** Agentic RAG retrieves more relevant research evidence.
- **H2:** Agentic RAG improves cross-study comparison completeness.
- **H3:** Both architectures maintain strong evidence grounding.
- **H4:** Agentic RAG introduces additional computational overhead.
- **H5:** Adaptive retrieval provides greater benefits for complex research questions than simple factual questions.

### Automated Evidence Verification

Generated responses are decomposed into factual claims and evaluated against retrieved research passages.

Each claim receives one of four classifications:

| Classification | Description |
|---|---|
| Supported | Retrieved evidence directly supports the claim |
| Partially supported | Evidence supports only part of the claim |
| Unsupported | Retrieved evidence does not adequately establish the claim |
| Contradicted | Retrieved evidence conflicts with the claim |

The claim support rate is calculated as:

```text
Claim Support Rate = Fully Supported Claims / Total Evaluated Claims
```

Citation validation separately checks whether referenced evidence identifiers exist within the retrieved context.

Valid citation identifiers do not independently establish that the cited evidence supports the associated claim.

### Human Evaluation Rubric

Generated answers were evaluated using a 10-point rubric.

| Criterion | Maximum Score |
|---|---:|
| Correctness | 3 |
| Completeness | 3 |
| Population and methodological precision | 2 |
| Acknowledgment of evidence limitations | 2 |
| **Total** | **10** |

Human evaluation complements automated verification by assessing whether responses actually address the research question, rather than exclusively measuring whether generated claims are supported.

The evaluation was conducted by a single reviewer with visible architecture labels.

---

## Experimental Results

### 1. Overall Answer Quality

![Overall answer quality](evaluation/figures/01_answer_quality.png)

Agentic RAG achieved an overall human-evaluated answer quality score of 81%, compared with 76% for baseline RAG.

This represents a five-percentage-point improvement in the evaluated question set.

### 2. Performance by Question Category

![Category performance](evaluation/figures/02_category_quality.png)

| Question Category | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Factual retrieval | 25% | 25% |
| Research synthesis | 97.5% | 97.5% |
| Cross-study comparison | 72.5% | 92.5% |
| Population reasoning | 95% | 100% |
| Insufficient evidence | 90% | 90% |

The largest observed improvement occurred in cross-study comparison, where agentic RAG increased answer quality by 20 percentage points.

Adaptive retrieval provided additional opportunities to locate evidence from multiple publications and generate more comprehensive comparisons.

However, factual retrieval performance remained limited in both architectures.

### 3. Automated Verification versus Human Evaluation

![Grounding versus answer quality](evaluation/figures/03_grounding_vs_quality.png)

| Metric | Baseline RAG | Agentic RAG |
|---|---:|---:|
| Mean automated claim support | 98.06% | 93.74% |
| Human-evaluated answer quality | 76% | 81% |

Baseline RAG achieved a higher mean automated claim support rate, while agentic RAG achieved higher human-evaluated answer quality.

This demonstrates that evidence grounding and answer completeness measure different characteristics.

A response may accurately acknowledge insufficient retrieved evidence and receive a high claim support score while failing to answer an otherwise answerable research question.

Conversely, a more comprehensive response may introduce additional claims that require more extensive verification.

### 4. Evidence Retrieval Coverage

![Retrieval coverage](evaluation/figures/04_retrieval_coverage.png)

Agentic RAG retrieved an average of 10.5 unique evidence chunks per research question, compared with 5.0 for baseline RAG.

This represents a 110% increase in retrieved evidence volume.

The greatest increase in retrieval volume occurred during cross-study comparisons.

However, increased evidence volume does not independently establish increased evidence relevance or retrieval accuracy.

### 5. Computational Efficiency

![Token consumption](evaluation/figures/05a_tokens.png)

Agentic RAG consumed approximately 3.95 times as many LLM tokens as baseline RAG.

Additional token consumption resulted from iterative evidence assessment, query refinement, expanded evidence context, and verification.

![Response latency](evaluation/figures/05b_latency.png)

Average response latency increased from 7.83 seconds for baseline RAG to 17.51 seconds for agentic RAG.

These results demonstrate the computational trade-off associated with adaptive retrieval.

Recorded token consumption includes language model verification but excludes embedding tokens.

---

## Error Analysis

### Retrieval Failures in Factual Questions

Both architectures experienced difficulty retrieving specific numerical information from the Wurth et al. publication.

For example:

**Research question:** What was the total sample size in the Wurth et al. study?

**Reference answer:** 1,056 participants.

Both architectures reported insufficient retrieved evidence rather than providing the correct sample size.

Although both responses received a 100% automated claim support score, neither successfully answered the research question.

This demonstrates why automated grounding metrics should not be interpreted as standalone measures of research task accuracy.

### Repetitive PDF Headers

The document ingestion pipeline occasionally generated non-substantive text chunks containing article headers, author names, or publication identifiers.

For example:

```text
Wurth et al.     10.3389/fpsyt.2025.1668780
```

When research questions referenced specific authors, semantic retrieval sometimes prioritized these chunks instead of substantive research findings.

Additional query refinement did not consistently resolve this issue.

This suggests that adaptive retrieval cannot fully compensate for weaknesses in document preprocessing and evidence ranking.

### Population-Specific Reasoning

The evaluation also identified the importance of distinguishing:

- Women diagnosed with ADHD.
- Mixed-gender ADHD populations.
- Autistic populations.
- Participants with co-occurring ADHD and autism.
- General population samples reporting neurodevelopmental traits.

A demographic statistic describing the proportion of female participants in a study should not be interpreted as a prevalence estimate for ADHD masking among women.

MaskingLens incorporates population-specific reasoning into evidence assessment and response verification to reduce these inappropriate generalizations.

---

## Discussion

The experimental results suggest that adaptive retrieval is particularly useful for research questions requiring evidence integration across multiple publications.

The observed improvement in cross-study comparison quality supports the potential application of agentic RAG in academic literature review and research synthesis.

However, agentic RAG did not consistently outperform traditional RAG across all evaluation categories.

Both architectures struggled with factual retrieval when the underlying semantic retrieval pipeline prioritized non-substantive document chunks.

The agentic architecture also introduced substantial computational overhead and achieved a lower automated claim support rate.

These findings indicate that increasing retrieval operations alone is insufficient to guarantee better research answers.

Future research should investigate how evidence relevance, document preprocessing, and dynamic retrieval budgets can improve the balance between answer quality and computational efficiency.

### Hypothesis Evaluation

| Hypothesis | Observed Outcome |
|---|---|
| H1: Increased relevant evidence retrieval | Greater retrieval volume observed; relevance not independently established |
| H2: Improved cross-study comparison | Supported descriptively by human evaluation |
| H3: Strong evidence grounding | Both architectures achieved high automated claim support |
| H4: Increased computational overhead | Supported by token consumption and latency |
| H5: Greater benefits for complex questions | Preliminary descriptive support |

---

## Limitations

### Research Corpus

- The evaluation corpus contains only 20 academic publications.
- Findings are limited to the available research corpus.
- Some reference answers remain provisional pending full corpus validation.
- The system does not perform live literature searches.

### Document Processing

- PDF extraction may introduce incorrect reading order, merged words, and formatting artifacts.
- Repetitive headers and footers may reduce retrieval relevance.
- Statistical tables may require specialized preprocessing.
- The ingestion pipeline does not automatically remove outdated chunks when source documents are modified or deleted.

### Evaluation Methodology

- Some evaluation questions overlap with questions used during development.
- Each research question was evaluated once per architecture.
- Human evaluation was conducted by a single reviewer without blinded architecture labels.
- Automated verification uses the same language model rather than an independent evaluator.
- Automated claim support does not independently establish factual accuracy or answer completeness.
- Retrieval volume does not directly measure evidence relevance.
- Human scoring decisions for unsuccessful factual retrieval may affect aggregate scores.
- The reported improvements are descriptive and do not establish statistical significance.

### Computational Limitations

- Adaptive retrieval introduces additional API usage and latency.
- Recorded token consumption excludes embedding tokens.
- Baseline and agentic latency measurements have slightly different timing boundaries.
- Model availability and language model behavior may change over time.

---

## Future Development

Future iterations of MaskingLens will investigate:

### Improved Document Processing

- Repetitive header and footer removal.
- Multi-column PDF extraction improvements.
- Table-aware document parsing.
- Section-aware chunking.
- Filtering of non-substantive evidence chunks.

### Advanced Retrieval

- Hybrid semantic and keyword retrieval.
- Evidence relevance reranking.
- Metadata-aware retrieval.
- Dynamic retrieval budgets based on question complexity.
- Improved evidence coverage assessment.

### Research Intelligence

- Structured extraction of study characteristics.
- More comprehensive gender-specific evidence extraction.
- Cross-study contradiction detection.
- Identification of methodological differences.
- Research gap analysis.

### Evaluation Improvements

- Larger and independently constructed evaluation datasets.
- Held-out research questions.
- Multiple human reviewers.
- Blinded answer evaluation.
- Inter-rater agreement analysis.
- Independent claim verification.
- Repeated experimental trials.

### Research Applications

The architecture may be extended to additional academic research domains where researchers need to compare evidence, distinguish population-specific findings, and navigate complex scientific literature.

---

## Responsible AI and Ethical Considerations

MaskingLens is intended to support academic research rather than replace independent scientific interpretation, clinical judgment, or professional medical advice.

Generated responses should be verified against original academic publications, particularly when interpreting numerical findings, population characteristics, and clinical implications.

The system is designed to:

- Generate evidence-grounded research responses.
- Provide traceable source and page citations.
- Distinguish findings across research populations.
- Avoid presenting correlations as established causal relationships.
- Acknowledge insufficient retrieved evidence.
- Avoid unsupported clinical recommendations.
- Maintain transparency regarding retrieved evidence and verification results.

Missing evidence within the available corpus should not be interpreted as proof that a finding does not exist in the broader academic literature.

API credentials, research documents with redistribution restrictions, local vector databases, and detailed evidence-containing logs are excluded from the current tracked project files.

---

## Conclusion

MaskingLens demonstrates the potential of agentic retrieval-augmented generation as an academic research assistance tool.

Through a comparative evaluation of 40 experimental runs, the agentic architecture achieved higher human-evaluated answer quality and substantially improved cross-study comparison performance while retrieving a broader range of evidence chunks.

However, these improvements introduced additional computational costs and did not translate into higher automated claim support.

The findings highlight the importance of balancing adaptive retrieval, evidence quality, answer completeness, computational efficiency, and responsible scientific interpretation.

Rather than replacing traditional literature review, MaskingLens aims to support researchers in navigating academic evidence more efficiently while preserving transparency and methodological awareness.

---

**MaskingLens | AI Engineering Research Project**

Built to explore the intersection of artificial intelligence, academic research, and neurodevelopmental healthcare.