'''Old UI 
import streamlit as st

from config import (
    OPENAI_MODEL,
    EMBEDDING_MODEL,
    TOP_K,
    MAX_RETRIES
)

from retriever import get_collection
from evaluation import evaluate_baseline, evaluate_agent

# 1. Page configuration

st.set_page_config(
    page_title="MaskingLens",
    page_icon="🔎",
    layout="wide"
)


# 2. Research corpus information

@st.cache_data
def get_corpus_information():

    collection = get_collection()

    metadata = collection.get(
        include=["metadatas"]
    )["metadatas"]

    sources = sorted({
        item["source"]
        for item in metadata
    })

    return {
        "total_papers": len(sources),
        "total_chunks": collection.count(),
        "sources": sources
    }


corpus = get_corpus_information()


# 3. Sidebar configuration

with st.sidebar:

    st.header("Configuration")

    architecture = st.radio(
        "Research architecture",
        [
            "Baseline RAG",
            "Agentic RAG",
            "Compare Both"
        ],
        index=1
    )
    if architecture == "Baseline RAG":

        st.caption(
            "Fixed semantic retrieval followed by "
            "answer generation and claim verification."
        )

    elif architecture == "Agentic RAG":

        st.caption(
            "Adaptive retrieval with evidence assessment, "
            "query refinement, and claim verification."
        )

    else:

        st.caption(
            "Compare both architectures using the same "
            "research question and evaluation criteria."
        )
        st.divider()

        st.subheader("Research Corpus")

        st.metric(
            "Research documents",
            corpus["total_papers"]
        )

        st.metric(
            "Indexed chunks",
            corpus["total_chunks"]
        )

    with st.expander("Available research papers"):

        for source in corpus["sources"]:
            st.write(source)

    st.divider()

    st.subheader("Model Configuration")

    st.write("Language model:", OPENAI_MODEL)
    st.write("Embedding model:", EMBEDDING_MODEL)
    st.write("Retrieval top-K:", TOP_K)
    st.write("Maximum retries:", MAX_RETRIES)


# 4. Main application

st.title(" MaskingLens")

st.markdown(
    "### Agentic AI for Evidence-Based Research"
)

st.caption(
    "LITERATURE REVIEW  •  ADAPTIVE RETRIEVAL  "
    "•  EVIDENCE VERIFICATION"
)

st.markdown(
    """
    MaskingLens supports literature review and evidence-based
    research on ADHD masking and camouflaging, with a
    particular focus on women.

    The system retrieves research evidence, identifies missing
    information, and verifies generated factual claims.
    """
)

st.divider()

with st.expander("How MaskingLens Works"):

    st.markdown("""
    1. **Retrieve:** Identify relevant research passages.
    2. **Assess:** Determine whether evidence is sufficient
       (agentic mode).
    3. **Refine:** Conduct targeted searches when evidence
       is missing (agentic mode).
    4. **Generate:** Produce an evidence-grounded answer.
    5. **Verify:** Assess citations and factual claims.
    """)

    st.caption(
        "MaskingLens searches a curated local research "
        "corpus rather than the entire internet. "
        "Automated verification may make mistakes."
    )
# 5. Research question input

with st.form("research_form"):

    question = st.text_area(
        "Enter your research question",
        placeholder=(
            "What are the psychological consequences "
            "of masking among women with ADHD?"
        ),
        height=120
    )

    submitted = st.form_submit_button(
        "Analyze Research",
        type="primary"
    )


# 6. Research result display

def display_result(result):

    metrics = result["metrics"]
    verification = result["verification"]
    verification_metrics = verification["metrics"]
    citations = verification["citation_validation"]

    # Research answer

    st.subheader("Research Answer")

    st.markdown(result["answer"])

    # Evidence sufficiency

    if "sufficient" in result:

        if result["sufficient"]:
            st.success(
                "The agent assessed the evidence as sufficient."
            )

        else:
            st.warning(
                "The agent identified limitations "
                "in the available evidence."
            )

            if result.get("missing_information"):
                st.write(result["missing_information"])

    # Verification overview

    st.subheader("Research Quality Overview")

    col1, col2, col3, col4 = st.columns(4)

    support_rate = verification_metrics["claim_support_rate"]

    col1.metric(
        "Claim Support",
        f"{support_rate:.1%}"
        if support_rate is not None
        else "N/A"
    )

    col2.metric(
        "Retrieval Calls",
        metrics["retrieval_calls"]
    )

    col3.metric(
        "Unique Chunks",
        metrics["unique_chunks"]
    )

    col4.metric(
        "Invalid Citation IDs",
        len(citations["invalid_citations"])
    )

    st.caption(
        "Claim support is an automated assessment, "
        "not independently measured research accuracy."
    )

    # Retrieved evidence

    with st.expander("Retrieved Research Evidence"):

        for i, passage in enumerate(
            result["passages"],
            start=1
        ):

            st.markdown(
                f"**Evidence [{i}] — "
                f"{passage['source']}**"
            )

            st.caption(
                f"PDF page: {passage['page']} | "
                f"Retrieval distance: "
                f"{passage['distance']:.4f}"
            )

            st.write(passage["text"])

            st.divider()

    # Agent search history

    if result.get("search_history"):

        with st.expander("Adaptive Search History"):

            for i, search in enumerate(
                result["search_history"],
                start=1
            ):

                st.markdown(f"**Search {i}**")

                st.write("Query:", search["query"])

                st.write(
                    "Target source:",
                    search["source"] or "All papers"
                )

                st.write(
                    "Retrieved chunks:",
                    search["chunks_retrieved"]
                )

                st.write(
                    "New unique chunks:",
                    search["new_chunks"]
                )

                st.divider()

    # Claim verification

    with st.expander("Claim Verification"):

        st.write(
            verification["overall_assessment"]
        )

        for claim in verification["claims"]:

            status = claim["status"]

            if status == "supported":
                st.success("Supported")

            elif status == "partially_supported":
                st.warning("Partially Supported")

            elif status == "unsupported":
                st.error("Unsupported")

            elif status == "contradicted":
                st.error("Contradicted")

            else:
                st.info(status)

            st.write(claim["claim"])

            st.caption(claim["explanation"])

            st.write(
                "Evidence IDs:",
                claim.get("citations", [])
            )

            st.divider()

    # Computational performance

    with st.expander("Computational Performance"):

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Response Time",
            f"{metrics['total_time']:.2f} s"
        )

        col2.metric(
            "Total LLM Tokens",
            f"{metrics['total_tokens']:,}"
        )

        st.write(
            "Pipeline tokens:",
            metrics["pipeline_tokens"]
        )

        st.write(
            "Verification tokens:",
            metrics["verification_tokens"]
        )

        st.write(
            "Verification time:",
            metrics["verification_time"],
            "seconds"
        )

        st.write(
            "Total LLM calls:",
            metrics["total_llm_calls"]
        )

# Architecture comparison dashboard

def display_comparison(results):

    baseline = results["Baseline RAG"]
    agentic = results["Agentic RAG"]

    b = baseline["metrics"]
    a = agentic["metrics"]

    st.header("Architecture Comparison")

    st.caption(
        "Both architectures evaluated the same research "
        "question using the same research corpus."
    )

    def format_support(value):
        return (
            f"{value:.1%}"
            if value is not None
            else "N/A"
        )

    # Comparison table

    comparison = {
        "Metric": [
            "Claim Support Rate",
            "Retrieval Calls",
            "Unique Chunks",
            "Total LLM Calls",
            "Pipeline Tokens",
            "Verification Tokens",
            "Total Tokens",
            "Response Time (seconds)",
            "Invalid Citation IDs"
        ],

        "Baseline RAG": [
            format_support(b["claim_support_rate"]),
            str(b["retrieval_calls"]),
            str(b["unique_chunks"]),
            str(b["total_llm_calls"]),
            str(b["pipeline_tokens"]),
            str(b["verification_tokens"]),
            str(b["total_tokens"]),
            f"{b['total_time']:.2f}",
            str(len(
                baseline["verification"]
                ["citation_validation"]
                ["invalid_citations"]
            ))
        ],

        "Agentic RAG": [
            format_support(a["claim_support_rate"]),
            str(a["retrieval_calls"]),
            str(a["unique_chunks"]),
            str(a["total_llm_calls"]),
            str(a["pipeline_tokens"]),
            str(a["verification_tokens"]),
            str(a["total_tokens"]),
            f"{a['total_time']:.2f}",
            str(len(
                agentic["verification"]
                ["citation_validation"]
                ["invalid_citations"]
            ))
        ]
    }

    st.table(comparison)

    # Computational cost comparison

    st.subheader("Computational Trade-offs")

    col1, col2, col3 = st.columns(3)

    token_ratio = (
        a["total_tokens"] / b["total_tokens"]
        if b["total_tokens"] > 0
        else None
    )

    time_ratio = (
        a["total_time"] / b["total_time"]
        if b["total_time"] > 0
        else None
    )

    col1.metric(
        "Agentic Token Ratio",
        f"{token_ratio:.2f}x"
        if token_ratio is not None
        else "N/A"
    )

    col2.metric(
        "Agentic Latency Ratio",
        f"{time_ratio:.2f}x"
        if time_ratio is not None
        else "N/A"
    )

    col3.metric(
        "Additional Unique Chunks",
        a["unique_chunks"] - b["unique_chunks"]
    )

    # Performance charts

    import pandas as pd

    chart1, chart2 = st.columns(2)

    with chart1:

        st.markdown("**LLM Token Consumption**")

        token_data = pd.DataFrame({
            "Architecture": [
                "Baseline",
                "Agentic"
            ],
            "Pipeline": [
                b["pipeline_tokens"],
                a["pipeline_tokens"]
            ],
            "Verification": [
                b["verification_tokens"],
                a["verification_tokens"]
            ]
        }).set_index("Architecture")

        st.bar_chart(token_data)

    with chart2:

        st.markdown("**Response Time (seconds)**")

        time_data = pd.DataFrame({
            "Architecture": [
                "Baseline",
                "Agentic"
            ],
            "Seconds": [
                b["total_time"],
                a["total_time"]
            ]
        }).set_index("Architecture")

        st.bar_chart(time_data)

    st.info(
        "Higher claim support does not necessarily "
        "indicate a more complete research answer. "
        "Additional retrieval may improve evidence "
        "coverage while increasing computational costs."
    )

    # Side-by-side research answers

    st.subheader("Research Answer Comparison")

    left, right = st.columns(2)

    with left:

        st.markdown("### Baseline RAG")

        st.markdown(baseline["answer"])

    with right:

        st.markdown("### Agentic RAG")

        st.markdown(agentic["answer"])

    st.caption(
        "Evidence IDs are specific to each architecture's "
        "retrieved passages."
    )

# 6.1 Initialize session state

if "research_results" not in st.session_state:

    st.session_state["research_results"] = {}

if "submitted_question" not in st.session_state:

    st.session_state["submitted_question"] = ""


# 6.2 Execute research pipeline

if submitted:

    if not question.strip():

        st.warning(
            "Please enter a research question."
        )

    else:

        st.session_state["research_results"] = {}

        st.session_state["submitted_question"] = (
            question.strip()
        )

        if architecture == "Baseline RAG":

            selected_architectures = [
                ("Baseline RAG", evaluate_baseline)
            ]

        elif architecture == "Agentic RAG":

            selected_architectures = [
                ("Agentic RAG", evaluate_agent)
            ]

        else:

            selected_architectures = [
                ("Baseline RAG", evaluate_baseline),
                ("Agentic RAG", evaluate_agent)
            ]

        for name, research_function in selected_architectures:

            with st.spinner(f"Running {name}..."):

                try:

                    result = research_function(
                        question.strip()
                    )

                    st.session_state[
                        "research_results"
                    ][name] = result

                except Exception as error:

                    st.error(
                        f"{name} failed: {error}"
                    )


    # 6.3 Display saved research results

    
# 6.3 Display saved research results

results = st.session_state["research_results"]

if results:

    st.divider()

    st.caption(
        "Analyzed question: "
        + st.session_state["submitted_question"]
    )

    # Display comparison if both architectures completed

    if (
        "Baseline RAG" in results
        and "Agentic RAG" in results
    ):

        display_comparison(results)

        st.divider()

        st.header("Detailed Research Analysis")

        baseline_tab, agentic_tab = st.tabs([
            "Baseline RAG Details",
            "Agentic RAG Details"
        ])

        with baseline_tab:

            display_result(
                results["Baseline RAG"]
            )

        with agentic_tab:

            display_result(
                results["Agentic RAG"]
            )

    else:

        for name, result in results.items():

            st.header(name)

            display_result(result)

            st.divider()

# 7. Responsible AI notice

st.divider()

st.caption(
    "MaskingLens is a research support tool, not a "
    "clinical diagnostic system. Generated findings "
    "should be reviewed against original research papers."
)

'''

