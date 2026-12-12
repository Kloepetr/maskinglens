from pathlib import Path
import streamlit as st
from config import OPENAI_MODEL, EMBEDDING_MODEL, TOP_K, MAX_RETRIES
from retriever import get_collection
from evaluation import evaluate_baseline, evaluate_agent

st.set_page_config(page_title="MaskingLens | Research workspace", layout="wide")
st.markdown('''<style>
.block-container {max-width: 1120px; padding-top: 3rem; padding-bottom: 3rem;}
h1,h2,h3 {font-family: Georgia, 'Times New Roman', serif !important; font-weight: 400 !important; letter-spacing: -.025em;}
[data-testid="stSidebar"] {border-right: 1px solid #D9DED5;}
[data-testid="stForm"] {background: #FFFFFF; border: 1px solid #D9DED5; border-radius: 12px; padding: 1.2rem;}
[data-testid="stExpander"] {border-color: #D9DED5;}
[data-testid="stMetricValue"] {font-family: Georgia, serif; font-size: 1.8rem;}
.kicker {font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; color: #536B59; font-weight: 600;}
.hero {padding: 1.5rem 0 1rem;}
.hero h1 {font-size: clamp(2.5rem, 5vw, 4rem); margin: .4rem 0;}
.hero p {max-width: 680px; color: #58675D; font-size: 1.08rem; line-height: 1.7;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def get_corpus_information():
    collection = get_collection()
    metadata = collection.get(include=["metadatas"])["metadatas"]
    return {"sources": sorted({item["source"] for item in metadata}), "total_chunks": collection.count()}

@st.cache_data
def corpus_info():
    return get_corpus_information()

try:
    corpus = corpus_info()
except Exception as exc:
    st.error(f"Unable to load the research corpus: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("## MaskingLens")
    st.caption("Understanding the unseen")
    st.divider()
    page = st.radio("Workspace", ["Research", "Library", "Evaluation"], label_visibility="collapsed")
    st.divider()
    st.caption("CURATED RESEARCH CORPUS")
    st.write(f"**{len(corpus['sources'])}** publications")
    st.write(f"**{corpus['total_chunks']:,}** indexed passages")
    with st.expander("Technical configuration"):
        st.write("Language model:", OPENAI_MODEL)
        st.write("Embedding model:", EMBEDDING_MODEL)
        st.write("Top-k:", TOP_K)
        st.write("Maximum retries:", MAX_RETRIES)
    st.caption("Academic research support · Not a clinical tool")

def support(value):
    return f"{value:.1%}" if value is not None else "N/A"

def display_result(result):
    m = result["metrics"]
    v = result["verification"]
    tabs = st.tabs(["Answer", "Evidence", "Verification", "Methods & cost"])
    with tabs[0]:
        st.markdown(result["answer"])
        if "sufficient" in result:
            st.caption("Agent assessment: " + ("Evidence sufficient" if result["sufficient"] else "Evidence limitations identified"))
            if not result["sufficient"] and result.get("missing_information"):
                st.write(result["missing_information"])
    with tabs[1]:
        st.caption("Evidence numbers correspond to citations in this answer.")
        for i, p in enumerate(result["passages"], 1):
            with st.expander(f"[{i}] {p['source']} · PDF page {p['page']}"):
                st.write(p["text"])
                st.caption(f"Retrieval distance: {p['distance']:.4f}")
    with tabs[2]:
        st.metric("Automated claim support", support(v["metrics"]["claim_support_rate"]))
        st.caption("Model-based assessment, not independently measured accuracy.")
        st.write(v["overall_assessment"])
        st.write("Invalid citation IDs:", v["citation_validation"]["invalid_citations"])
        for claim in v["claims"]:
            with st.expander(claim["status"].replace("_", " ").title() + " · " + claim["claim"]):
                st.write(claim["explanation"])
                st.write("Evidence IDs:", claim.get("citations", []))
    with tabs[3]:
        st.table({"Measure": ["Retrieval calls", "Unique passages", "LLM calls", "Pipeline tokens", "Verification tokens", "Total LLM tokens", "Response time", "Verification time"], "Value": [str(m[k]) for k in ["retrieval_calls", "unique_chunks", "total_llm_calls", "pipeline_tokens", "verification_tokens", "total_tokens", "total_time", "verification_time"]]})
        st.caption("Times in seconds; token counts exclude embeddings.")
        for i, search in enumerate(result.get("search_history", []), 1):
            with st.expander(f"Search {i} · {search['source'] or 'All papers'}"):
                st.write(search["query"])
                st.write("Retrieved:", search["chunks_retrieved"], "New:", search["new_chunks"])

if page == "Research":
    st.markdown('''<div class="hero"><div class="kicker">Literature workspace / ADHD &amp; masking</div><h1>Understanding the unseen.</h1><p>Explore the psychology of masking, camouflaging and lived experience through a curated collection of academic literature.</p></div>''', unsafe_allow_html=True)
    with st.form("research_form"):
        question = st.text_area("Research question", placeholder="What are the psychological consequences of masking among women with ADHD?", height=100)
        architecture = st.radio("Retrieval method", ["Agentic RAG", "Baseline RAG", "Compare Both"], horizontal=True)
        submitted = st.form_submit_button("Explore literature", type="primary")
    st.caption("Searches the local research corpus, not the open web. Adaptive retrieval may require additional time and API usage.")
    if submitted:
        if not question.strip():
            st.warning("Enter a research question.")
        else:
            st.session_state["research_results"] = {}
            st.session_state["submitted_question"] = question.strip()
            methods = {"Baseline RAG": evaluate_baseline, "Agentic RAG": evaluate_agent}
            selected = list(methods) if architecture == "Compare Both" else [architecture]
            for name in selected:
                with st.spinner(f"Reviewing literature · {name}"):
                    try:
                        st.session_state["research_results"][name] = methods[name](question.strip())
                    except Exception as exc:
                        st.error(f"{name} failed: {exc}")
    results = st.session_state.get("research_results", {})
    if results:
        st.divider()
        st.markdown("<div class='kicker'>Research findings</div>", unsafe_allow_html=True)
        st.subheader(st.session_state["submitted_question"])
        if len(results) == 2:
            b, a = [results[n]["metrics"] for n in ["Baseline RAG", "Agentic RAG"]]
            with st.expander("Compare retrieval and computational performance"):
                keys = ["claim_support_rate", "retrieval_calls", "unique_chunks", "total_llm_calls", "pipeline_tokens", "verification_tokens", "total_tokens", "total_time"]
                st.table({"Measure": keys, "Baseline": [support(b[k]) if k == keys[0] else str(b[k]) for k in keys], "Agentic": [support(a[k]) if k == keys[0] else str(a[k]) for k in keys]})
                st.caption("Claim support is not answer completeness. Evidence IDs are local to each answer.")
            for col, name in zip(st.columns(2), ["Baseline RAG", "Agentic RAG"]):
                with col:
                    st.markdown(f"### {name}")
                    display_result(results[name])
        else:
            for name, result in results.items():
                st.caption(name)
                display_result(result)
    else:
        st.markdown("### Questions to explore")
        st.markdown("- Why are females with ADHD frequently underdiagnosed?\n- How does masking vary across social environments?\n- Compare Wicherkiewicz et al. and Wurth et al. on masking and well-being.")
elif page == "Library":
    st.title("Research library")
    st.caption("Locally indexed publications · filenames, not verified bibliographic records")
    query = st.text_input("Filter publications")
    for source in corpus["sources"]:
        if query.casefold() in source.casefold():
            st.write(source)
            st.divider()
else:
    st.title("Experimental evaluation")
    st.write("A paired comparison of baseline and adaptive retrieval across 20 research questions and 40 experimental runs.")
    st.caption("Previously recorded results, not live measurements. Single unblinded reviewer; descriptive findings only.")
    figures = Path(__file__).resolve().parent / "evaluation" / "figures"
    for filename, heading in [("01_answer_quality.png", "Overall answer quality"), ("02_category_quality.png", "Performance by category"), ("03_grounding_vs_quality.png", "Grounding and completeness"), ("04_retrieval_coverage.png", "Evidence coverage"), ("05a_tokens.png", "Token consumption"), ("05b_latency.png", "Response latency")]:
        st.subheader(heading)
        if (figures / filename).is_file():
            st.image(str(figures / filename))
        else:
            st.caption("Figure not available locally.")
    st.caption("Automated verification uses the same language model; retrieval volume does not establish relevance.")
st.divider()
st.caption("MaskingLens · Research support, not diagnosis. Verify generated findings against original publications.")
