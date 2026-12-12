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
    st.caption("ADHD masking research")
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
    st.markdown('<div class="hero"><h1>RAG-Powered Literature Review Tool for ADHD Masking</h1></div>', unsafe_allow_html=True)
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
    st.divider()
    st.header("Research context")
    st.write("My research explores masking behaviors among young adult women with ADHD, including how individuals conceal or compensate for ADHD symptoms and how these behaviors may affect clinical recognition. Our qualitative study examines interviews with 11 young adult women with confirmed ADHD diagnoses, focusing on types of masking, reasons for masking, and its advantages and disadvantages.")
    st.write("MaskingLens supports literature exploration and evidence synthesis around three central research questions:")
    st.markdown("**01 · Why do women mask?**")
    st.write("Explore motivations and social pressures behind masking behaviors.")
    st.markdown("**02 · What factors contribute to masking?**")
    st.write("Examine environmental, psychological, social and cultural influences.")
    st.markdown("**03 · How does masking manifest?**")
    st.write("Identify behaviors, compensatory strategies and potential indicators of masking.")
    st.caption("The broader research goal is to improve understanding of ADHD presentation in women and inform more accurate clinical recognition and evaluation. This tool searches published literature, not private participant interviews.")
elif page == "Library":
    from config import PAPERS_DIR
    from library import publication_info
    st.markdown('<div class="kicker">Curated literature / Psychology &amp; neurodevelopment</div>', unsafe_allow_html=True)
    st.title("The literature collection")
    st.write("Explore the publications behind MaskingLens, read their abstracts and access the original research.")
    query = st.text_input("Search the collection", placeholder="Title, author, ADHD, masking, stigma…")
    records = []
    for source in corpus["sources"]:
        pdf = Path(PAPERS_DIR) / Path(source).name
        info = publication_info(str(pdf), pdf.stat().st_mtime_ns if pdf.is_file() else 0)
        if query.casefold().strip() in (source + " " + info["title"] + " " + info["abstract"]).casefold():
            records.append((source, pdf, info))
    st.caption(f"{len(records)} of {len(corpus['sources'])} indexed publications")
    for source, pdf, info in records:
        st.divider()
        st.caption(source.removesuffix(".pdf") + (f" · {info['pages']} pages" if info['pages'] else ""))
        st.subheader(info["title"] or source.removesuffix(".pdf"))
        if info["abstract"]:
            st.write(info["abstract"][:450] + ("…" if len(info["abstract"]) > 450 else ""))
            if len(info["abstract"]) > 450:
                with st.expander("Read extracted abstract"):
                    st.write(info["abstract"])
            st.caption("Abstract excerpt extracted from the local PDF; formatting may vary.")
        else:
            st.caption("Abstract not reliably detected. Consult the original PDF.")
        left, right = st.columns(2)
        with left:
            if info["doi"]:
                st.link_button("View original publication", "https://doi.org/" + info["doi"])
        with right:
            if pdf.is_file():
                st.download_button("Download PDF", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf", key="pdf_" + source)
            else:
                st.caption("Local PDF unavailable.")

else:
    st.title("Research findings")
    st.write("A paired comparison of baseline and adaptive retrieval across 20 research questions and 40 experimental runs.")
    st.caption("Previously recorded results · Single unblinded reviewer · Descriptive findings")
    figures = Path(__file__).resolve().parent / "evaluation" / "figures"
    st.header("About this experiment")
    st.write("Researchers investigating ADHD masking often need to combine findings from several publications. Retrieval-augmented generation (RAG) is an AI approach that searches a collection of documents and uses the retrieved passages to construct an answer. We tested whether allowing the AI to search again when evidence is missing improves its research answers.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Baseline RAG**")
        st.write("Research question → Search literature once → Generate answer")
        st.caption("Uses the five passages returned by a single search.")
    with right:
        st.markdown("**Agentic RAG**")
        st.write("Research question → Search and assess evidence → Refine search if needed → Generate answer")
        st.caption("Can perform up to three additional searches before answering.")
    st.subheader("How was the experiment conducted?")
    st.write("Both systems answered the same 20 questions using the same fixed collection of 20 academic PDFs (266 pages, indexed into 2,803 text passages). Questions covered five categories, with four questions in each. Each question was run once per system, producing 40 responses. Both systems underwent automated evidence verification and manual grading.")
    st.write("A single human reviewer evaluated each response against reference answers using the following 10-point rubric:")
    for criterion, points, explanation in [("Correctness",3,"Does the answer accurately represent the research findings?"),("Completeness",3,"Does it address all parts of the question?"),("Population precision",2,"Does it distinguish findings about women with ADHD from other populations?"),("Evidence limitations",2,"Does it acknowledge when the available research is insufficient?")]:
        st.markdown(f"**{criterion} — {points} points**")
        st.progress(points/10)
        st.caption(explanation)
    st.write("The reviewer was not blinded to the system identity. The questions were not a held-out benchmark, and the reference answers were AI-assisted. Results are descriptive, not statistically conclusive.")
    st.caption("Recorded experiment: 20261212_134542_796888 · Data: manual_scores.csv and experiment summary CSV.")
    st.divider()
    sections = {'Answer quality': [('01_answer_quality.png', 'Overall answer quality', 'Does searching for additional evidence improve research answers?', 'Imagine a researcher asking why women with ADHD engage in masking. One approach is to search the literature once and construct an answer from the information found. Another is to examine the evidence, identify missing information, and search again before answering. These approaches represent the two AI systems in this experiment. The agentic system scored 81%, compared with 76% for the baseline. This suggests that searching for additional evidence can improve literature-based answers, particularly for complex questions involving multiple publications.', 'Each system could earn 200 points across 20 questions. Baseline earned 152 and agentic earned 162: a five-percentage-point improvement, displayed as +5% in the chart. This is descriptive, not proof of a general improvement.', 'Source: manual_scores.csv. All 40 responses were evaluated against reference answers using the 10-point rubric above. Scores were summed separately for each system and divided by 200.')], 'Category quality': [('02_category_quality.png', 'Performance by question category', 'What types of research questions benefit most from agentic AI?', 'Not all literature questions require the same kind of search. Finding a sample size is different from comparing findings across studies or determining whether results apply specifically to women with ADHD. Agentic retrieval helped most with cross-study comparisons. Both systems struggled to retrieve simple factual details, showing that additional searching is not always the solution.', 'Cross-study comparison rose from 72.5% to 92.5%; population reasoning from 95% to 100%. Factual retrieval remained 25% for both, synthesis 97.5% and insufficient-evidence questions 90%.', 'Source: manual_scores.csv. The same 20 questions were divided into five categories: factual retrieval, research synthesis, cross-study comparison, population reasoning and insufficient evidence. Four answers per system per category were scored out of 10 and averaged.')], 'Evidence grounding': [('03_grounding_vs_quality.png', 'Grounding and answer completeness', 'Are generated statements supported by the research evidence?', 'A response can accurately cite a study but still leave important parts of a question unanswered. For example, a correct statement about a mixed ADHD and autism sample may not establish a finding specifically about women with ADHD. The baseline had higher automated evidence support, while the agentic system earned higher human-rated answer quality. Neither measure alone establishes trustworthiness.', 'Mean automated claim support was 98.1% for baseline and 93.7% for agentic; human quality was 76% and 81%. Claim support is fully supported claims divided by assessed claims. The verifier uses the same language model, so it is not independent.', 'Sources: manual_scores.csv and 20261212_134542_796888_summary.csv. The verifier assessed claims against retrieved passages. Defined per-answer support rates were averaged and compared with human rubric scores.')], 'Retrieval coverage': [('04_retrieval_coverage.png', 'Research evidence coverage', 'Does agentic AI explore a broader range of academic evidence?', 'A literature review often requires reading several studies rather than relying on one excerpt. The agentic system collected roughly twice as many distinct passages and consulted slightly more publications. This creates more opportunities to find complementary evidence, but additional passages may be irrelevant or repetitive in meaning.', 'Mean unique chunks increased from 5 to 10.5 (+110%); mean unique sources increased from 2.85 to 3.35. A chunk is an indexed passage of text, not an entire paper. Counts measure coverage, not relevance.', 'Source: 20261212_134542_796888_summary.csv. Each run logged distinct retrieved chunk IDs and source filenames. Counts were averaged across 20 questions per system.')], 'Computational efficiency': [('05a_tokens.png', 'Language model token consumption', 'How much additional computational work does agentic AI require?', 'AI models process text in small units called tokens. Searching repeatedly, evaluating evidence and reading more passages requires more text processing. The agentic system used almost four times as many tokens, which can increase API costs. Researchers must weigh this additional cost against the improvement in answer quality.', 'Mean token usage rose from 3,833 to 15,145 (3.95×). Totals include pipeline and verification tokens but exclude embedding tokens. Token counts are not dollar costs.', 'Source: 20261212_134542_796888_summary.csv. Recorded total_tokens values were averaged across 20 runs per system.'), ('05b_latency.png', 'Response latency', 'How much longer does a more thorough literature search take?', 'A system that searches once can answer more quickly. A system that checks whether it has enough evidence and searches again may take longer, much like a researcher consulting additional papers. In this experiment, the agentic system took about 10 seconds longer on average.', 'Mean recorded time rose from 7.83 to 17.51 seconds (2.24×). Timing boundaries differ slightly between systems and API latency can vary.', 'Source: 20261212_134542_796888_summary.csv. Recorded total_time values including verification were averaged over the same 20 questions, each run once per system.')]}
    section = st.selectbox("Explore evaluation findings", list(sections))
    st.header(section)
    for filename, heading, research_question, takeaway, technical, methodology in sections[section]:
        st.subheader(heading)
        st.markdown(f"**Research question:** {research_question}")
        if (figures / filename).is_file():
            st.image(str(figures / filename))
        else:
            st.caption("Figure not available locally.")
        st.markdown("**What are we measuring, and why does it matter?**")
        st.write(takeaway)
        st.markdown("**Technical explanation**")
        st.write(technical)
        st.markdown("**Data & testing methodology**")
        st.write(methodology)
        st.divider()
    st.caption("Results are limited to the evaluated corpus and question set. Each question was run once per architecture.")

st.divider()
st.caption("MaskingLens · Research support, not diagnosis. Verify generated findings against original publications.")
