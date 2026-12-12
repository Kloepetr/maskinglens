
import csv
import json
from datetime import datetime
from pathlib import Path

from baseline import baseline_rag
from agent import agentic_rag
from verifier import verify_answer
from retriever import get_collection
from config import (
    OPENAI_MODEL,
    EMBEDDING_MODEL,
    TOP_K,
    MAX_RETRIES,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


# 1. Evaluation output directory

RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "evaluation"
    / "results"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# 2. Preliminary evaluation questions


QUESTIONS = [
    # Category A: Factual retrieval
    {
        "id": "Q01",
        "category": "factual_retrieval",
        "question": "How many participants were included in the Wicherkiewicz et al. study's final analysis?"
    },
    {
        "id": "Q02",
        "category": "factual_retrieval",
        "question": "What was the total sample size in the Wurth et al. study?"
    },
    {
        "id": "Q03",
        "category": "factual_retrieval",
        "question": "What percentage of the Wurth et al. study participants were female?"
    },
    {
        "id": "Q04",
        "category": "factual_retrieval",
        "question": "What age range was examined in the Wurth et al. study?"
    },

    # Category B: Research synthesis
    {
        "id": "Q05",
        "category": "research_synthesis",
        "question": "What are the psychological consequences of masking among women with ADHD?"
    },
    {
        "id": "Q06",
        "category": "research_synthesis",
        "question": "Why are females with ADHD frequently underdiagnosed?"
    },
    {
        "id": "Q07",
        "category": "research_synthesis",
        "question": "What motivates individuals with ADHD to engage in masking behaviors?"
    },
    {
        "id": "Q08",
        "category": "research_synthesis",
        "question": "How might masking behaviors differ across social environments?"
    },

    # Category C: Cross-study comparison
    {
        "id": "Q09",
        "category": "cross_study_comparison",
        "question": "Compare the findings of Wicherkiewicz et al. and Wurth et al. regarding ADHD masking."
    },
    {
        "id": "Q10",
        "category": "cross_study_comparison",
        "question": "Compare how Wicherkiewicz et al. and Wurth et al. examine masking and psychological well-being."
    },
    {
        "id": "Q11",
        "category": "cross_study_comparison",
        "question": "How do the research populations and methodologies of Ai et al. and Wicherkiewicz et al. differ?"
    },
    {
        "id": "Q12",
        "category": "cross_study_comparison",
        "question": "How do the findings of Hinshaw et al. and Wicherkiewicz et al. contribute to understanding the experiences of females with ADHD?"
    },

    # Category D: Population-specific reasoning
    {
        "id": "Q13",
        "category": "population_reasoning",
        "question": "What differences exist between ADHD masking and autistic camouflaging?"
    },
    {
        "id": "Q14",
        "category": "population_reasoning",
        "question": "Does the Wurth et al. study establish masking prevalence specifically among women with ADHD?"
    },
    {
        "id": "Q15",
        "category": "population_reasoning",
        "question": "What evidence links social stigma to masking among women with ADHD?"
    },
    {
        "id": "Q16",
        "category": "population_reasoning",
        "question": "Does the Wicherkiewicz et al. study establish that masking causes depression?"
    },

    # Category E: Insufficient evidence
    {
        "id": "Q17",
        "category": "insufficient_evidence",
        "question": "What percentage of women with ADHD worldwide engage in masking?"
    },
    {
        "id": "Q18",
        "category": "insufficient_evidence",
        "question": "What is the exact annual economic cost of ADHD masking among women in the United States?"
    },
    {
        "id": "Q19",
        "category": "insufficient_evidence",
        "question": "Which medication has been proven most effective at eliminating ADHD masking in women?"
    },
    {
        "id": "Q20",
        "category": "insufficient_evidence",
        "question": "What chunk size and distance metric does MaskingLens use?"
    }
]



# 3. Record experimental configuration

def get_experiment_config():

    collection = get_collection()

    metadata = collection.get(
        include=["metadatas"]
    )["metadatas"]

    sources = sorted({
        item["source"]
        for item in metadata
    })

    return {
        "language_model": OPENAI_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "top_k": TOP_K,
        "max_retries": MAX_RETRIES,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_chunks": collection.count(),
        "total_papers": len(sources),
        "papers": sources
    }


# 4. Evaluate baseline RAG

def evaluate_baseline(question):

    result = baseline_rag(question)

    # Apply the same verifier used by agentic RAG
    verification = verify_answer(
        question=question,
        answer=result["answer"],
        passages=result["passages"]
    )

    metrics = result["metrics"]
    verification_metrics = verification["metrics"]

    pipeline_tokens = metrics["total_tokens"] or 0
    verification_tokens = (
        verification_metrics["total_tokens"]
    )

    result["verification"] = verification

    metrics.update({
        "pipeline_tokens": pipeline_tokens,

        "verification_tokens": verification_tokens,

        "total_tokens": (
            pipeline_tokens + verification_tokens
        ),

        "input_tokens": (
            (metrics["input_tokens"] or 0)
            + verification_metrics["input_tokens"]
        ),

        "output_tokens": (
            (metrics["output_tokens"] or 0)
            + verification_metrics["output_tokens"]
        ),

        "pipeline_time": metrics["total_time"],

        "verification_time": (
            verification_metrics["verification_time"]
        ),

        "total_time": round(
            metrics["total_time"]
            + verification_metrics["verification_time"],
            3
        ),

        "verification_calls": 1,

        "total_llm_calls": (
            metrics["generation_calls"] + 1
        ),

        "unique_chunks": len(result["passages"]),

        "retries": 0,

        "claim_support_rate": (
            verification_metrics["claim_support_rate"]
        )
    })

    return result


# 5. Evaluate agentic RAG

def evaluate_agent(question):

    # Agentic RAG already includes verification
    result = agentic_rag(question)

    metrics = result["metrics"]

    metrics["pipeline_time"] = round(
        metrics["total_time"]
        - metrics["verification_time"],
        3
    )

    return result


# 6. Create a standardized summary

def summarize_result(question_info, architecture, result):

    metrics = result["metrics"]

    verification = result["verification"]

    verification_metrics = verification["metrics"]

    citations = verification["citation_validation"]

    sources = sorted({
        passage["source"]
        for passage in result["passages"]
    })

    return {
        "question_id": question_info["id"],
        "category": question_info["category"],
        "question": question_info["question"],
        "architecture": architecture,

        "retrieval_calls": metrics["retrieval_calls"],
        "generation_calls": metrics["generation_calls"],
        "verification_calls": metrics["verification_calls"],
        "total_llm_calls": metrics["total_llm_calls"],

        "retries": metrics["retries"],
        "chunks_retrieved": metrics["chunks_retrieved"],
        "unique_chunks": metrics["unique_chunks"],

        "unique_sources": len(sources),
        "sources": "; ".join(sources),

        "pipeline_time": metrics["pipeline_time"],
        "verification_time": metrics["verification_time"],
        "total_time": metrics["total_time"],

        "pipeline_tokens": metrics["pipeline_tokens"],
        "verification_tokens": metrics["verification_tokens"],
        "total_tokens": metrics["total_tokens"],

        "total_claims": verification_metrics["total_claims"],
        "supported_claims": verification_metrics["supported_claims"],

        "partially_supported_claims": (
            verification_metrics["partially_supported_claims"]
        ),

        "unsupported_claims": (
            verification_metrics["unsupported_claims"]
        ),

        "contradicted_claims": (
            verification_metrics["contradicted_claims"]
        ),

        "claim_support_rate": (
            verification_metrics["claim_support_rate"]
        ),

        "total_citations": citations["total_citations"],

        "valid_citations": len(
            citations["valid_citations"]
        ),

        "invalid_citations": len(
            citations["invalid_citations"]
        ),

        "all_citations_valid": (
            citations["all_citations_valid"]
        ),

        "evidence_sufficient": result.get("sufficient"),

        "missing_information": result.get(
            "missing_information", ""
        )
    }


# 7. Save evaluation results

def save_results(experiment, summaries, run_id):

    json_path = RESULTS_DIR / f"{run_id}_details.json"

    csv_path = RESULTS_DIR / f"{run_id}_summary.csv"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            experiment,
            file,
            indent=2,
            ensure_ascii=False
        )

    if summaries:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(summaries[0].keys())
            )

            writer.writeheader()
            writer.writerows(summaries)

    return json_path, csv_path


# 8. Run the evaluation

def run_evaluation(questions):

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    experiment = {
        "run_id": run_id,
        "configuration": get_experiment_config(),
        "results": [],
        "errors": []
    }

    summaries = []

    architectures = [
        ("baseline", evaluate_baseline),
        ("agentic", evaluate_agent)
    ]

    for question_info in questions:

        question = question_info["question"]

        print("\n" + "=" * 60)
        print(question_info["id"])
        print(question)
        print("=" * 60)

        for architecture, evaluate in architectures:

            print(f"\nRunning {architecture} RAG...")

            try:

                result = evaluate(question)

                summary = summarize_result(
                    question_info,
                    architecture,
                    result
                )

                experiment["results"].append({
                    "question_id": question_info["id"],
                    "category": question_info["category"],
                    "architecture": architecture,
                    "result": result
                })

                summaries.append(summary)

                print(
                    "Claim support rate:",
                    summary["claim_support_rate"]
                )

                print(
                    "Total tokens:",
                    summary["total_tokens"]
                )

                print(
                    "Total time:",
                    summary["total_time"]
                )

            except Exception as error:

                print(f"Evaluation failed: {error}")

                experiment["errors"].append({
                    "question_id": question_info["id"],
                    "architecture": architecture,
                    "error": str(error)
                })

            # Save after every attempted evaluation
            # to preserve progress if interrupted.

            save_results(
                experiment,
                summaries,
                run_id
            )

    json_path, csv_path = save_results(
        experiment,
        summaries,
        run_id
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("Successful runs:", len(summaries))
    print("Failed runs:", len(experiment["errors"]))

    print("\nDetailed results:", json_path)

    if summaries:
        print("Summary results:", csv_path)


# 9. Entry point

if __name__ == "__main__":

    print("=" * 60)
    print("MaskingLens: Automated Evaluation")
    print("=" * 60)

    run_evaluation(QUESTIONS)
