
import json

from verifier import verify_answer


question = "What did the ADHD masking study find?"

# Simulated research evidence for testing
passages = [
    {
        "source": "simulated_study.pdf",
        "page": 3,
        "text": (
            "The final sample consisted of 329 Polish "
            "women with ADHD."
        )
    },
    {
        "source": "simulated_study.pdf",
        "page": 4,
        "text": (
            "Social camouflaging was associated with "
            "lower life satisfaction and higher depressive "
            "symptoms. The study used a cross-sectional "
            "design and cannot establish causality."
        )
    },
    {
        "source": "simulated_study_2.pdf",
        "page": 2,
        "text": (
            "79 percent of the overall sample were female. "
            "The sample included participants with ADHD, "
            "autism, and combined diagnoses."
        )
    }
]

answer = """
The study included 329 Polish women with ADHD [1].

The study included 500 participants [1].

Masking was associated with lower life satisfaction [2].

Masking causes depression [2].

79 percent of women with ADHD engage in masking [3].

Masking reduces academic performance [9].
"""

result = verify_answer(
    question,
    answer,
    passages
)

print(json.dumps(result, indent=2))
