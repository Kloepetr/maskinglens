#adding python checks and evidence assessment to make sure citations exist, evidence is supported by claim, etc.
import re
import json
import time

from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_MODEL
from baseline import build_context


def extract_citations(answer):
    citations = set()

    # Handle citation ranges such as [1]-[5]
    ranges = re.findall(
        r"\[(\d+)\]\s*[-–—]\s*\[(\d+)\]",
        answer
    )

    for start, end in ranges:
        start = int(start)
        end = int(end)

        if 0 < end - start <= 100:
            citations.update(range(start, end + 1))

    # Handle [1], [2], [1, 2], and [1-5]
    groups = re.findall(
        r"\[([\d,\s\-–—]+)\]",
        answer
    )

    for group in groups:

        for item in group.split(","):

            item = item.strip()

            if item.isdigit():
                citations.add(int(item))

            else:
                match = re.fullmatch(
                    r"(\d+)\s*[-–—]\s*(\d+)",
                    item
                )

                if match:
                    start = int(match.group(1))
                    end = int(match.group(2))

                    if 0 < end - start <= 100:
                        citations.update(
                            range(start, end + 1)
                        )

    return sorted(citations)


def validate_citation_ids(answer, passages):

    citations = extract_citations(answer)

    valid_ids = set(
        range(1, len(passages) + 1)
    )

    valid_citations = [
        citation for citation in citations
        if citation in valid_ids
    ]

    invalid_citations = [
        citation for citation in citations
        if citation not in valid_ids
    ]

    return {
        "total_citations": len(citations),
        "valid_citations": valid_citations,
        "invalid_citations": invalid_citations,
        "all_citations_valid": (
            len(citations) > 0
            and len(invalid_citations) == 0
        )
    }
