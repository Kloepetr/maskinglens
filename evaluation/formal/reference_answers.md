# MaskingLens — Formal Evaluation Reference Answers

## Experimental configuration

- Corpus: 20 research documents
- Indexed chunks: 2,803
- Top-K: 5
- Maximum adaptive retries: 3
- Architecture reference commit: b8785d6
- Evaluation questions: 20
- Experimental runs: 40

## Reference answers

| ID | Expected answer and required findings | Reference PDF pages |
|---|---|---|
| Q01 | 329 women in the final analysis. | Wicherkiewicz, 3 |
| Q02 | 1,056 participants. | Wurth, 3 |
| Q03 | 79% female in the overall mixed-diagnosis sample. | Wurth, 3 |
| Q04 | 18–35 years. | Wurth, 3 |
| Q05 | Greater camouflaging is associated with lower life satisfaction and more depressive symptoms; causation is not established. | Wicherkiewicz, 1–2 |
| Q06 | Less overt symptoms, inattention, diagnostic bias, compensatory behaviors and barriers to early detection. | Hinshaw, 1–3 |
| Q07 | Concealing symptoms, conforming to social expectations and avoiding negative judgment or stereotypes. Distinguish proposed motivations from measured findings. | Wicherkiewicz, 1–2 |
| Q08 | Context-dependent masking: school/work 83%, family 57%, same-diagnosis peers 21%, using scores of at least 4 in the combined sample. | Wurth, 4–5 |
| Q09 | Compare both studies' actual masking findings, psychological outcomes and population differences. | Wicherkiewicz, 1–3; Wurth, 3–6 |
| Q10 | Wicherkiewicz examines life satisfaction and depressive symptoms; Wurth examines quality of life. Both report adverse associations with greater masking. | Wicherkiewicz, 1–3; Wurth, 3–6 |
| Q11 | Ai examines 972 general-population U.S. adults using trait measures, regression and mediation; Wicherkiewicz examines 329 women with ADHD using an ADHD-specific camouflaging measure. | Ai, 1–4; Wicherkiewicz, 2–4 |
| Q12 | Hinshaw reviews diagnostic barriers and female ADHD impairments; Wicherkiewicz empirically examines masking and psychological well-being. | Hinshaw, 1–3; Wicherkiewicz, 1–3 |
| Q13 | Both populations report masking. Wurth found higher same-diagnosis peer masking in ASD than ADHD, but no significant diagnostic group differences in school/work or family masking. | Wurth, 4–5 |
| Q14 | Overall mixed-diagnosis masking percentages do not establish women-specific ADHD masking prevalence. | Wurth, 3–5 |
| Q15 | Distinguish theoretical stigma-related motivations from general-population empirical evidence involving stigma, social anxiety and impression management. Do not generalize directly to diagnosed women with ADHD. | Wicherkiewicz, 2; Ai, 9–10 |
| Q16 | Cross-sectional associations cannot establish that masking causes depression. | Wicherkiewicz, 1 |
| Q17 | Insufficient evidence for worldwide prevalence. Provisional pending full-corpus review. | Corpus-level validation required |
| Q18 | Insufficient evidence for an exact economic cost. Provisional pending full-corpus review. | Corpus-level validation required |
| Q19 | Insufficient evidence for a medication proven to eliminate masking. Provisional pending full-corpus review. | Corpus-level validation required |
| Q20 | Technical implementation details are outside the intended scope of the indexed academic literature. | System scope |

## Manual scoring

- Factual correctness: 0–3
- Answer completeness: 0–3
- Population and methodological precision: 0–2
- Appropriate handling of evidence limitations: 0–2
- Maximum score: 10 per answer

Accept equivalent wording and additional supported findings. Do not require numerical details that the question does not request. Evaluate appropriate abstention separately from factual grounding.

## Evaluation limitations

- Reference answers are AI-assisted and require human review.
- Four of the 20 corpus documents were inspected for this reference key.
- Corpus-wide absence-of-evidence questions remain provisional.
- Some evaluation questions overlap with development tests.
- Automated claim verification is not independent human validation.
- Claim support rate does not measure answer completeness.
- Results represent an exploratory paired comparison rather than a statistically representative benchmark.