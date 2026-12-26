# ArticleAgent model evaluation

**Candidates:** Qwen 3.8 27B and GPT-OSS 120B  
**Judge:** GPT-OSS 20B

Both models answered four multi-part research questions with the same supplied evidence. The judge scored each criterion from **0 to 2**, where 0 means the answer missed the criterion, 1 means it partially met it, and 2 means it fully met it.

## Results by criterion

| Criterion | What it measures | Qwen 3.8 27B | GPT-OSS 120B |
| --- | --- | ---: | ---: |
| Groundedness | Claims and quotations are supported by the supplied evidence | 8/8 | 7/8 |
| Completeness | The answer covers the requested points | 7/8 | 6/8 |
| Citation support | Citations identify the sources that support the answer | 8/8 | 6/8 |
| Uncertainty | The answer acknowledges what the evidence cannot establish | 8/8 | 8/8 |
| **Overall** | | **31/32 (96.88%)** | **27/32 (84.38%)** |

## Scores by question

| Research question | Model | Groundedness | Completeness | Citation support | Uncertainty | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| What happens if ingestion fails just after a database commit? | Qwen 3.8 27B | 2 | 2 | 2 | 2 | 8/8 |
| | GPT-OSS 120B | 2 | 2 | 2 | 2 | 8/8 |
| How should the team respond to a payload-too-large error after search? | Qwen 3.8 27B | 2 | 1 | 2 | 2 | 7/8 |
| | GPT-OSS 120B | 2 | 1 | 2 | 2 | 7/8 |
| What can search still find when embeddings are unavailable? | Qwen 3.8 27B | 2 | 2 | 2 | 2 | 8/8 |
| | GPT-OSS 120B | 2 | 2 | 2 | 2 | 8/8 |
| Can the assistant verify a historical quote and estimate retention cost? | Qwen 3.8 27B | 2 | 2 | 2 | 2 | 8/8 |
| | GPT-OSS 120B | 1 | 1 | 0 | 2 | 4/8 |

Both models received partial completeness credit on the payload-size question. The largest difference came from the historical follow-up, where the judge flagged GPT-OSS 120B for adding an unsupported storage estimate and omitting source URLs.

These scores describe answer quality on four fixed-evidence cases. Live retrieval, tool selection, and long-chat performance are outside the scope of this run.

[Evaluation dataset](research_eval_cases.json) · [Langfuse summary](http://localhost:3000/project/articleagent-project/traces/7c78fca9802c06152d1c8e656fa39c33)
