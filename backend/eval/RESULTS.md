# RAG evaluation results (2026-12-12)

20 questions (17 answerable, 3 unanswerable) in `rag_eval_set.json`.
Embeddings: gemini-embedding-001 (768-d). Answer model: gemini-3.5-flash-lite (temperature 0.1).
Faithfulness judge: gemini-3.8-flash (temperature 0), a different model from the answer model.
Raw numbers: `results/retrieval.json`, `results/generation.json`.

## Retrieval (answerable questions, top 10)

| Chunk config | Hit@1 | Hit@3 | Hit@5 | Hit@8 | MRR@10 |
|---|---|---|---|---|---|
| 200 words / 30 overlap | 0.588 | 0.882 | 0.941 | 1.000 | 0.748 |
| 350 words / 50 overlap | 0.706 | 0.941 | 0.941 | 1.000 | 0.811 |
| 500 words / 75 overlap | 0.765 | 0.941 | 0.941 | 1.000 | 0.841 |

Larger chunks keep a rule and its context together, so the gold chunk ranks higher.
Q14 (wishlist email notifications) is the hardest question: its gold chunk ranks 8th in every config.
Mean top similarity is 0.889 for answerable questions and 0.817 for unanswerable ones. The gap is too
small for a safe score cut-off (one answerable question scores 0.850), so refusal is left to the LLM.

## Generation

| Run (chunk / top-k) | Correct | Faithfulness | Citation precision | Answers with citations | Correct refusals | False refusals | Latency (s) |
|---|---|---|---|---|---|---|---|
| 200/30, k=5 | 0.941 | 1.000 | 0.841 | 0.941 | 3/3 | 0/17 | 2.6 |
| 350/50, k=3 | 1.000 | 1.000 | 0.892 | 1.000 | 3/3 | 0/17 | 3.4 |
| **350/50, k=5** | 1.000 | 1.000 | 0.890 | 1.000 | 3/3 | 0/17 | 1.4 |
| 350/50, k=8 | 1.000 | 1.000 | 0.859 | 1.000 | 3/3 | 0/17 | 3.2 |
| 500/75, k=5 | 1.000 | 1.000 | 0.863 | 1.000 | 3/3 | 0/17 | 2.2 |

Latency depends on API load and is indicative only.

Notes
- The one "incorrect" answer (200/30, Q07) says "30-day cooldown"; the strict string match expects
  "30 days". The answer is correct, so the metric is a slight underestimate.
- In the same run, Q03 was answered correctly but cited no source. That is why only 0.941 of its answers have citations.
- Citation precision below 1 usually means the model also cited a related page (for example the
  Steamworks review-process FAQ next to the review-process page). This is not a wrong source.
- More context (k=8) lowers citation precision: the model cites more loosely related chunks.

## Chosen default

**350-word chunks, 50-word overlap, top-k = 5.** It matches the best answer correctness and refusal
behaviour, and it has the highest citation precision among the k=5 runs. 500-word chunks rank slightly
better (MRR 0.841 vs 0.811), but each chunk the user sees is longer and citation precision is lower.

## Release check for 1.2.2

The table above records the original experiment. The revised verifier was tested
on the same 20 questions at 350/50, k=5. This is a regression check on known questions.
During development, two false refusals on bold Markdown led to normalising bold
markers. We then revised the prompt to request explicit conditions and amounts.
The final run yielded the following results, including two incomplete responses.

| Measure | Final run |
|---|---:|
| Hit@5 | 16/17 |
| MRR@10 | 0.811 |
| Answerable questions with cited answers | 17/17 |
| All expected strings present | 13/17 |
| Mean citation precision (gold page) | 0.882 |
| Claims supported according to Gemini | 35/35 |
| Unsupported questions refused | 3/3 |
| Mean generation pipeline time with cached query embeddings | 3.9 s |

Q02 returned 1000 instead of 1,000. Q10 used "single" instead of "one".
Q09 omitted the playable demo and Q16 did not name pre-generated content.
The judge tests grounding, so a high judge score does not guarantee completeness.
The full per-question logs are kept locally.
Use `python -m eval.evaluate_rag --release` in the backend with the indexed database.
The release cache is separate from the historical experiment.

## Limitations
- 20 questions is a small test set; one question moves a metric by about 6 points.
- The judge is an LLM and can make mistakes; the claims it extracted are stored in `generation.json` for checking.
- Free-tier quotas: the judge checks all answers of one run in a single call, and all answers are cached
  in `backend/outputs/generation_cache.json`.
