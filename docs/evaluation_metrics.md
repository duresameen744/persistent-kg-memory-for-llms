# Evaluation Metrics

All metrics are implemented in `src/kg_memory/evaluation/metrics.py` and unit-tested in
`tests/evaluation/test_metrics.py`.

## Answer quality

Text is normalised SQuAD-style (lower-case, punctuation and articles removed) [26].

| Metric | Definition | When it fits |
|---|---|---|
| **Accuracy (contains)** — *primary* | 1 if any normalised gold answer occurs inside the normalised prediction | short factual answers (names, places, dates); robust to an extracted span that includes extra words ("Berlin (since 2023…)") |
| Exact match (EM) | normalised prediction equals a gold answer | strict; under-counts on LoCoMo/LongMemEval free-form answers |
| Token F1 | SQuAD token-overlap F1, max over gold answers | partial credit for long answers |
| Semantic similarity | cosine of MiniLM embeddings of prediction and closest gold answer | paraphrased answers; **not** a correctness judgement |
| Answer in context | 1 if a gold answer string occurs in the evidence given to the reader | separates retrieval failure from reading failure |
| Evidence-supported accuracy | correct **and** answer in context | guards against lucky guesses |

Caveat: LoCoMo and LongMemEval answers are often free-form ("by carving out me-time each day…").
String metrics under-estimate correctness there; LongMemEval's official QA metric is an LLM judge
that we could not run. For these two datasets we treat **retrieval metrics as primary**.

Faithfulness for generative readers would be "answer supported by evidence"; with an extractive
reader every answer is a span of the evidence, so the measure is trivially 1 and is not reported.

## Retrieval (reader-independent)

Ranked list = memory item ids in each system's order (up to 20); relevance = gold evidence items.

| Metric | Definition |
|---|---|
| Recall@k | fraction of gold items in the top k |
| Precision@k | fraction of the top k that are gold |
| Hit@k | 1 if any gold item is in the top k (one-of-many evidence, e.g. restated facts) |
| recall_all@k | 1 if **every evidence group** (each hop of a multi-hop chain) has an item in the top k |
| MRR | reciprocal rank of the first gold item |
| nDCG@k | binary-relevance nDCG [35] |
| Session recall_any/all@k, session nDCG@k | LongMemEval protocol: rank sessions by their first-ranked turn [22] |

For vanilla, the "ranking" is recency; its Hit@k measures whether the gold evidence fell inside the
recent window.

## Memory-specific

| Metric | Definition |
|---|---|
| Temporal accuracy | accuracy on `temporal_current`, `temporal_history`, `temporal_when` questions |
| Conflict-flag recall | share of questions with an injected contradiction where the system flagged a conflict |
| False-conflict rate | share of other questions where a conflict was flagged |
| Detector P / R / F1 | over (subject, predicate) pairs with a contradiction record vs. the injected gold pairs; also the count of records on legitimate updates / multi-valued facts |
| Duplicate reduction | stored facts ÷ distinct gold facts, and stored facts vs. `kg_basic` |

## Efficiency

Ingest time (total and per item), Python peak allocation during ingest (`tracemalloc`; excludes
memory held by native libraries such as PyTorch), process RSS delta, retrieval latency (median,
p95), end-to-end latency with the shared reader, reader input tokens, number of stored units,
embeddings computed, graph nodes/edges visited, retrieval operations per question. API cost is 0
in all reported runs (local models only).

## Uncertainty

Bootstrap 95% CIs over questions and paired bootstrap tests against RAG (see `docs/methodology.md` §7).
