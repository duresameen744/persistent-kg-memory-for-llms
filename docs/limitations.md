# Limitations

Ordered roughly by how much they constrain the conclusions.

## Reader

1. **No generative LLM was evaluated.** No API key or GPU was available. All answer metrics come
   from a deterministic extractive reader (DistilBERT-SQuAD) shared by every system. It cannot
   combine facts from two sentences, do date arithmetic, abstain or explain a conflict. Answer
   accuracy is therefore a measure of how *extractable* the answer is from each system's context,
   not of how well an LLM assistant would perform. Absolute numbers would change with a generative
   reader, and so could the ranking of systems (e.g. vanilla benefits from a long-context model
   far more than the others do).
2. **String-matching answer metrics** under-count correct free-form answers on LoCoMo and
   LongMemEval. LongMemEval's official LLM-judge metric was not run. Retrieval metrics are the
   primary evidence for those datasets.

## Extraction and the KG

3. **Rule-based extraction** covers a fixed predicate schema plus spaCy dependency triples. Most
   of what people say in LoCoMo/LongMemEval does not fit the schema, so the KG captures a small
   share of the information. An LLM extractor is implemented (`LLMRelationExtractor`) but was not
   evaluated.
4. **Entity resolution is simple** (alias index + unique fuzzy/prefix match) and can merge two
   people who share a first name or fail to merge nicknames.
5. **Coreference** is limited to first-person pronouns and a sentence-initial he/she.
6. **Temporal expressions** inside text ("last week", "in 2019") are not normalised, except
   "since YYYY". Validity time therefore defaults to when a statement was recorded.

## Synthetic benchmark

7. The synthetic predicates are the extractor's predicates. About 15% of statements use held-out
   paraphrases, but the benchmark still favours the KG; results on it show that the memory
   *logic* works when extraction succeeds, not that KG memory is better in general.
8. Conflicts are injected in one form (two sources, same session, different value). Real
   contradictions are more varied (hedged, implicit, spread over time).
9. Fictional names avoid memorised knowledge, but city names are real.

## Evaluation

10. **LongMemEval is heavily sub-sampled.** 60 of 500 questions were prepared (10 per type) and only
    15 of those were evaluated (2–3 per type, seeded stratified sample), because each question has its
    own 115k-token history. (The full 60 were estimated beforehand at 10–14 hours; the measured
    subset, 53 minutes for all five systems, implies about 3.5 hours, so this is easy to lift.) With 15
    questions, LongMemEval results are indicative only; per-type numbers are not reported as findings.
11. **LoCoMo has 10 conversations.** Questions within a conversation are correlated, so the
    question-level bootstrap intervals are optimistic.
12. **HotpotQA** uses a random 300-question subset of the dev set (the official test set is
    unlabelled), and the distractor setting gives each question its own 10-paragraph memory, which
    is far from a long-term memory scenario.
13. No multiple-comparison correction; p-values are descriptive.
14. No human evaluation.

## Efficiency

15. Timings are from one 2015-era laptop CPU with other software running; treat them as relative.
    Python peak allocation (`tracemalloc`) excludes memory held by native code (PyTorch, Qdrant);
    process RSS is reported alongside but is noisy.
16. The vector store is Qdrant in-process (`:memory:`), not a server; the graph is NetworkX
    in-process, not Neo4j. Scaling beyond the tested 120 sessions (≈ 1,000 items) was not measured.

## Scope

17. One embedding model, one reader, English only.
18. Contradiction resolution uses fixed source-reliability priors from the config; they are not
    learned, and the preferred fact is only reported, never used to delete information.
19. Not peer-reviewed. The literature review is not systematic, so claims of a research gap are
    tentative.
