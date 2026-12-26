# Methodology

## 1. Study type

A controlled empirical comparison of memory architectures for question answering over long
information streams. The independent variable is the **memory system**; the reader, embedding
model, datasets, questions and metrics are held fixed.

## 2. Systems compared

| ID | Name in results | Description |
|---|---|---|
| A | `vanilla` | No external memory. The reader sees the most recent history that fits its native 512-token input (448 tokens of history + question). |
| B | `rag` | One chunk per memory item, rendered as `[date] speaker: text`, embedded with all-MiniLM-L6-v2 into an in-process Qdrant collection; top-5 by cosine similarity. |
| C0 | `kg_basic` | Same extraction and graph retrieval as C1, but append-only: no validity closing, no contradiction detection, no consolidation; facts verbalised without dates. |
| C1 | `kg_enhanced` | Temporal memory + contradiction detection + consolidation (configs/graph_memory.yaml). |
| C2 | `kg_hybrid` | C1 with its item ranking fused with B's ranking by reciprocal rank fusion (k = 60). |

Ablations (synthetic only) remove one component at a time from C1 or change one parameter; see
`experiments/run_ablation.py`.

## 3. The reader: why extractive, and what that implies

No API key or GPU was available. Every system therefore uses the same deterministic,
CPU-friendly **extractive reader**: DistilBERT fine-tuned on SQuAD
(`distilbert/distilbert-base-cased-distilled-squad`), decoding the best span (≤ 24 tokens)
across 512-token windows with stride 128. Consequences, stated up front:

- It **cannot compose** information across sentences (a two-hop answer needs one sentence that
  states the second hop), cannot do date arithmetic, cannot abstain and cannot say "conflict".
- Conflict flags therefore come **only from the memory system** (conflict notes attached by the
  enhanced KG). With a generative reader the flag is the OR of memory notes and the reader's own
  `CONFLICT:` prefix.
- Answer metrics measure what the retrieved context makes **extractable**; retrieval metrics are
  reported separately and are reader-independent.

The code supports generative readers (`openai_compatible`, `hf_local`); no results with them are
reported because none were run (see `docs/limitations.md`).

## 4. Extraction

Rule-based by design, so that results are reproducible without an LLM:

1. First-person pronouns are replaced by the speaker's name with verb agreement
   (`I work at X` → `Ana works at X`); a sentence-initial *He/She* resolves to the last PERSON
   mentioned in the same item.
2. Regular expressions generated from the predicate schema (`core/predicates.py`) extract
   canonical facts with an assertion type (STATE / CHANGE / PAST).
3. Sentences without a pattern match go to a spaCy dependency extractor producing open
   predicates (e.g. `visit`, `go_to`); recognised verb lemmas map to canonical predicates.
4. Entity mentions (NER + salient noun-chunk "concepts") link every item to the entities it
   mentions; this is what graph retrieval ranks items by.

Long items (LongMemEval assistant turns) are truncated to 2,000 characters for extraction only;
retrieval and the reader still see the stored text.

## 5. Retrieval in the KG

Seeds are question n-grams and NER mentions found in the alias index, each weighted by
`log((N+1)/(df+1)) + 1` over memory items. Expansion is BFS over fact edges (2 hops, decay 0.5,
superseded facts at half weight) or Personalized PageRank. A fact's score is the sum of its
endpoints' scores, ×2 if the question names its predicate, ×1.5 if its subject is a seed. Items are
ranked by the scores of the entities they mention, with the provenance items of the top facts
placed first. The temporal intent of the question (current / history / when / as-of) filters
candidate facts in the enhanced system.

## 6. Development protocol (avoiding test leakage)

- Synthetic: dev split (seeds 1000–1004) for all design decisions; test split (seeds 2000–2009)
  run once per configuration.
- HotpotQA: a 100-question *tune* slice and a disjoint 300-question *test* slice of the dev set
  (the official test set is unlabelled). The tune slice was not needed for any decision in the
  end; it is kept for future tuning.
- LoCoMo and LongMemEval have no development split; they were **not** used for any design decision
  and were run only after the code was committed (the run metadata records the commit).
- Decisions made on synthetic dev, recorded honestly: (i) conflict gap measured from the old fact's
  *latest* assertion (bug fix); (ii) verb agreement in pronoun resolution (bug fix);
  (iii) subject-anchoring ×1.5 in fact ranking; (iv) vanilla window set to the reader's native
  input after profiling (cost, not accuracy).

## 7. Statistical treatment

95% percentile-bootstrap confidence intervals over questions (1,000 resamples) for accuracy;
two-sided paired bootstrap tests (2,000 resamples) of each system against vector RAG on the same
questions. Questions within one conversation are not independent, so intervals are optimistic;
with 10 LoCoMo conversations a cluster bootstrap would be very wide, and we flag this as a
limitation rather than correct for it. No multiple-comparison correction is applied; p-values are
descriptive.

## 8. Reproducibility

Seeds are fixed (synthetic generator, dataset sub-sampling, bootstrap). Datasets are pinned to
commits / SHA-256 checksums. Models are cached once and runs use `HF_HUB_OFFLINE=1`. Every run
writes `run_meta.json` (git commit, package versions, hardware, full configs). Steps are in
`docs/reproduction_guide.md`.
