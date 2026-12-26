# Research Questions

## Main question

**Can a dynamically maintained Knowledge Graph (KG) Memory improve long-term factual recall,
consistency, knowledge updating and multi-hop reasoning compared with a vanilla LLM and with
conventional vector RAG?**

The project does not assume the answer is "yes". Each question below is paired with the
experiment that tests it, the measurement used, and what result would count *against* KG memory.

| # | Question | Experiment | Primary measurement | Evidence against KG memory would be… |
|---|---|---|---|---|
| RQ1 | Does graph-based retrieval improve multi-hop reasoning? | Exp. 2 (HotpotQA, LoCoMo multi-hop, synthetic multi-hop) | recall_all@5 (all hops retrieved), answer accuracy | RAG retrieving complete evidence chains as often as or more often than the KG |
| RQ2 | Can temporal memory improve the handling of changing information? | Exp. 3 (synthetic temporal questions, LongMemEval knowledge-update) | accuracy on current / historical / change-date questions; ablation *minus_temporal* | no gain over basic KG or RAG, or gains that disappear under a stronger reader |
| RQ3 | Can contradiction detection reduce inconsistent answers? | Exp. 4 (synthetic contradictions) | detector precision/recall vs. a naive detector; conflict-flag recall and false-flag rate | high false-flag rate on legitimate updates / multi-valued facts |
| RQ4 | Does memory consolidation reduce redundancy without hurting recall? | Exp. 5 (synthetic) | stored facts ÷ distinct gold facts; accuracy with vs. without consolidation | recall drops when duplicates are merged |
| RQ5 | What are the computational trade-offs? | Exp. 6 (efficiency scaling) | ingest time/item, retrieval latency, peak allocation, context tokens | KG cost growing faster than RAG for no accuracy gain |
| RQ6 | Under which conditions is graph memory better or worse than vector retrieval? | all, by dataset and category | per-category accuracy and Hit@k; error analysis | — (descriptive) |

## Hypotheses (stated before the test-split runs)

- **H1.** On templated, entity-centric statements (synthetic), KG memory retrieves gold evidence
  more often than vector RAG because questions name the entities that index the graph.
- **H2.** On free-form dialogue (LoCoMo, LongMemEval), rule-based extraction is lossy, so KG-only
  retrieval will be *worse* than vector RAG; hybrid fusion should recover most of the gap.
- **H3.** Temporal memory raises accuracy on "current value" questions after updates, where basic KG
  and RAG retrieve stale and fresh statements alike.
- **H4.** A cardinality- and time-aware detector has higher precision than a naive detector at
  similar recall.
- **H5.** Consolidation reduces stored facts substantially without reducing answer accuracy.

These were written after development on the synthetic *dev* split and HotpotQA *tune* slice and
before any test-split run; they are checked in `docs/results_analysis.md`.
