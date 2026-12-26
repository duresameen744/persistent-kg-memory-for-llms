# Research Proposal

**Title:** Beyond RAG: Evaluating Persistent Knowledge Graph Memory for Long-Term LLM Reasoning
**Author:** duresameen744 (independent undergraduate research project)
**Status:** implemented and evaluated; not peer-reviewed.

## Abstract

Large language models forget everything outside their context window. Retrieval-augmented
generation (RAG) mitigates this by retrieving text by vector similarity, but it stores no explicit
representation of entities, of facts that change over time, or of statements that conflict. This
project builds and evaluates a persistent Knowledge Graph (KG) memory that extracts time-qualified,
provenance-carrying facts from an information stream, closes the validity of facts when they are
updated, records contradictions instead of silently overwriting, and consolidates restated facts.
It is compared with a no-memory baseline and with vector RAG under a shared, deterministic reader on
LoCoMo, LongMemEval, HotpotQA and a labelled synthetic benchmark, with component ablations and cost
measurements. The aim is not to show that graph memory wins, but to characterise when it helps,
when it hurts, and what it costs.

## 1. Introduction and background

LLM assistants are increasingly expected to remember users across sessions: where they live,
where they work, what changed and when. Three families of solutions exist: longer contexts
(degraded by position effects [4]), unstructured external memory managed by the LLM itself
[11,12,13,15], and structured memory such as knowledge graphs [5,6,16]. Graph memory promises
multi-hop retrieval via explicit links and principled handling of change, but it depends on lossy
information extraction and adds engineering and compute cost.

## 2. Research problem

How should a persistent memory represent information that accumulates, changes and contradicts
itself — and does an explicit graph representation retrieve better evidence for a downstream
reader than vector similarity search?

## 3. Research gap

*From the literature review (`docs/literature_review.md`):* systems that handle updates and
conflicts [15,16] delegate those decisions to an LLM and report aggregate QA accuracy without
component ablations; contradiction handling is rarely evaluated against labels that separate
genuine conflicts from legitimate updates and multi-valued attributes; and graph-vs-vector
comparisons on long conversations usually conflate retrieval with reading.

*Anticipated, not established:* that an explicit, rule-based update/conflict policy is competitive
with LLM-driven ones. This project cannot test that claim (no LLM-driven baseline was run) and
does not make it.

## 4. Research questions

Main question and RQ1–RQ6: see `docs/research_questions.md`.

## 5. Objectives

1. Implement three independently evaluable systems (vanilla, vector RAG, KG memory) behind one
   interface and one reader.
2. Implement temporal memory, contradiction detection and consolidation as switchable components.
3. Evaluate on public benchmarks with their protocols, and on a labelled synthetic benchmark for
   behaviours the public ones do not isolate.
4. Report retrieval and reading separately, with uncertainty, ablations, costs and failure cases.

## 6. Proposed contributions

| Contribution | Type |
|---|---|
| Open, LLM-free reference implementation of bi-temporal KG memory with provenance | engineering (the bi-temporal idea is established [16]) |
| Cardinality- and time-aware rule set distinguishing duplicate / compatible / update / conflict, compared with a naive detector | method + evaluation (small, explicit) |
| Provenance-preserving consolidation (online exact + batch embedding merge) | engineering |
| A labelled synthetic benchmark with held-out paraphrases, injected conflicts and update types | resource |
| Controlled comparison and ablation across four datasets, with retrieval metrics separated from reader accuracy | empirical study |

## 7. Methodology and experimental design

See `docs/methodology.md` and `docs/experimental_design.md`: six experiments (recall, multi-hop,
updating, contradictions, consolidation, efficiency); systems A, B, C0 (basic KG), C1 (enhanced),
C2 (hybrid); 12 ablation variants; bootstrap CIs and paired tests.

## 8. Expected outcomes (written before the test runs)

H1–H5 in `docs/research_questions.md`. In short: KG memory should help most on entity-centric,
changing facts; it should lose to vector RAG on free-form dialogue when used alone because
rule-based extraction is lossy; hybrid fusion should narrow the gap. Actual outcomes are reported
only in `docs/results_analysis.md`.

## 9. Limitations

See `docs/limitations.md`. The most important: an extractive (non-generative) reader, rule-based
extraction, a synthetic benchmark whose predicates match the extractor's schema, sub-sampled
LongMemEval, and no LLM-based QA judge.

## 10. References

Numbering follows `docs/literature_review.md`, which lists full verified bibliographic entries.
Key references: [1] Lewis et al. 2020; [4] Liu et al. 2024; [5] Edge et al. 2024;
[6] Jiménez Gutiérrez et al. 2024; [11] Packer et al. 2023; [15] Chhikara et al. 2025;
[16] Rasmussen et al. 2025; [21] Maharana et al. 2024; [22] Wu et al. 2025; [23] Yang et al. 2018.
