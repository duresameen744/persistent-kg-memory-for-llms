---
title: "Beyond RAG: Evaluating Persistent Knowledge Graph Memory for Long-Term LLM Reasoning"
author: "duresameen744 (independent research)"
note: "Draft — not peer-reviewed. All numbers are copied from results/tables/ of the accompanying repository."
---

# Abstract

Long-term memory for LLM assistants is usually implemented as vector retrieval-augmented
generation (RAG). We build a persistent knowledge-graph (KG) memory that keeps time-qualified,
provenance-carrying facts. It adds three mechanisms: bi-temporal versioning that preserves
history, a contradiction detector driven by predicate cardinality, time and source reliability,
and consolidation that merges duplicate facts while keeping their provenance. We compare it with
a no-memory baseline and vector RAG under one shared extractive reader on CPU, using LoCoMo,
LongMemEval (15-question subset), HotpotQA and a labelled synthetic benchmark. On the synthetic
benchmark, which fits the extractor's schema, KG memory raises accuracy from 0.474 (RAG) to 0.688.
"Current value" questions after updates rise from 0.214 to 0.900. The detector reaches precision
1.00 and recall 0.90 with no false flags on legitimate updates, against precision 0.26 for a naive
detector. Consolidation stores 37% fewer facts with no loss of accuracy. On real datasets the
result reverses: rule-based extraction is lossy, and KG-only retrieval finds gold evidence far
less often than RAG (LoCoMo Hit@5 0.18 vs 0.46; HotpotQA all-hop recall 0.51 vs 0.70). Fusing the
graph with the vector index restores RAG-level retrieval but not higher accuracy. KG memory's
advantage lies in managing state (versions, conflicts, duplicates), and extraction quality
decides whether that advantage appears on real text.

# 1 Introduction

Assistants built on large language models (LLMs) are increasingly expected to remember users
across sessions. The dominant approach, retrieval-augmented generation (RAG) [1], stores text and
retrieves passages by embedding similarity. It has no explicit notion of an entity whose
attributes change, of two sources that disagree, or of facts that must be chained. Knowledge-graph
(KG) memories promise all three [5, 6, 16], but they depend on lossy information extraction and
add engineering cost, and published systems usually delegate update and conflict decisions to an
LLM [15, 16], evaluated by aggregate QA accuracy.

We ask under which conditions an explicitly maintained KG memory retrieves better evidence than
vector RAG, and what each of its components contributes. We implement three systems behind one
interface and one deterministic reader — no memory, vector RAG, and a KG memory with temporal
validity, contradiction detection and consolidation — and evaluate them on LoCoMo [21],
LongMemEval [22], HotpotQA [23] and a synthetic benchmark whose labels separate legitimate updates,
genuine conflicts and multi-valued attributes.

Contributions: (i) an open, LLM-free reference implementation of bi-temporal KG memory with
provenance; (ii) a cardinality- and time-aware rule set separating duplicates, compatible values,
updates and conflicts, compared with a naive detector; (iii) provenance-preserving consolidation;
(iv) a controlled comparison with ablations, retrieval metrics separated from reader accuracy, and
cost measurements. We do not claim novelty for bi-temporal memory itself [16].

# 2 Related work

**RAG and graph RAG.** Dense retrieval [2] and RAG [1] retrieve passages; GraphRAG [5] builds an
LLM-extracted entity graph with community summaries for global questions; HippoRAG [6] uses
Personalized PageRank over an open KG for multi-hop retrieval. Surveys: [7, 8].
**Memory for LLM agents.** MemGPT [11] pages text between context and storage; MemoryBank [12]
adds forgetting; Generative Agents [13] reflect over a memory stream; Mem0 [15] applies
LLM-decided ADD/UPDATE/DELETE operations; Zep [16] maintains a bi-temporal KG with edge
invalidation. Survey: [17]. **Benchmarks.** LoCoMo [21] and LongMemEval [22] test long-term
conversational memory; HotpotQA [23] multi-hop QA. **Conflicting information.** Truth discovery
[30] and knowledge fusion [31] estimate source reliability and fact confidence.

# 3 Method

## 3.1 Fact representation

A fact is a reified edge (subject, predicate, object) with `valid_from`, `valid_until`,
`recorded_at`, source, confidence, evidence text, status (active / superseded / conflicted /
merged) and a provenance list of every memory item that asserted it. Predicates have a cardinality
— functional (one value at a time: lives_in, works_at), immutable (born_in) or multi-valued
(speaks, sibling_of); unknown open predicates are treated as multi-valued.

## 3.2 Write path

Each item is processed in timestamp order: first-person pronoun resolution, pattern- and
dependency-based extraction, entity resolution, and integration. A new fact identical to an open
fact is merged into it (consolidation). Otherwise it is compared with open facts of the same
subject and predicate (Table 1): updates close the old interval at the new fact's `valid_from`;
conflicts create a record that keeps both facts and names a preferred fact by source reliability
× confidence, then recency. A later explicit change resolves an open conflict.

Table 1. Contradiction rules for an open fact with a different value.

| cardinality | new statement | relation |
|---|---|---|
| multi | any | compatible |
| immutable | any | conflict |
| functional | past cue ("used to") | compatible (historical) |
| functional | change cue ("moved to") | update |
| functional | plain state, gap > w since the old fact was last asserted | update (implicit) |
| functional | plain state, gap ≤ w | conflict |

## 3.3 Read path

Question n-grams are linked to entities with IDF weights; scores spread over fact edges by BFS
with decay (or PPR). Facts are ranked by endpoint scores, boosted when the question names their
predicate or subject, and filtered by the question's temporal intent (current, history,
change-date, as-of). Items are ranked by the entities they mention, with the sources of top facts
first; for current-value questions, items that only support a superseded value are excluded from
the context. The reader receives ≤ 8 verbalised facts (with validity), the top-5 items, and
conflict notes.

## 3.4 Baselines and reader

Vanilla gives the reader the most recent history that fits its input; RAG embeds one chunk per
item with all-MiniLM-L6-v2 [3] in Qdrant and passes the top 5. All systems use the same extractive
reader (DistilBERT-SQuAD [27]).

# 4 Experimental setup

**Datasets.** LoCoMo [21]: all 10 conversations, categories 1–4, 1,540 questions. LongMemEval_S
cleaned [22]: 60 non-abstention questions prepared (10 per type, seed 42), of which 15 (2–3 per
type, seeded stratified sample) were evaluated because of CPU time. HotpotQA distractor dev [23]:
300 questions (seed 42), 100 more held out as a tuning slice. Synthetic: 10 test episodes, 2,622
memory items, 458 questions in six categories, with gold labels for updates, contradictions and
duplicates. Development used only the synthetic dev split and the HotpotQA tuning slice.

**Systems.** Vanilla, RAG, KG basic (C0: no temporal, contradiction or consolidation logic), KG
enhanced (C1) and KG enhanced + hybrid fusion (C2), plus 12 ablations of C1.

**Metrics.** Answer accuracy (normalised gold answer contained in the output; primary), EM, F1,
Hit@k, recall_all@k, MRR, nDCG@k, conflict-flag recall, false-conflict rate, detector
precision/recall, stored facts per distinct gold fact, latency and context tokens. We report 95%
bootstrap CIs and paired bootstrap tests against RAG, without multiple-comparison correction.

**Hardware.** One 4-thread i5-5300U laptop CPU, 7.9 GB RAM, no GPU.

# 5 Results

**Main results** (accuracy; Hit@5 in parentheses):

| Dataset | Vanilla | RAG | KG basic | KG enhanced | KG hybrid |
|---|---|---|---|---|---|
| Synthetic (458) | 0.162 (0.01) | 0.474 (0.75) | 0.622 (0.96) | 0.688 (0.93) | 0.697 (0.91) |
| HotpotQA (300) | 0.163 (0.56) | 0.307 (0.98) | 0.260 (0.95) | 0.260 (0.96) | 0.257 (0.98) |
| LoCoMo (1,540) | 0.006 (0.00) | 0.090 (0.46) | 0.044 (0.22) | 0.032 (0.18) | 0.085 (0.45) |
| LongMemEval (15) | 0.067 (0.00) | 0.067 (0.73) | 0.133 (0.20) | 0.133 (0.13) | 0.067 (0.67) |

On synthetic data every KG variant beats RAG (accuracy +0.15 to +0.22, Hit@5 +0.17 to +0.21; all
p < 0.001). On LoCoMo, KG-only variants are worse than RAG in accuracy and Hit@5 (p < 0.001), and
the hybrid is level with RAG (accuracy −0.005, p = 0.43). On HotpotQA all KG variants trail RAG in
accuracy by 0.05 (p = 0.04–0.10), and complete-chain recall (recall_all@5) is 0.51 for KG-only,
0.62 for the hybrid and 0.70 for RAG. LongMemEval accuracy differences are not significant at n = 15,
but the Hit@5 gap between the KG-only variants and RAG is (p < 0.001).

**Temporal memory.** Synthetic current-value accuracy is 0.214 for RAG, 0.614 for the basic KG
and 0.900 for the enhanced KG. Historical-value accuracy is 0.629, 0.771 and 0.900. Ablations:
without temporal memory, current-value accuracy is 0.529; overwriting instead of versioning cuts
historical accuracy to 0.157.

**Contradictions.** 27 of 30 planted contradictions are detected with precision 1.00 and no false
flags on legitimate updates. A naive detector reaches recall 0.967 at precision 0.261 and flags
51% of legitimate updates, lowering accuracy to 0.559. Conflict windows of 1, 7, 30 and 90 days
give identical results on this data.

**Consolidation.** Stored facts fall from 2,554 to 1,610 for 920 distinct gold facts, and accuracy
is 0.677 without consolidation and 0.688 with it.

**Cost.** In a scaling run without answer generation (563 items), the enhanced KG ingests at
8.8 ms/item vs 9.5 for RAG, retrieves in 12.5 vs 17.8 ms median, and stores 254 vs 563 units. On
real data the KG gives the reader larger contexts (LongMemEval 2,139 vs 1,112 tokens) and is
slower end to end (LoCoMo 0.71 s vs 0.30 s per question; 1.21 s for the hybrid).

# 6 Discussion

The results separate two questions that are often merged: whether a structured memory *manages*
information better, and whether it *retrieves* better. On the first, the evidence is positive.
Versioned facts let the system answer "now" and "before" questions that similarity search
confuses. Cardinality- and time-aware conflict detection keeps precision where a naive rule
collapses. Consolidation reduces storage without hurting accuracy. These mechanisms work only on
facts that were extracted, and the synthetic benchmark, built from the extractor's own predicates,
is where that condition holds. On the second question, the evidence is negative for rule-based
extraction: free-form dialogue and encyclopaedic prose yield sparse, lossy triples, and vector
search over raw text retrieves more. Hybrid fusion is the practical compromise; it matches RAG's
retrieval while keeping the KG's state information, at the cost of latency. Multi-hop
*answering* did not benefit from graph traversal on any dataset. With an extractive reader, the
bottleneck lies after retrieval: on HotpotQA about half of all questions fail with the gold
evidence already in context. Whether a generative reader or an LLM-based extractor changes this
ranking is the main open question; our adapters support both, but neither was evaluated.

# 7 Limitations

No generative LLM was evaluated; extraction is rule-based; the synthetic benchmark shares the
extractor's predicate schema; LongMemEval is sub-sampled to 15 evaluated questions; LoCoMo has 10
conversations; string metrics under-count free-form answers. See `docs/limitations.md`.

# 8 Conclusion

A persistent KG memory with bi-temporal versioning, explicit contradiction records and
provenance-preserving consolidation measurably improves state tracking: current values, history,
conflicts and redundancy. It does so when extraction succeeds. With rule-based extraction on real
conversational and encyclopaedic text it retrieves less than vector RAG, and hybrid fusion only
restores parity. Memory designs should therefore treat the vector index as the recall layer and the
KG as a state layer, and future work should test whether LLM-based extraction and generative
readers move real-data results towards the synthetic ones. Code, data preparation, raw outputs and
every table in this paper are reproducible from the accompanying repository.

# References

References follow `docs/literature_review.md`; the entries cited here are:

[1] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS, 2020.
[2] V. Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering," EMNLP, 2020.
[3] N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP-IJCNLP, 2019, doi:10.18653/v1/D19-1410.
[5] D. Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization," arXiv:2404.16130, 2024.
[6] B. Jiménez Gutiérrez et al., "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models," NeurIPS, 2024.
[7] B. Peng et al., "Graph Retrieval-Augmented Generation: A Survey," arXiv:2408.08921, 2024.
[8] S. Pan et al., "Unifying Large Language Models and Knowledge Graphs: A Roadmap," IEEE TKDE, 2024.
[11] C. Packer et al., "MemGPT: Towards LLMs as Operating Systems," arXiv:2310.08560, 2023.
[12] W. Zhong et al., "MemoryBank: Enhancing Large Language Models with Long-Term Memory," AAAI, 2024.
[13] J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior," UIST, 2023.
[15] P. Chhikara et al., "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory," arXiv:2504.19413, 2025.
[16] P. Rasmussen et al., "Zep: A Temporal Knowledge Graph Architecture for Agent Memory," arXiv:2501.13956, 2025.
[17] Z. Zhang et al., "A Survey on the Memory Mechanism of Large Language Model based Agents," arXiv:2404.13501, 2024.
[21] A. Maharana et al., "Evaluating Very Long-Term Conversational Memory of LLM Agents," ACL, 2024, doi:10.18653/v1/2024.acl-long.747.
[22] D. Wu et al., "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory," ICLR, 2025.
[23] Z. Yang et al., "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering," EMNLP, 2018.
[27] V. Sanh et al., "DistilBERT, a distilled version of BERT," arXiv:1910.01108, 2019.
[30] X. Yin, J. Han, and P. S. Yu, "Truth Discovery with Multiple Conflicting Information Providers on the Web," IEEE TKDE, 2008, doi:10.1109/TKDE.2007.190745.
[31] X. L. Dong et al., "Knowledge Vault: A Web-Scale Approach to Probabilistic Knowledge Fusion," KDD, 2014, doi:10.1145/2623330.2623623.
