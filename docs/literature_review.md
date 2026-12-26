# Literature Review

**Scope.** Retrieval-augmented generation (RAG), graph-based RAG, long-term memory for LLMs and
conversational agents, temporal knowledge graphs, multi-hop question answering, entity resolution,
conflicting-evidence resolution, memory consolidation, and LLM agents.

**Verification.** Every entry below was checked on 2026-12-25 against the arXiv API (title, full
author list, first-submission year) or Crossref (DOI metadata). Venues are given only where
confirmed by a DOI or the authors' official release; otherwise the arXiv identifier is cited.
Summaries describe each paper's stated contribution and method; "limitations" and "relevance" are
this project's reading, not the authors' claims.

Citation style: IEEE. Numbers match `references` in `docs/research_proposal.md` and the paper draft.

---

## 1. Retrieval-augmented generation

**[1] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis,
W. Yih, T. Rocktäschel, S. Riedel, D. Kiela, "Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks," NeurIPS 2020.** arXiv:2005.11401.
- *Contribution:* combines a parametric seq2seq generator with a non-parametric dense index of
  Wikipedia; retrieval and generation are trained end to end.
- *Method:* DPR retriever + BART generator; marginalises over retrieved passages.
- *Limitations:* the index is a static document collection; there is no notion of facts changing,
  of conflicting passages, or of entities linking documents.
- *Relevance:* the conceptual baseline for System B (vector RAG).

**[2] V. Karpukhin, B. Oğuz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, W. Yih, "Dense Passage
Retrieval for Open-Domain Question Answering," EMNLP 2020.** arXiv:2004.04906.
- *Contribution:* shows that learned dual-encoder retrieval outperforms BM25 for open-domain QA.
- *Method:* BERT question/passage encoders trained with in-batch negatives; inner-product search.
- *Limitations:* single-vector similarity struggles when the answer needs several passages.
- *Relevance:* motivates dense retrieval in System B and its expected weakness on multi-hop questions.

**[3] N. Reimers, I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,"
EMNLP-IJCNLP 2019.** DOI:10.18653/v1/D19-1410.
- *Contribution:* efficient sentence embeddings for semantic similarity search.
- *Relevance:* the embedding family used here (all-MiniLM-L6-v2) for RAG, hybrid retrieval,
  embedding-based consolidation and the semantic-similarity metric.

**[4] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, P. Liang, "Lost in the
Middle: How Language Models Use Long Contexts," TACL 2024.** arXiv:2307.03172.
- *Contribution:* LLM accuracy depends on where relevant information sits in a long context;
  information in the middle is used least.
- *Limitations:* studies reading, not memory maintenance.
- *Relevance:* argues against "just use a long context" (System A) and for compact, selected
  evidence — a motivation for structured memory.

## 2. Graph-based RAG and LLM + knowledge graphs

**[5] D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt, D. Metropolitansky,
R. O. Ness, J. Larson, "From Local to Global: A Graph RAG Approach to Query-Focused
Summarization," 2024.** arXiv:2404.16130.
- *Contribution:* GraphRAG — LLM-extracted entity graph, community detection and pre-generated
  community summaries for global "sense-making" questions.
- *Limitations:* indexing is expensive (LLM extraction over the corpus); the corpus is static, and
  temporal validity and contradiction are not modelled.
- *Relevance:* closest well-known graph-RAG design; this project instead targets an *evolving*
  memory and evaluates point questions, updates and conflicts.

**[6] B. Jiménez Gutiérrez, Y. Shu, Y. Gu, M. Yasunaga, Y. Su, "HippoRAG: Neurobiologically
Inspired Long-Term Memory for Large Language Models," NeurIPS 2024.** arXiv:2405.14831.
- *Contribution:* an open KG built from passages plus Personalized PageRank from query entities,
  inspired by hippocampal indexing theory; strong multi-hop retrieval.
- *Limitations:* no explicit time or conflict handling; relies on LLM-based open IE.
- *Relevance:* the `ppr` graph-scoring option is modelled on this; our ablation compares PPR with
  BFS expansion.

**[7] B. Peng, Y. Zhu, Y. Liu, X. Bo, H. Shi, C. Hong, Y. Zhang, S. Tang, "Graph
Retrieval-Augmented Generation: A Survey," 2024.** arXiv:2408.08921.
- *Contribution:* taxonomy of graph-based indexing, graph-guided retrieval and graph-enhanced
  generation.
- *Relevance:* positions System C as "graph-based indexing + graph-guided retrieval" with textual
  verbalisation of retrieved subgraphs.

**[8] S. Pan, L. Luo, Y. Wang, C. Chen, J. Wang, X. Wu, "Unifying Large Language Models and
Knowledge Graphs: A Roadmap," IEEE TKDE 2024.** arXiv:2306.08302.
- *Contribution:* frames KG-enhanced LLMs, LLM-augmented KGs and synergised LLM+KG systems.
- *Relevance:* System C is a KG-enhanced LLM at inference time with KG construction from dialogue.

**[9] J. Sun, C. Xu, L. Tang, S. Wang, C. Lin, Y. Gong, L. M. Ni, H.-Y. Shum, J. Guo,
"Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph,"
ICLR 2024.** arXiv:2307.07697.
- *Contribution:* the LLM iteratively explores a KG with beam search over relation paths.
- *Limitations:* assumes an existing, curated KG (e.g. Freebase/Wikidata); many LLM calls per query.
- *Relevance:* contrasts with our cheap, non-LLM graph traversal over a KG built from conversation.

**[10] A. Hogan et al., "Knowledge Graphs," ACM Computing Surveys 54(4), 2022.**
DOI:10.1145/3447772.
- *Contribution:* comprehensive survey of KG data models, reification, contextual (including
  temporal) annotation, quality and refinement.
- *Relevance:* our facts are reified edges with validity, provenance and confidence — the
  "contextual knowledge" representation discussed there.

## 3. Long-term memory for LLMs and conversational agents

**[11] C. Packer, S. Wooders, K. Lin, V. Fang, S. G. Patil, I. Stoica, J. E. Gonzalez, "MemGPT:
Towards LLMs as Operating Systems," 2023.** arXiv:2310.08560.
- *Contribution:* virtual-context management: the LLM pages information between a bounded context
  and external storage via function calls.
- *Limitations:* memory is largely unstructured text; correctness depends on the LLM's own
  memory-management decisions.
- *Relevance:* an alternative (agentic, unstructured) memory design; our system makes
  update/conflict policy explicit and testable instead.

**[12] W. Zhong, L. Guo, Q. Gao, H. Ye, Y. Wang, "MemoryBank: Enhancing Large Language Models with
Long-Term Memory," AAAI 2024.** arXiv:2305.10250.
- *Contribution:* stores dialogue memories and summaries with a forgetting/reinforcement schedule
  inspired by the Ebbinghaus curve.
- *Relevance:* precedent for time-dependent memory maintenance; we model *validity* time rather
  than decay.

**[13] J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, M. S. Bernstein, "Generative
Agents: Interactive Simulacra of Human Behavior," UIST 2023.** arXiv:2304.03442.
- *Contribution:* memory stream with retrieval by recency, importance and relevance, plus periodic
  *reflection* that synthesises higher-level memories.
- *Relevance:* reflection is a form of consolidation; ours is narrower (merging redundant facts
  with provenance) but auditable.

**[14] W. Wang, L. Dong, H. Cheng, X. Liu, X. Yan, J. Gao, F. Wei, "Augmenting Language Models with
Long-Term Memory," NeurIPS 2023.** arXiv:2306.07174.
- *Contribution:* LongMem — a frozen backbone with a cached key/value memory and a side network.
- *Relevance:* parametric/latent memory, contrasted with our explicit symbolic memory.

**[15] P. Chhikara, D. Khant, S. Aryan, T. Singh, D. Yadav, "Mem0: Building Production-Ready AI
Agents with Scalable Long-Term Memory," 2025.** arXiv:2504.19413.
- *Contribution:* LLM-driven extraction and ADD/UPDATE/DELETE/NOOP memory operations, plus a graph
  variant; evaluated on LoCoMo.
- *Limitations:* update decisions are delegated to an LLM; DELETE discards history.
- *Relevance:* direct point of comparison for update handling: we keep history (closed intervals)
  and use explicit rules that can be tested without an LLM.

**[16] P. Rasmussen, P. Paliychuk, T. Beauvais, J. Ryan, D. Chalef, "Zep: A Temporal Knowledge
Graph Architecture for Agent Memory," 2025.** arXiv:2501.13956.
- *Contribution:* Graphiti, a bi-temporal knowledge graph for agent memory with edge invalidation,
  evaluated on LongMemEval and a Deep Memory Retrieval benchmark.
- *Limitations:* relies on LLM calls for extraction and invalidation decisions.
- *Relevance:* the closest prior work. Our temporal memory follows the same bi-temporal idea; this
  project does **not** claim novelty for it. What we add is an open, LLM-free reference
  implementation, a cardinality-aware rule set that separates updates from contradictions, and
  controlled ablations of each component.

**[17] Z. Zhang, X. Bo, C. Ma, R. Li, X. Chen, Q. Dai, J. Zhu, Z. Dong, J.-R. Wen, "A Survey on the
Memory Mechanism of Large Language Model based Agents," 2024.** arXiv:2404.13501.
- *Relevance:* taxonomy (memory sources, forms, operations: writing, management, reading) that we
  use to describe the system; it highlights evaluation of memory *management* as under-studied.

**[18] L. Wang et al., "A Survey on Large Language Model based Autonomous Agents," 2023.**
arXiv:2308.11432 (13 authors).
- *Relevance:* places memory as one of the core agent modules (profile, memory, planning, action).

**[19] J. Xu, A. Szlam, J. Weston, "Beyond Goldfish Memory: Long-Term Open-Domain Conversation,"
ACL 2022.** arXiv:2107.07567.
- *Contribution:* the Multi-Session Chat (MSC) dataset; retrieval- and summary-based memory beat
  plain long-context models across sessions.
- *Relevance:* early evidence for external memory in multi-session dialogue.

**[20] X. Xu, Z. Gou, W. Wu, Z.-Y. Niu, H. Wu, H. Wang, S. Wang, "Long Time No See! Open-Domain
Conversation with Long-Term Persona Memory," Findings of ACL 2022.** arXiv:2203.05797.
- *Contribution:* persona memory that is written, updated and read during conversation.
- *Relevance:* explicit memory *updating* in dialogue — the behaviour our Experiment 3 isolates.

## 4. Benchmarks for long-term memory and multi-hop QA

**[21] A. Maharana, D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, Y. Fang, "Evaluating Very
Long-Term Conversational Memory of LLM Agents," ACL 2024.** DOI:10.18653/v1/2024.acl-long.747;
arXiv:2402.17753.
- *Contribution:* LoCoMo — very long multi-session dialogues (the paper reports about 300 turns
  and up to 35 sessions per conversation; the public release used here has 10 conversations) with QA (single-hop, multi-hop, temporal,
  open-domain, adversarial), event summarisation and dialogue generation.
- *Limitations:* small public release; answers are free-form, so exact-match scoring is strict.
- *Relevance:* main real-dialogue benchmark here; its turn-level evidence ids allow LLM-free
  retrieval evaluation.

**[22] D. Wu, H. Wang, W. Yu, Y. Zhang, K.-W. Chang, D. Yu, "LongMemEval: Benchmarking Chat
Assistants on Long-Term Interactive Memory," ICLR 2025.** arXiv:2410.10813.
- *Contribution:* 500 questions over timestamped chat histories testing information extraction,
  multi-session reasoning, temporal reasoning, **knowledge updates** and abstention; turn- and
  session-level evidence labels.
- *Limitations:* the official QA metric uses an LLM judge (GPT-4o), which this project cannot run.
- *Relevance:* we use its official retrieval protocol (session-level recall/NDCG) and report
  knowledge-update questions separately.

**[23] Z. Yang, P. Qi, S. Zhang, Y. Bengio, W. W. Cohen, R. Salakhutdinov, C. D. Manning,
"HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering," EMNLP 2018.**
arXiv:1809.09600.
- *Contribution:* 113k multi-hop questions with supporting-fact annotations; distractor setting
  with 10 paragraphs per question.
- *Relevance:* multi-hop retrieval benchmark (Experiment 2).

**[24] H. Trivedi, N. Balasubramanian, T. Khot, A. Sabharwal, "MuSiQue: Multihop Questions via
Single-hop Question Composition," TACL 2022.** arXiv:2108.00573.
- *Contribution:* multi-hop questions constructed to resist reasoning shortcuts.
- *Relevance:* a harder alternative to HotpotQA; listed as future work.

**[25] H. Trivedi, N. Balasubramanian, T. Khot, A. Sabharwal, "Interleaving Retrieval with
Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions," ACL 2023.**
arXiv:2212.10509.
- *Contribution:* IRCoT — retrieval steps interleaved with chain-of-thought reasoning.
- *Relevance:* an LLM-driven alternative to graph expansion for multi-hop retrieval.

**[26] P. Rajpurkar, J. Zhang, K. Lopyrev, P. Liang, "SQuAD: 100,000+ Questions for Machine
Comprehension of Text," EMNLP 2016.** DOI:10.18653/v1/D16-1264.
- *Relevance:* source of the EM / token-F1 conventions used here and of the reader's training data.

**[27] V. Sanh, L. Debut, J. Chaumond, T. Wolf, "DistilBERT, a distilled version of BERT: smaller,
faster, cheaper and lighter," 2019.** arXiv:1910.01108.
- *Relevance:* the deterministic extractive reader (DistilBERT fine-tuned on SQuAD) shared by all
  systems.

## 5. Temporal knowledge and conflicting evidence

**[28] J. F. Allen, "Maintaining Knowledge about Temporal Intervals," Communications of the ACM
26(11), 1983.** DOI:10.1145/182.358434.
- *Relevance:* interval-based temporal representation; our validity intervals are half-open
  `[valid_from, valid_until)` and overlap tests are Allen-style interval relations.

**[29] S. S. Dasgupta, S. N. Ray, P. Talukdar, "HyTE: Hyperplane-based Temporally aware Knowledge
Graph Embedding," EMNLP 2018.** DOI:10.18653/v1/D18-1225.
- *Relevance:* temporal KG *completion* (embedding time-scoped facts). We do not do completion;
  this marks the boundary between temporal KG reasoning and our symbolic temporal memory.

**[30] X. Yin, J. Han, P. S. Yu, "Truth Discovery with Multiple Conflicting Information Providers
on the Web," IEEE TKDE 20(6), 2008.** DOI:10.1109/TKDE.2007.190745.
- *Contribution:* jointly estimates source trustworthiness and fact truth.
- *Relevance:* our resolution uses a fixed source-reliability prior; learning reliabilities in
  this way is future work.

**[31] X. L. Dong, E. Gabrilovich, G. Heitz, W. Horn, N. Lao, K. Murphy, T. Strohmann, S. Sun,
W. Zhang, "Knowledge Vault: A Web-Scale Approach to Probabilistic Knowledge Fusion," KDD 2014.**
DOI:10.1145/2623330.2623623.
- *Relevance:* probabilistic fusion of noisy extractions; motivates confidence scores and
  provenance on every fact and noisy-OR confidence combination on consolidation.

## 6. Entity resolution

**[32] Y. Li, J. Li, Y. Suhara, A. Doan, W.-C. Tan, "Deep Entity Matching with Pre-Trained Language
Models," PVLDB 2020.** arXiv:2004.00584.
- *Contribution:* Ditto — entity matching as sequence-pair classification with pre-trained LMs.
- *Relevance:* our resolver is deliberately simple (alias index + unique fuzzy/prefix match); a
  learned matcher like Ditto is the natural upgrade.

## 7. Memory consolidation (cognitive inspiration)

**[33] J. L. McClelland, B. L. McNaughton, R. C. O'Reilly, "Why there are complementary learning
systems in the hippocampus and neocortex," Psychological Review 102(3), 1995.**
DOI:10.1037/0033-295X.102.3.419.

**[34] D. Kumaran, D. Hassabis, J. L. McClelland, "What Learning Systems do Intelligent Agents
Need? Complementary Learning Systems Theory Updated," Trends in Cognitive Sciences 20(7), 2016.**
DOI:10.1016/j.tics.2016.05.004.
- *Relevance (33, 34):* fast episodic storage followed by slower consolidation into structured
  knowledge. We use "consolidation" only in a narrow engineering sense (merging redundant episodic
  facts into canonical facts while keeping their episodes as provenance); no claim of cognitive
  plausibility is made.

## 8. Evaluation methodology

**[35] K. Järvelin, J. Kekäläinen, "Cumulated Gain-Based Evaluation of IR Techniques," ACM TOIS
20(4), 2002.** DOI:10.1145/582415.582418. — nDCG.

**[36] G. V. Cormack, C. L. A. Clarke, S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet
and Individual Rank Learning Methods," SIGIR 2009.** DOI:10.1145/1571941.1572114. — RRF, used by
the hybrid retriever.

---

## Synthesis: what is established and where the gap is

*Established* (prior work, not claimed here): dense RAG [1,2]; graph-based indexing and
PPR-based multi-hop retrieval [5,6]; bi-temporal agent memory with edge invalidation [16];
LLM-driven memory update operations [15]; reflection/summary-based consolidation [13];
source-reliability-based truth discovery [30,31]; long-term memory benchmarks [21,22].

*Gap identified by this review* (a reading of the literature above, not a systematic review):

1. Memory systems that handle updates and conflicts [15,16] delegate those decisions to an LLM,
   so the policy is hard to inspect, and their papers report aggregate QA accuracy rather than
   component-level ablations of temporal handling, conflict detection and consolidation.
2. Contradiction handling is rarely evaluated with labels that separate a *genuine conflict*
   from a *legitimate update* or a *multi-valued attribute*; a naive "different value = conflict"
   rule is the implicit baseline.
3. Retrieval quality of graph memory vs. vector RAG on long *conversations* is usually reported
   only through end-to-end LLM accuracy, which mixes retrieval and reading errors.

This project addresses these narrowly: an open, LLM-free implementation with explicit rules, a
labelled synthetic benchmark that separates updates, conflicts and multi-valued facts, component
ablations, and retrieval metrics reported separately from reader accuracy on public benchmarks.
Whether this constitutes a novel *research* contribution depends on a broader survey than this
review; we therefore present it as a reproducible empirical study, not as a new method.
