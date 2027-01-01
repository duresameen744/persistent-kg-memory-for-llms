# Project Handbook: Persistent Knowledge-Graph Memory for LLMs

> **Read this first.** This handbook explains the whole project in one place: what it is, why it
> exists, how it is built and with which tools, how far it has got, what the results mean and what
> can be built next. It also has a viva section. It assumes no earlier conversation or context:
> everything needed is here or in a linked file. Every number below comes from
> [`results/tables/`](../results/tables/) and was produced by the code in this repository.

| | |
|---|---|
| **Title** | Beyond RAG: Evaluating Persistent Knowledge Graph Memory for Long-Term LLM Reasoning |
| **Repository** | https://github.com/duresameen744/persistent-kg-memory-for-llms |
| **Results page** | https://persistent-kg-memory-for-llms.vercel.app (static summary in `site/`, deployed on Vercel; redeploys on every push to `main`) |
| **Author** | duresameen744 (independent research project, not peer-reviewed) |
| **Status (26 Dec 2026)** | Version 0.1.0: implemented, tested (58 tests), evaluated on 4 datasets, documented, published |
| **Language / tooling** | Python 3.11, managed with `uv`; CPU-only; no paid API needed |
| **Licence** | MIT for code and synthetic data; third-party datasets keep their own licences |

## Contents

1. [The project in five sentences](#1-the-project-in-five-sentences)
2. [The problem and why it matters](#2-the-problem-and-why-it-matters)
3. [Research questions and hypotheses](#3-research-questions-and-hypotheses)
4. [What was built: the five systems](#4-what-was-built-the-five-systems)
5. [Technology stack and why each tool was chosen](#5-technology-stack-and-why-each-tool-was-chosen)
6. [Architecture and data flow](#6-architecture-and-data-flow)
7. [Core ideas explained simply](#7-core-ideas-explained-simply)
8. [Code map: what every module does](#8-code-map-what-every-module-does)
9. [Datasets](#9-datasets)
10. [How the evaluation works](#10-how-the-evaluation-works)
11. [Results and what they mean](#11-results-and-what-they-mean)
12. [Worked example: the API in action](#12-worked-example-the-api-in-action)
13. [How to install, run and reproduce](#13-how-to-install-run-and-reproduce)
14. [Project status: done, partial, not done](#14-project-status-done-partial-not-done)
15. [Development history and key decisions](#15-development-history-and-key-decisions)
16. [Limitations](#16-limitations)
17. [What can be built on top](#17-what-can-be-built-on-top)
18. [Viva preparation](#18-viva-preparation)
19. [Glossary](#19-glossary)
20. [Where to find everything](#20-where-to-find-everything)

---

## 1. The project in five sentences

1. AI assistants that talk to people over weeks need a **long-term memory**. The usual way to give
   them one is **vector RAG**: store old text and fetch the passages most similar to the question.
2. Vector RAG does not know that "Ana lives in Porto" and "Ana moved to Berlin" are two versions
   of the **same fact**. It does not notice when two sources **disagree**, and it stores the same
   fact many times.
3. This project builds a **persistent knowledge-graph (KG) memory** that stores facts as
   *subject → predicate → object* edges with **time intervals, sources and confidence**. It adds
   three mechanisms: **temporal versioning**, **contradiction detection** and **consolidation**
   (merging duplicates without losing where they came from).
4. It then compares, under identical conditions, a no-memory baseline, vector RAG, a basic KG and
   the enhanced KG on four datasets: LoCoMo, LongMemEval, HotpotQA and a labelled synthetic
   benchmark. It reports confidence intervals, significance tests, ablations, an efficiency
   study and error analysis.
5. **Finding:** the KG memory clearly wins at *managing changing information*: current values,
   history, conflicts and duplicates. On real free-form text, however, its rule-based fact
   extraction loses information, so plain vector RAG retrieves better. Combining the two (hybrid)
   restores parity with RAG but does not beat it.

## 2. The problem and why it matters

Large language models (LLMs) have no memory between conversations. Applications fake one by
saving past text and adding relevant parts to the prompt. That is **retrieval-augmented
generation (RAG)** [Lewis et al., 2020]. RAG ranks stored passages by embedding similarity to the
question, which works well for "find the passage that talks about X". It struggles in three
situations that long-term memory meets constantly:

| Situation | Example | What vector RAG does |
|---|---|---|
| **Facts change** | Jan: "I live in Porto." June: "I moved to Berlin." Q: "Where does she live now?" | Retrieves both sentences with similar scores; the answer may be the old city |
| **Sources disagree** | HR record: "works at Nimbus Labs"; a friend: "works at Orbital Systems" | Retrieves both and silently picks one; nobody is told there is a conflict |
| **Facts repeat** | The same fact is mentioned in 10 sessions | Stores 10 copies, which wastes context and can crowd out other evidence |
| **Facts chain** | "Alice works at Nimbus" + "Nimbus is in Berlin" → "Which city does Alice work in?" | Each sentence is retrieved on its own similarity; the chain may break |

A **knowledge graph** stores facts as typed relations between entities, so it can represent "the
*current* value of `lives_in` for Ana", "two *conflicting* values of `works_at`" and "a path of two
edges". Systems such as Zep/Graphiti, Mem0, HippoRAG and GraphRAG use graphs for LLM memory.
Most of them hand the update and conflict decisions to an LLM and report a single QA accuracy.
This project asks a narrower, testable question: **with explicit, inspectable rules, which parts
of KG memory actually help, on which kind of data, and at what cost?**

## 3. Research questions and hypotheses

**Main question:** Can a dynamically maintained KG memory improve long-term factual recall,
consistency, knowledge updating and multi-hop reasoning compared with a vanilla LLM and with
conventional vector RAG?

| # | Question | Answer found |
|---|---|---|
| RQ1 | Does graph retrieval improve multi-hop reasoning? | **No** in this implementation: RAG retrieved complete evidence chains more often (HotpotQA recall_all@5 0.70 vs 0.51) |
| RQ2 | Does temporal memory improve handling of changing information? | **Yes** on synthetic data: current-value accuracy 0.61 → 0.90 |
| RQ3 | Does contradiction detection reduce inconsistent answers? | It **detects and flags** conflicts precisely (P 1.00, R 0.90); answer accuracy is unchanged |
| RQ4 | Does consolidation reduce redundancy without hurting recall? | **Yes**: 37% fewer stored facts, accuracy 0.677 → 0.688 |
| RQ5 | What are the computational trade-offs? | Graph lookup is fast, but real-data contexts are larger and end-to-end latency higher |
| RQ6 | When is graph memory better or worse than vector retrieval? | Better on entity-centric statements and state questions; worse on free-form dialogue and prose |

Hypotheses, written down **before** any test-split run
([`research_questions.md`](research_questions.md)):

- **H1** KG beats RAG at retrieving evidence on templated, entity-centric data. **Supported** (synthetic).
- **H2** On free-form dialogue KG-only retrieval is worse than RAG; hybrid recovers most of the gap. **Supported.**
- **H3** Temporal memory improves "current value" questions after updates. **Supported** (synthetic).
- **H4** A cardinality- and time-aware detector is more precise than a naive one. **Supported.**
- **H5** Consolidation cuts stored facts without hurting accuracy. **Supported** (synthetic).

## 4. What was built: the five systems

All systems read the **same memory stream** and answer with the **same reader**, so the only thing
that differs is the memory.

| ID | Name in code | What it remembers | How it retrieves |
|---|---|---|---|
| **A** | `vanilla` | Nothing external: only the most recent history that fits the reader's 512-token input (448 tokens) | none (recency window) |
| **B** | `rag` | Every memory item embedded with all-MiniLM-L6-v2 in an embedded Qdrant collection | cosine top-5 |
| **C0** | `kg_basic` | A knowledge graph; every extracted triple appended, with no temporal, contradiction or consolidation logic | entity linking + graph expansion |
| **C1** | `graph_memory` (reported as "KG enhanced") | The KG plus the three contributions | entity linking + expansion + temporal routing |
| **C2** | `kg_hybrid` | Same as C1, plus the vector index | graph ranking fused with vector ranking (RRF) |

**The three contributions in C1:**

1. **Temporal memory.** Each fact has `valid_from`, `valid_until` (true in the world) and
   `recorded_at` (when the system learned it); this is called *bi-temporal*. An update *closes* the
   old fact instead of deleting it, so both "now" and "before" can be answered.
2. **Contradiction detection.** A rule table decides whether a new value is a *duplicate*,
   *compatible*, an *update* or a *conflict*. Conflicts create a **contradiction record**, flag
   both facts and name a *preferred* fact with a transparent rule. Nothing is silently discarded.
3. **Consolidation.** Restatements of an open fact are merged into one fact whose provenance lists
   every source, and confidence is combined with noisy-OR. A batch pass also merges near-identical
   facts about the same entity pair using embeddings. Merged facts are kept with
   `status=merged`, never deleted.

## 5. Technology stack and why each tool was chosen

| Tool (version used) | Role | Why this choice |
|---|---|---|
| **Python 3.11.9** | Language | Ecosystem for NLP and ML |
| **uv 0.14** | Environments, dependencies, lock file (`uv.lock`) | Fast and reproducible; required by the project brief |
| **NetworkX 3.6** (`MultiDiGraph`) | Graph store | Pure Python, no server, inspectable; behind an interface so Neo4j can replace it |
| **Qdrant client 1.21** (embedded, in-memory) | Vector store for RAG | A real vector database API without running a server |
| **Sentence-Transformers 6.3** + `all-MiniLM-L6-v2` | Embeddings | Small (22M parameters) and fast on CPU; the standard baseline embedder |
| **spaCy 3.8** + `en_core_web_sm` | NER, noun chunks, dependency parses for extraction | Fast CPU pipeline, deterministic |
| **Hugging Face Transformers 5.27** + `distilbert-base-cased-distilled-squad` | Extractive answer reader | Deterministic, CPU-only, no API key; same reader for every system |
| **PyTorch 2.16 (CPU)** | Backend for the models | No GPU was available |
| **FastAPI 0.168 + Pydantic 2.14** | REST API and typed data models | Typed, validated, self-documenting (`/docs`) |
| **Pandas 3.1, Matplotlib 3.11** | Result tables and figures | Standard analysis stack |
| **Pytest, Ruff** | 58 tests; lint and format | Quality gates before every commit |
| **Git + GitHub** | Version control and publication | Full history on `main` |

**LLM adapter.** `llm/provider.py` supports `extractive` (default), `mock` (tests only, never
reported), `openai_compatible` (OpenAI, Groq, OpenRouter, Together, vLLM, Ollama) and `hf_local`
(a local chat model). Keys come from `.env` (template: `.env.example`); none are in code.
**The reported results use only the extractive reader.**

**Hardware for all results:** Intel i5-5300U (2 cores, 4 threads), 7.9 GB RAM, no GPU, Windows 10.

## 6. Architecture and data flow

```mermaid
flowchart LR
    subgraph Write path
        I[Memory item<br/>text + time + source + speaker] --> X[FactExtractor<br/>coreference, patterns,<br/>dependency triples]
        X --> E[EntityManager<br/>resolve names to entities]
        E --> M[MemoryManager]
        M --> T[TemporalMemory<br/>close old intervals]
        M --> C[ContradictionDetector<br/>duplicate / compatible / update / conflict]
        M --> K[MemoryConsolidator<br/>merge + provenance]
        T & C & K --> G[(GraphStore<br/>NetworkX, JSON persistence)]
        I --> V[(Qdrant vectors<br/>RAG and hybrid)]
    end
    subgraph Read path
        Q[Question] --> TI[Temporal intent<br/>current / history / when / as_of]
        Q --> L[Entity linking<br/>IDF-weighted]
        L --> GR[Graph expansion<br/>BFS with decay or PPR]
        GR --> R[Rank facts and items]
        V -. hybrid RRF .-> R
        TI --> R
        R --> CTX[Context: facts with validity + source sentences]
        CTX --> RD[Reader<br/>extractive or generative]
        RD --> A[Answer + evidence + conflict flag]
    end
    G --> L
```

**Write path, step by step** (`memory/memory_manager.py`):

1. **Extract.** First-person pronouns become the speaker's name ("I moved" → "Ana Ruiz moved").
   Sentence-initial He/She becomes the last person mentioned. Regex patterns built from the
   predicate schema find schema facts. For sentences the patterns miss, spaCy dependency parses
   yield open subject-verb-object triples (for example `go_to`). Explicit years ("since 2019") set
   the time.
2. **Resolve entities.** Names are normalised and matched against an alias index, so "Ana" and
   "Ana Ruiz" become one node when the match is unambiguous. Named entities and salient noun
   chunks ("pottery class") both become nodes.
3. **Integrate each candidate fact:**
   - Consolidation on: if an open fact has the same subject, predicate and object, merge into it.
   - Contradiction on: compare it with the open facts for the same subject and predicate, and
     classify the relation (rules in section 7).
   - Temporal on: an *update* closes the old fact (`valid_until` set, `status=superseded`,
     `superseded_by` set).
   - A *conflict* creates a contradiction record and marks both facts `conflicted`.
4. **Store.** Facts are edges between entity nodes. Every entity also links to the memory items
   that mention it (`mention` edges), so source sentences can be shown as evidence.

**Read path, step by step** (`pipelines/graph_memory_pipeline.py`, `graph/graph_retriever.py`):

1. **Temporal intent.** Regex rules route the question to *current* (default), *history*
   ("before", "used to", "previously"), *when* ("When did…") or *as_of* (an explicit date).
2. **Entity linking.** Question n-grams and spaCy mentions are looked up in the alias index. Each
   seed is weighted by inverse document frequency, so the two speakers of a conversation, who
   appear everywhere, count for little.
3. **Expansion.** Breadth-first search over fact edges with a 0.5 decay per hop (max 2 hops), or
   Personalized PageRank (`graph_scoring: ppr`, HippoRAG style).
4. **Ranking.** Facts are scored by their endpoints, with a boost when the question names their
   predicate. Facts that are wrong for the intent are filtered: a superseded value is not "current".
   For *current* questions, source sentences of superseded values are moved to the bottom and kept
   out of the context. Memory items are ranked by the entities they mention.
5. **Hybrid (C2).** The graph item ranking and the vector ranking are fused with Reciprocal Rank
   Fusion, `score = Σ 1/(60 + rank)`.
6. **Context.** Up to 8 facts, written out with validity ("Ana Ruiz lives in Berlin (since
   2024-06-02; current)"), plus the top-5 source sentences. Contradiction notes are added when a
   conflicted fact is used.
7. **Answer.** The reader returns an answer, the evidence ids and a `conflict_flagged` flag.

The **graph store is behind an abstract interface** (`GraphStore` in `graph/graph_store.py`). A
Neo4j backend means implementing that class; extraction, memory and retrieval code stay unchanged.

## 7. Core ideas explained simply

**Fact.** One edge: `Ana Ruiz —lives_in→ Berlin`, with `valid_from`, `valid_until`, `recorded_at`,
`source`, `confidence`, `evidence` (the sentence), `status` (active / superseded / conflicted /
merged) and a `provenance` list of every item that asserted it.

**Predicate cardinality** (`core/predicates.py`). There are 11 schema predicates, each declaring
how many values it may have at once:

| Cardinality | Predicates | Meaning |
|---|---|---|
| functional (one value at a time) | `lives_in`, `works_at`, `located_in`, `reports_to`, `married_to` | A new value is either an update or a conflict |
| immutable (one value forever) | `born_in` | A second value is always a conflict |
| multi (many values) | `sibling_of`, `friend_of`, `speaks`, `enjoys`, `studied_at`, and every open predicate | Never a conflict |

**Contradiction rules** (`memory/contradiction_detector.py`). For a new fact against an existing
open fact with the same subject and predicate but a different object:

1. Same object → **duplicate** (handled by consolidation).
2. Multi-valued predicate → **compatible**.
3. Immutable predicate → **conflict**.
4. Functional predicate, and the new statement is in the past tense ("used to live in") →
   **compatible**.
5. The old fact had already ended before the new one starts → **compatible**.
6. The wording signals a change ("moved to", "joined") → **update**.
7. Otherwise, look at the time since the old fact was **last asserted**. Within the conflict
   window (7 days by default) → **conflict**; beyond it → **update** (an implicit change).

When there is a conflict, the **preferred fact** is the one with the highest *source
reliability × confidence*, with ties going to the most recent. Reliabilities are configured (for
example `hr_record: 0.95`; default 0.7). Both facts stay in memory, both are flagged, and the
record states the reason in words. The **naive detector** used in the ablation flags *any* two
different open values as a conflict.

**Noisy-OR.** When several sources state the same fact, the combined confidence is
`1 − Π(1 − cᵢ)`. Two sources at 0.9 each give 0.99.

**IDF-weighted entity linking.** Entities that appear in many memory items are uninformative, so
their weight is `log(N / df)`.

**Reciprocal Rank Fusion (RRF).** It combines two rankings without calibrating their scores: an
item ranked well in either list rises.

**Extractive reader.** A DistilBERT model fine-tuned on SQuAD selects a **span** of the given
context as the answer, over 512-token windows with a 128-token stride. It cannot write new text,
add things up or compose two facts. This is the main reason absolute scores on real data are low.

## 8. Code map: what every module does

About 4,800 lines in `src/`, 920 in `experiments/` and `scripts/`, and 710 in `tests/`.

| Path | Purpose |
|---|---|
| `src/kg_memory/core/schemas.py` | Pydantic models: `MemoryItem`, `Entity`, `Fact`, `Provenance`, `Contradiction`, `QAExample`, `Episode`, `RetrievedEvidence`, `Answer` |
| `core/config.py` | Layered YAML configs (`configs/default.yaml` + system file + overrides) → typed `SystemConfig` |
| `core/predicates.py` | Predicate schema: cardinality, paraphrase patterns, verb lemmas |
| `core/exceptions.py` | Project exception types |
| `extraction/entity_extractor.py` | spaCy NER + noun-chunk concepts; name normalisation |
| `extraction/relation_extractor.py` | `PatternRelationExtractor`, `DependencyRelationExtractor`, `LLMRelationExtractor`, first-person coreference |
| `extraction/fact_extractor.py` | Runs the extractors per item; resolves He/She; explicit years |
| `graph/graph_store.py` | `GraphStore` interface + `NetworkXGraphStore` (JSON persistence) |
| `graph/entity_manager.py` | Entity resolution, aliases, keeps the cased form of names |
| `graph/relationship_manager.py` | Adds, closes and queries fact edges |
| `graph/graph_retriever.py` | Entity linking, BFS/PPR expansion, fact and item ranking |
| `memory/temporal_memory.py` | Bi-temporal operations; `classify_temporal_intent` |
| `memory/contradiction_detector.py` | The rule table; contradiction records; preferred-fact choice |
| `memory/memory_consolidator.py` | Online exact merge, batch semantic merge, noisy-OR |
| `memory/memory_manager.py` | Write path; the switches the ablations flip |
| `retrieval/vector_retriever.py` | Embedder + Qdrant index (RAG) |
| `retrieval/hybrid_retriever.py` | Reciprocal Rank Fusion |
| `llm/provider.py` | Readers and LLM clients (extractive, mock, OpenAI-compatible, HF local) |
| `llm/prompt_templates.py` | Prompts for generative readers and the LLM extractor |
| `pipelines/vanilla_pipeline.py`, `rag_pipeline.py`, `graph_memory_pipeline.py` | Systems A, B, C0/C1/C2 behind one `MemoryPipeline` interface |
| `data/base.py`, `data/benchmarks.py`, `data/synthetic.py` | Episode format, converters for LoCoMo / LongMemEval / HotpotQA, synthetic generator, seeded stratified subset |
| `evaluation/metrics.py` | EM, F1, contains, Recall/Precision/Hit@k, recall_all@k, MRR, nDCG, bootstrap CI, paired bootstrap |
| `evaluation/evaluator.py` | Runs a system over episodes; per-question and per-episode records; run metadata |
| `evaluation/error_analysis.py` | Outcome categories (retrieval miss, reader error, ...) |
| `evaluation/runner.py` | `run_systems()`, shared by all experiment scripts |
| `api/main.py` | FastAPI service (endpoints in section 12) |
| `experiments/run_baselines.py` | Systems A and B on chosen datasets |
| `experiments/run_graph_memory.py` | Systems C0, C1, C2 |
| `experiments/run_ablation.py` | 12 ablation variants on synthetic |
| `experiments/run_efficiency.py` | Scaling study (ingest, latency, memory, stored units) |
| `experiments/compare_results.py` | All tables, figures, significance tests and error analysis |
| `scripts/prepare_data.py` | Downloads and verifies (SHA-256) the benchmarks, converts them to `data/processed/` |
| `scripts/generate_synthetic_data.py` | Writes the synthetic dev and test splits |
| `scripts/validate_environment.py` | Prints versions and hardware; `--download-models` caches models |
| `scripts/run_all_experiments.sh` | Runs everything in order |
| `configs/*.yaml` | `default`, `vanilla`, `rag`, `kg_basic`, `graph_memory`, `kg_hybrid` |
| `tests/` | 58 tests: unit (extraction, graph, memory, LLM/data), integration (API + pipelines), evaluation (metrics) |
| `notebooks/exploratory_analysis.ipynb` | Dataset statistics and result tables |

## 9. Datasets

| Dataset | What it is | Licence | Used here |
|---|---|---|---|
| **LoCoMo** (Maharana et al., ACL 2024) | 10 very long two-person conversations (~300 turns, many sessions each) with QA | CC BY-NC 4.0 | All 10 conversations, categories 1–4, **1,540 questions**; adversarial category 5 excluded (no gold answer) |
| **LongMemEval_S cleaned** (Wu et al., ICLR 2025) | Chat histories of ~50 sessions (~115k tokens) per question; 6 question types | MIT | 60 prepared (10 per type, seed 42); **15 evaluated** (2–3 per type, seed 42) because of CPU time |
| **HotpotQA distractor** (Yang et al., EMNLP 2018) | Multi-hop Wikipedia questions, 10 paragraphs each | CC BY-SA 4.0 | **300** dev questions (seed 42) for test, 100 others as a tuning slice |
| **Synthetic "SynthMem"** (this repo) | Fictional people with a known timeline: moves, job changes, planted conflicts, paraphrased duplicates, 2-hop chains | MIT | Test: 10 episodes, 2,622 items, **458 questions**; separate dev split for development |

Raw files are downloaded by `scripts/prepare_data.py` into `data/raw/`, checked against SHA-256
hashes and never committed. About 15% of synthetic statements use paraphrases that the extractor
was **not** written for, so extraction can fail there too. Details are in
[`dataset_documentation.md`](dataset_documentation.md).

**Data hygiene:** development and tuning used only the synthetic dev split and the HotpotQA tune
slice. LoCoMo and LongMemEval are test-only and were run once, after the code was frozen.

## 10. How the evaluation works

**Episodes.** Each dataset becomes a list of *episodes*: a memory stream of timestamped items,
plus questions asked after the whole stream is ingested. Every system starts empty for each
episode.

**Metrics** ([`evaluation_metrics.md`](evaluation_metrics.md)):

- **Answer:** accuracy as *contains* (the normalised gold answer appears in the output; primary),
  exact match, token F1, embedding similarity, evidence-supported accuracy.
- **Retrieval** (against gold evidence item ids): Hit@k, Recall@k, Precision@k, **recall_all@k**
  (every gold item retrieved, which matters for multi-hop), MRR, nDCG@k, and LongMemEval
  session-level recall.
- **Memory:** accuracy on current, historical and change-date questions; conflict-flag recall;
  false-conflict rate on legitimate updates; detector precision and recall; stored facts per
  distinct gold fact.
- **Efficiency:** ingest time per item, retrieval latency, peak memory allocation, context tokens,
  stored units.

**Statistics.** 95% bootstrap confidence intervals over questions, and paired bootstrap tests of
every system against RAG on the same questions. There is no multiple-comparison correction, so a
p-value near 0.05 is weak evidence.

**Experiments.**

| # | Experiment | Data |
|---|---|---|
| 1 | Long-term recall | synthetic `recall`, LoCoMo single-hop, LongMemEval single-session |
| 2 | Multi-hop reasoning | synthetic `multi_hop`, HotpotQA, LoCoMo multi-hop, LongMemEval multi-session |
| 3 | Knowledge updating | synthetic temporal categories, LongMemEval knowledge-update |
| 4 | Contradiction handling | synthetic planted contradictions; naive-detector ablation |
| 5 | Consolidation | synthetic duplicates; minus-consolidation ablation |
| 6 | Efficiency | scaling run with synthetic episodes of 10, 30, 60 and 120 sessions (16 people) |

**Ablations** (12 variants of C1): `minus_temporal`, `minus_contradiction`,
`minus_consolidation`, `basic_overwrite`, `naive_detector`, conflict windows of 1, 30 and 90 days,
`hops_1`, `ppr_scoring`, `facts_only_context`, plus the full system.

## 11. Results and what they mean

**Accuracy** (95% CI in [`results/tables/`](../results/tables/)):

| Dataset (questions) | Vanilla | RAG | KG basic | KG enhanced | KG hybrid |
|---|---|---|---|---|---|
| Synthetic (458) | 0.162 | 0.474 | 0.622 | 0.688 | **0.697** |
| HotpotQA (300) | 0.163 | **0.307** | 0.260 | 0.260 | 0.257 |
| LoCoMo (1,540) | 0.006 | **0.090** | 0.044 | 0.032 | 0.085 |
| LongMemEval (15, indicative only) | 0.067 | 0.067 | 0.133 | 0.133 | 0.067 |

**Retrieval, Hit@5:** synthetic RAG 0.747 vs KG basic 0.956; HotpotQA 0.980 vs 0.953;
LoCoMo 0.456 vs 0.225 (hybrid 0.447); LongMemEval 0.733 vs 0.200 (hybrid 0.667).

**Memory behaviour (synthetic):**

| Measure | RAG | KG basic | KG enhanced |
|---|---|---|---|
| Current value after an update (70 q) | 0.214 | 0.614 | **0.900** |
| Previous value (70 q) | 0.629 | 0.771 | **0.900** |
| When the change happened (50 q) | 0.440 | 0.500 | 0.520 |
| Contradiction detector precision / recall | – | – | **1.00 / 0.90** (27 of 30, 0 false flags) |
| Facts stored for 920 distinct gold facts | – | 2,554 | **1,610** (−37%) |

**Ablations (synthetic, full system accuracy 0.688):**
- Without temporal memory, current-value accuracy is 0.529.
- Overwriting instead of versioning cuts historical accuracy to 0.157.
- A naive detector has precision 0.26 and flags half of all legitimate updates; accuracy falls to
  0.559.
- Without consolidation, 2,554 facts are stored and accuracy is 0.677.
- PPR scoring gives 0.701 and facts-only context 0.712.
- Conflict windows from 1 to 90 days make no difference on this data.

**Cost:**
- In the scaling run without the reader (563 items), the enhanced KG ingests at 8.8 ms per item vs
  9.5 for RAG, retrieves in 12.5 ms vs 17.8 ms (median), and stores 254 units vs 563.
- On real data, KG contexts are about twice as large (LongMemEval 2,139 vs 1,112 tokens), and
  end-to-end time per question is higher (LoCoMo 0.71 s vs 0.30 s; hybrid 1.21 s).

**What it means, in plain words:**

1. **The memory logic works and can be measured.** When facts are extracted correctly, versioning
   answers "now" and "before" questions that similarity search confuses. RAG is even worse than
   no memory on "current value" questions (0.21 vs 0.33). Rule-based conflict detection is
   precise, and merging saves storage.
2. **Extraction is the weak link.** Rule-based extraction turns little of a free-form conversation
   into schema facts: on LoCoMo, 92.5% of KG-enhanced answers are retrieval misses. Wherever the
   text does not look like "X lives in Y", vector search over raw sentences finds more.
3. **The graph did not help multi-hop answers.** The reader can only copy one span, so even when
   both hops are retrieved it cannot combine them. Multi-hop accuracy stayed below 0.2 for every
   system.
4. **Practical design lesson:** use the vector index as the *recall layer* and the KG as a *state
   layer* (what is true now, what changed when, what is disputed). Hybrid fusion does exactly
   that, at extra latency.
5. **These are honest negative results**, consistent with the hypotheses written before testing.
   The synthetic benchmark favours the KG by design, and the docs say so everywhere.

Full analysis: [`results_analysis.md`](results_analysis.md). Figures:
[`results/figures/`](../results/figures/).

## 12. Worked example: the API in action

Start the service with `uv run uvicorn kg_memory.api.main:app` and open
`http://127.0.0.1:8000/docs`. The following is a **real session**, recorded from the service:

| Step | Request | Result |
|---|---|---|
| 1 | `POST /memory/add` "Ana Ruiz lives in Porto." (2024-01-10, source `chat:Ana`) | Fact `Ana Ruiz —lives_in→ Porto`, active |
| 2 | `POST /memory/add` "I moved to Berlin last month." (2024-06-02, speaker Ana Ruiz) | "I" resolved to Ana Ruiz; `lives_in Berlin` with assertion `change`; the Porto fact is **closed** (superseded) |
| 3 | `POST /memory/add` "Ana Ruiz works at Nimbus Labs." (2024-06-03 10:00, `hr_record`) | `works_at Nimbus Labs` |
| 4 | `POST /memory/add` "Ana Ruiz works at Orbital Systems." (2024-06-03 15:00, `chat:Ben`) | Same functional predicate, 5 hours apart → **conflict** |
| 5 | `POST /memory/query` "Where does Ana Ruiz live now?" | **Berlin** |
| 6 | `POST /memory/query` "Where did Ana Ruiz live before?" | **Porto** |
| 7 | `POST /memory/query` "Where does Ana Ruiz work?" | "Orbital Systems", **`conflict_flagged: true`**, with the note "Conflicting information about Ana Ruiz (works at): Nimbus Labs vs. Orbital Systems." |
| 8 | `GET /memory/contradictions` | Record: values Nimbus Labs / Orbital Systems; reason "functional predicate 'works_at' has two values ('Nimbus Labs' from hr_record, 'Orbital Systems' from chat:Ben) asserted within 7 days"; preferred = Nimbus Labs (higher source reliability) |
| 9 | `GET /memory/history/{entity_id}` | Porto (2024-01-10 → 2024-06-02, superseded), Berlin (active), both employers (conflicted) |
| 10 | Unknown entity id / empty question | 404 / 422 |

Step 7 is a useful viva talking point. The memory **knows** the preferred employer is Nimbus Labs
and **flags** the conflict, but the extractive reader copied the other span. The memory layer did
its job; the reader is the weak part. A generative reader could be told to prefer the
recommended fact.

**All endpoints:** `GET /health`, `POST /memory/add`, `POST /memory/entities`,
`GET /memory/entities`, `POST /memory/retrieve`, `POST /memory/query`, `GET /memory/graph`,
`GET /memory/history/{entity_id}`, `POST /memory/consolidate`, `GET /memory/contradictions`,
`POST /memory/compare` (runs RAG and KG on the same question), `POST /evaluate/run` (a small
synthetic evaluation), `GET /evaluate/results`.

**Security:** there are no secrets in responses and no raw graph query language is exposed. Every
list endpoint has a bounded `limit`, and inputs are length-validated with Pydantic.

## 13. How to install, run and reproduce

```powershell
# 1. Get the code (needs Python 3.11 and uv: https://docs.astral.sh/uv/)
git clone https://github.com/duresameen744/persistent-kg-memory-for-llms.git
cd persistent-kg-memory-for-llms
uv sync                                                   # creates .venv from uv.lock (includes the spaCy model)
uv run python scripts/validate_environment.py --download-models

# 2. Check it works (no network or API key needed)
uv run pytest                                             # 58 tests
uv run ruff check .

# 3. Use it
uv run uvicorn kg_memory.api.main:app                     # http://127.0.0.1:8000/docs

# 4. Data
uv run python scripts/prepare_data.py                     # LoCoMo, LongMemEval, HotpotQA (verified)
uv run python scripts/generate_synthetic_data.py

# 5. Experiments (bash; several hours on a laptop CPU)
bash scripts/run_all_experiments.sh
uv run python experiments/compare_results.py              # tables + figures
```

**Measured run times on the i5-5300U laptop** (seconds per system, including ingestion):

| Dataset | Vanilla | RAG | KG basic | KG enhanced | KG hybrid |
|---|---|---|---|---|---|
| Synthetic (458 q) | 277 | 108 | 168 | 200 | 231 |
| HotpotQA (300 q) | 145 | 607 | 580 | 606 | 864 |
| LoCoMo (1,540 q) | 849 | 565 | 831 | 1,187 | 2,061 |
| LongMemEval (15 q) | 10 | 443 | 746 | 688 | 1,271 |

The ablations take 2–5 minutes per variant. The full suite took about 6.5 hours. The 15
LongMemEval questions took 53 minutes for all five systems, so all 60 prepared questions (omit
`--sample longmemeval=15`) should take about 3.5 hours.

**Using a real LLM instead of the extractive reader:** copy `.env.example` to `.env` and set
`LLM_PROVIDER=openai_compatible`, `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY` (or point
`LLM_BASE_URL` at a local Ollama server, `http://localhost:11434/v1`). Results from a different
reader must be reported separately.

## 14. Project status: done, partial, not done

| Area | Status | Notes |
|---|---|---|
| Systems A, B, C0, C1, C2 | ✅ Done | Same interface, same reader |
| Temporal memory, contradiction detection, consolidation | ✅ Done | Switchable for ablation |
| FastAPI service with typed models | ✅ Done | 13 endpoints, input limits, error codes |
| Dataset preparation with checksums | ✅ Done | LoCoMo, LongMemEval, HotpotQA + synthetic generator |
| Evaluation framework, metrics, statistics | ✅ Done | CIs, paired tests, error categories, failure cases |
| Experiments 1–6 + 12 ablations | ✅ Done | Synthetic, HotpotQA and LoCoMo in full |
| Tests and lint | ✅ Done | 58 tests pass, Ruff clean |
| Documentation | ✅ Done | README, 12 docs, paper draft, notebook, CITATION.cff, CONTRIBUTING.md |
| Published on GitHub | ✅ Done | Public, MIT |
| LongMemEval | ⚠️ Partial | 15 of 60 prepared questions evaluated (CPU time) |
| Generative LLM reader | ⚠️ Implemented, not evaluated | Adapter exists; no API key or GPU was available |
| LLM-based relation extraction | ⚠️ Implemented, not evaluated | `LLMRelationExtractor` needs a generative provider |
| Neo4j backend | ⚠️ Interface ready, not implemented | Implement `GraphStore` |
| LongMemEval official LLM-judge metric | ❌ Not done | Needs an LLM judge |
| Human evaluation, multiple seeds for the synthetic generator | ❌ Not done | |
| Peer review / paper submission | ❌ Not done | `paper/paper.md` is a draft with real numbers |

## 15. Development history and key decisions

The project was built and evaluated between 25 and 26 December 2026 with AI-assisted development
(Claude Code); the commits carry a co-author line. The author directed the work, and this
handbook exists so that every part can be understood and defended without that assistance.

| Commit | What it added |
|---|---|
| `2f36ee8` | Project skeleton with uv |
| `b064ccf` | KG storage and fact extraction |
| `0bded91` | Temporal memory |
| `d4dc118` | Contradiction detection |
| `792f981` | Consolidation and memory manager |
| `c29ff2c` | Vanilla and RAG baselines |
| `d0afbd6` | Graph retrieval |
| `dddc766` | Evaluation framework |
| `ee8af51` | Tests and FastAPI service |
| `ac9513d` | Two bug fixes found before the test runs (see below) |
| `85fff9c` | Seeded stratified subset option; clearer figures |
| `9944625` | All documentation and the results |
| `759a8dd` | Standard MIT licence text |

**Decisions worth knowing:**

- **Extractive reader instead of an LLM.** No API key or GPU was available, and the brief forbade
  depending on paid APIs. A deterministic reader also makes every run exactly reproducible and
  isolates the effect of the memory. The cost is low absolute accuracy on free-form questions.
- **Rule-based extraction** keeps the system inspectable and free. It is also the main reason the
  KG underperforms on real text, which is itself a finding.
- **Rules instead of an LLM for conflicts** make every decision explainable: the record states why
  it fired, and nothing is discarded.
- **A synthetic benchmark** was needed because public benchmarks have no gold labels for updates,
  conflicts and duplicates. It is clearly labelled, and its bias towards the KG is stated.
- **Hypotheses were written before the test runs,** and test sets were never used for tuning.
- **Two bugs found and fixed before the test runs** (commit `ac9513d`), both while recording API
  examples:
  1. A lower-cased noun-chunk concept could create an entity before NER saw the proper name
     ("ana ruiz"), which made the cased reader ignore its facts.
  2. Source sentences of superseded values still reached the reader for "now" questions.
  All reported results come from code after these fixes.
- **LongMemEval was cut to 15 questions.** Each question carries its own ~115k-token history.
  Before the run, the full 60 were estimated at 10–14 hours; that estimate turned out too high.
  The 15 took 53 minutes for all five systems, so the full 60 would take about 3.5 hours, and
  running them is the cheapest improvement available. The 15 were chosen by a seeded stratified
  sample (2–3 per type), so they are reproducible, and the results are labelled "indicative".
- **The run had to be restarted once** because the app was closed during the ablations. Results
  are saved per run, and all reported numbers come from complete runs.

## 16. Limitations

The most important ones; the full list is in [`limitations.md`](limitations.md):

1. **No generative LLM was evaluated.** The ranking of systems could change with a reader that
   can reason over evidence.
2. **Rule-based extraction** has 11 predicates and no full coreference resolution, so it is lossy
   on real text.
3. **The synthetic benchmark matches the extractor's schema.** It shows the memory logic works
   when extraction succeeds, not that KG memory is better in general.
4. **LongMemEval used 15 questions**, so its accuracy intervals are very wide.
5. **LoCoMo has only 10 conversations**, so questions are correlated and the intervals are
   optimistic.
6. **String-match accuracy** under-counts correct free-form answers.
7. **No multiple-comparison correction** was applied.
8. **One machine, one seed per synthetic split.** Latency numbers depend on hardware.
9. **The conflict window could not be tuned:** the synthetic data is insensitive to it.

## 17. What can be built on top

Ordered roughly from most to least valuable for the research question:

1. **Generative reader.** Set `LLM_PROVIDER=openai_compatible` or use a local model through
   Ollama, rerun `run_baselines.py` and `run_graph_memory.py` with a `--tag`, and compare. This
   tests whether the KG's state information helps a model that can reason, and whether it fixes
   the "preferred fact" problem from the API example.
2. **LLM-based extraction.** Set `memory.extractor` to use `LLMRelationExtractor`, for which the
   code and the JSON parsing already exist. Compare its extraction coverage on LoCoMo with the
   rule-based extractor. This attacks the main weakness found.
3. **Full LongMemEval** (run without `--sample`; about 3.5 hours on the laptop), then add its
   official LLM-judge metric.
4. **A learned conflict classifier.** Collect cases where the rules decide update vs conflict,
   label them, and train a small classifier on the same features (cardinality, time gap, wording,
   source reliability).
5. **Neo4j backend.** Implement `GraphStore` with the Neo4j Python driver, and keep the API's
   rule of not exposing a raw query language.
6. **Better coreference and entity resolution**, for example a neural coreference model before
   extraction, or embedding-based alias matching.
7. **Multi-seed synthetic benchmark** and harder variants: more paraphrases outside the lexicon,
   longer chains, noisy timestamps.
8. **Learned or adaptive routing** that decides per question whether to trust the graph or the
   vector index, instead of always fusing.
9. **A user-facing demo:** a small web UI over the API that shows the graph, the history timeline
   and the open contradictions.
10. **Paper submission:** finish `paper/paper.md` with results from items 1–3, then submit to a
    workshop on LLM memory or knowledge graphs.

## 18. Viva preparation

### Key numbers to remember

- 5 systems, 4 datasets, 2,313 test questions in total (458 + 300 + 1,540 + 15), 12 ablations,
  58 tests.
- Synthetic accuracy: RAG 0.474 → KG enhanced 0.688. "Current value": RAG 0.214 → KG 0.900.
- Detector precision / recall 1.00 / 0.90 vs naive 0.26 / 0.97; 37% fewer facts stored.
- Real data: LoCoMo Hit@5 RAG 0.456 vs KG 0.179–0.225, hybrid 0.447; HotpotQA all-hop recall
  RAG 0.70 vs KG 0.51.

### Likely questions and strong answers

**Q: What is the contribution of this work?**
A: An open, reproducible comparison of KG memory and vector RAG under one reader. It includes
three explicit, inspectable memory mechanisms: bi-temporal versioning, a rule-based contradiction
detector and provenance-preserving consolidation, each measured on its own through ablations. The
main finding is that KG memory's advantage lies in *managing state*, and that extraction quality
decides whether it appears on real text. I do not claim bi-temporal memory is new; Zep/Graphiti
uses it. What is new is the controlled, ablated evaluation and the transparent rule set.

**Q: Why should we believe the synthetic results?**
A: Only as evidence that the memory logic works when extraction succeeds. The generator uses the
extractor's predicates, which is why I also report real datasets where the KG loses. The synthetic
data has 15% held-out paraphrases, separate dev and test seeds, and was never used for tuning on
the test split.

**Q: Your KG loses to RAG on real data. Isn't the project a failure?**
A: No. The hypotheses predicted it (H2) before the test runs, and the error analysis explains it:
on LoCoMo, 92.5% of KG-enhanced answers are retrieval misses because conversation is not written
as "X works at Y". That points to where effort should go (extraction), and the hybrid shows the
two can be combined without losing RAG's recall. A negative result with a clear cause is a valid
research outcome.

**Q: Why not use GPT or another LLM?**
A: No API key or GPU was available, and the brief required that basic tests not depend on paid
APIs. A deterministic extractive reader also gives exactly reproducible results and isolates the
memory effect. The generative adapter is implemented; evaluating it is the first item of future
work.

**Q: How do you tell an update from a contradiction?**
A: By the predicate's cardinality, the wording and time. Multi-valued predicates never conflict.
`born_in` with two values always does. For functional predicates, change verbs such as "moved to"
mean an update. Otherwise two values asserted within 7 days of the old fact's last mention form a
conflict, and a later restatement counts as an implicit update. The naive alternative flags half
of all real updates as conflicts; mine flags none on the synthetic test split.

**Q: What happens to a conflict? Do you delete one value?**
A: Never. Both facts are kept and marked `conflicted`, and a contradiction record stores the
values, the reason in words and a *preferred* fact (source reliability × confidence, then
recency). Answers that use the fact carry a conflict flag and a note.

**Q: What is bi-temporal and why does it matter?**
A: Two time axes: when a fact was true in the world (`valid_from` / `valid_until`) and when the
system learned it (`recorded_at`). Closing the old interval instead of overwriting lets the system
answer "now", "before" and "when did it change". Ablation: overwriting drops historical accuracy
from 0.90 to 0.16.

**Q: How is consolidation different from deduplication?**
A: Deduplication would drop copies. Consolidation keeps one canonical fact but **appends the
provenance** of every restatement and raises confidence with noisy-OR. Semantically equivalent
facts merged in batch keep `status=merged` and point to their canonical fact, so nothing is lost
and every claim can be traced to its sources.

**Q: Why didn't graph traversal help multi-hop questions?**
A: Two reasons. On HotpotQA the extractor does not produce the bridging triples reliably, so the
chain is often broken (recall_all@5 0.51 vs 0.70). And even when both hops are retrieved, an
extractive reader copies one span; it cannot compose "Alice → Nimbus → Berlin". The graph can only
help multi-hop answering if the reader can reason.

**Q: How did you make the comparison fair?**
A: All systems use the same reader, the same memory stream, the same top-k, the same questions and
the same metrics. Tests are paired. Hypotheses were fixed before the test runs. Development used
only dev and tune splits. Every run records its configuration, versions, hardware and git commit.

**Q: How significant are the results?**
A: Synthetic differences are all p < 0.001 with non-overlapping intervals. On LoCoMo the KG-only
deficits are significant (p < 0.001), and hybrid vs RAG is not different (p = 0.43). HotpotQA
accuracy differences are borderline (p = 0.04–0.10). LongMemEval at 15 questions shows only the
large retrieval gap as significant. No multiple-comparison correction was applied, which I state.

**Q: What would you do with three more months?**
A: Evaluate a generative reader and LLM-based extraction on the full LongMemEval with its official
judge. Then compare extraction coverage, and train a small classifier for update-vs-conflict
decisions on labelled cases.

**Q: Why NetworkX and not Neo4j?**
A: For a single-user research prototype on a laptop, an in-memory graph with JSON persistence is
simpler and fully inspectable. All memory code talks to an abstract `GraphStore`, so Neo4j is a
drop-in backend later.

**Q: What does the efficiency study show?**
A: At equal size, graph lookup is faster than vector search (12.5 vs 17.8 ms) and the enhanced KG
stores less than half as many units. But on real data the KG adds facts to the context, roughly
doubling the tokens, and real ingestion runs spaCy over every turn, so end-to-end it is slower.

**Q: What are the threats to validity?**
A: The synthetic bias, the weak reader, LongMemEval n = 15, correlated LoCoMo questions, string
metrics, no multiple-comparison correction, and one machine with one seed. All are listed in
`docs/limitations.md`.

**Q: How did you use AI tools in this project?**
A: The implementation was developed with an AI coding assistant (Claude Code), which the commit
co-author lines record. I directed the research design and decisions and checked the results; this
handbook documents every component so that I can explain and modify each one.

### If asked to demo

1. `uv run pytest`: everything passes offline.
2. `uv run uvicorn kg_memory.api.main:app`, then open `/docs`.
3. Replay the Ana Ruiz session from section 12: add the four statements, ask "now", "before" and
   "work", then show `/memory/contradictions` and `/memory/history/{id}`.
4. Open `results/figures/synthetic_by_category.png` and `accuracy_by_dataset.png` and tell the
   two-sided story: the KG wins on state questions and loses on real-text retrieval.

## 19. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-augmented generation: fetch relevant stored text and give it to the model |
| **Knowledge graph (KG)** | Entities as nodes, typed relations (facts) as edges |
| **Triple** | (subject, predicate, object), e.g. (Ana Ruiz, lives_in, Berlin) |
| **Predicate cardinality** | How many values a relation can have at once: functional, immutable, multi |
| **Bi-temporal** | Tracking both "valid time" (true in the world) and "transaction time" (recorded) |
| **Superseded** | A fact whose validity was closed by a newer value |
| **Provenance** | The record of which item, source and time asserted a fact |
| **Noisy-OR** | Combining independent confidences: 1 − Π(1 − cᵢ) |
| **Entity linking** | Mapping names in the question to graph nodes |
| **IDF** | Inverse document frequency: rarer means more informative |
| **BFS / PPR** | Breadth-first search; Personalized PageRank (random walk restarting at seed nodes) |
| **RRF** | Reciprocal Rank Fusion: combine rankings by summing 1/(k + rank) |
| **Extractive reader** | A QA model that selects a span of the given text as the answer |
| **Hit@k** | At least one gold evidence item is in the top k |
| **recall_all@k** | All gold evidence items are in the top k (the whole multi-hop chain) |
| **MRR** | Mean reciprocal rank of the first relevant item |
| **nDCG@k** | Ranking quality that rewards relevant items near the top |
| **Bootstrap CI** | Confidence interval from resampling questions with replacement |
| **Paired bootstrap test** | Significance test resampling the *same* questions for two systems |
| **Ablation** | Removing or changing one component to measure its effect |
| **Episode** | One memory stream plus the questions asked after it |

## 20. Where to find everything

| Need | File |
|---|---|
| Overview and quick start | [`README.md`](../README.md) |
| This handbook | [`docs/PROJECT_HANDBOOK.md`](PROJECT_HANDBOOK.md) |
| Proposal | [`docs/research_proposal.md`](research_proposal.md) |
| Literature review (36 verified references) | [`docs/literature_review.md`](literature_review.md) |
| Research questions and hypotheses | [`docs/research_questions.md`](research_questions.md) |
| Architecture details | [`docs/system_architecture.md`](system_architecture.md) |
| Methodology | [`docs/methodology.md`](methodology.md) |
| Experimental design | [`docs/experimental_design.md`](experimental_design.md) |
| Metrics definitions | [`docs/evaluation_metrics.md`](evaluation_metrics.md) |
| Datasets, licences, preprocessing | [`docs/dataset_documentation.md`](dataset_documentation.md) |
| Reproduction steps | [`docs/reproduction_guide.md`](reproduction_guide.md) |
| Results analysis | [`docs/results_analysis.md`](results_analysis.md) |
| Limitations | [`docs/limitations.md`](limitations.md) |
| All result tables | [`results/tables/ALL_RESULTS.md`](../results/tables/ALL_RESULTS.md) |
| Figures | [`results/figures/`](../results/figures/) |
| Failure cases | [`results/tables/failure_cases.md`](../results/tables/failure_cases.md) |
| Paper draft | [`paper/paper.md`](../paper/paper.md) |
| How to cite | [`CITATION.cff`](../CITATION.cff) |
| How to contribute | [`CONTRIBUTING.md`](../CONTRIBUTING.md) |
