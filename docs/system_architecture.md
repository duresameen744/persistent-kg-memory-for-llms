# System Architecture

## Overview

```mermaid
flowchart LR
    subgraph Ingest["Write path (per memory item)"]
        I[MemoryItem<br/>text, time, source, speaker] --> FX[FactExtractor<br/>pronoun resolution<br/>pattern + dependency + optional LLM]
        FX --> ER[EntityManager<br/>alias index, unique fuzzy match]
        ER --> RM[RelationshipManager<br/>reified Fact with provenance]
        RM --> CON{Consolidation<br/>duplicate?}
        CON -- yes --> MERGE[merge provenance<br/>noisy-OR confidence]
        CON -- no --> CD{Contradiction detector<br/>duplicate / compatible /<br/>update / conflict}
        CD -- update --> TM[TemporalMemory<br/>close old interval]
        CD -- conflict --> REC[Contradiction record<br/>both facts kept]
        TM --> GS[(GraphStore<br/>NetworkX MultiDiGraph)]
        REC --> GS
        CD -- compatible --> GS
    end
    subgraph Read["Read path (per question)"]
        Q[Question] --> TI[Temporal intent<br/>current / history / when / as-of]
        Q --> EL[Entity linking<br/>IDF-weighted seeds]
        EL --> EXP[Expansion<br/>BFS with decay or PPR]
        EXP --> RANK[Fact + item ranking]
        TI --> RANK
        RANK --> CTX[Context: verbalised facts<br/>+ source items + conflict notes]
        VEC[(Qdrant vectors)] -. hybrid RRF .-> RANK
        CTX --> RD[Shared reader]
    end
    GS --> EL
```

## Three systems, one reader

| | System A: Vanilla | System B: Vector RAG | System C: KG Memory (basic / enhanced / hybrid) |
|---|---|---|---|
| Memory | none (recent history only) | chunk embeddings in Qdrant | reified temporal facts in a property graph |
| Context | most recent items that fit the reader's 512-token input | top-5 items by cosine similarity | ≤ 8 verbalised facts + top-5 graph-ranked items (+ conflict notes) |
| Code | `pipelines/vanilla_pipeline.py` | `pipelines/rag_pipeline.py` | `pipelines/graph_memory_pipeline.py` |

All systems implement `MemoryPipeline` (`ingest(items)`, `answer(question)`, `reset()`) and use the
**same reader**, so differences in answer quality come from memory, not from the generator.

## Module map

| Package | Responsibility | Established technique or project-specific? |
|---|---|---|
| `core/schemas.py` | `Fact` (subject, predicate, object, valid_from/until, recorded_at, source, confidence, evidence, status, provenance), `Contradiction`, `Episode`, `QAExample` | reification with temporal context — established [10,16] |
| `core/predicates.py` | predicate schema: cardinality (functional / immutable / multi), surface patterns, lemmas, question keywords | project-specific schema |
| `extraction/` | spaCy NER + noun-chunk concepts; regex patterns from the schema; dependency SVO triples; LLM JSON triples with malformed-output handling; first-person coreference with verb agreement | established components, project-specific combination |
| `graph/graph_store.py` | `GraphStore` ABC + `NetworkXGraphStore` with JSON persistence | standard |
| `graph/entity_manager.py` | alias index, unique token-prefix / character-similarity matching | simple baseline ER [32] |
| `graph/graph_retriever.py` | IDF-weighted entity linking, BFS/PPR expansion, fact & item ranking | PPR from HippoRAG [6]; BFS scoring project-specific |
| `memory/temporal_memory.py` | interval closing, history, temporal intent routing | bi-temporal memory established [16]; intent router project-specific |
| `memory/contradiction_detector.py` | rule table distinguishing duplicate / compatible / update / conflict; reliability-based preference | **project contribution** (rules + evaluation), builds on [30,31] |
| `memory/memory_consolidator.py` | online exact merge, batch embedding merge, provenance preservation | **project contribution** (narrow engineering sense) |
| `memory/memory_manager.py` | write path; independent feature flags for ablation | project-specific |
| `retrieval/` | Sentence-Transformers embedder, chunking, embedded Qdrant, RRF fusion | established [1,3,36] |
| `llm/` | provider-independent `LLMClient` (OpenAI-compatible, local HF, mock) and `Reader` (extractive, generative) | standard |
| `evaluation/` | metrics, evaluator, error analysis, runner | standard metrics [26,35] |
| `api/main.py` | FastAPI service | — |

## Neo4j extension point

Only `GraphStore`'s abstract methods are used outside `graph_store.py`, except Personalized
PageRank which reads `store.graph`. A `Neo4jGraphStore` would implement the same methods with
Cypher (`MERGE` for entities, relationship properties for fact fields) and provide PPR through the
Graph Data Science library. Nothing in extraction, memory or the pipelines would change.

## Contradiction rule table

| Predicate cardinality | New statement | Relation to an open old fact with a different value |
|---|---|---|
| multi (speaks, friend_of, open predicates) | any | **compatible** |
| immutable (born_in) | any | **conflict** |
| functional (lives_in, works_at, …) | PAST cue ("used to") | compatible (historical) |
| functional | CHANGE cue ("moved to", "joined") | **update** → old interval closed |
| functional | plain STATE, > window after the old fact was last asserted | **update** (implicit) |
| functional | plain STATE, within the window | **conflict** → record, both facts kept |

The window defaults to 7 days and is varied in the ablation (1, 30, 90 days). A later explicit
change resolves an open conflict (`superseded_by_update`). The preferred fact of a conflict is
`argmax(source reliability × confidence)`, ties broken by recency — reported, never used to delete.

## Data flow of one API request

`POST /memory/add` → `MemoryManager.add` (write path above) and the comparison vector index;
`POST /memory/query` → `GraphMemoryPipeline.answer`; `GET /memory/history/{id}` → chronological
facts; `GET /memory/contradictions`; `POST /memory/consolidate`; `POST /memory/compare` → graph vs.
vector item rankings. See `README.md` for examples.
