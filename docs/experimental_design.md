# Experimental Design

| Exp. | Question | Data | Systems | Main measurements |
|---|---|---|---|---|
| 1 Long-term recall | Is information from early sessions still answerable after many later sessions? | synthetic `recall`; LoCoMo `single_hop`; LongMemEval `single-session-*` | A, B, C0, C1, C2 | accuracy, Hit@k, MRR |
| 2 Multi-hop | Are all pieces of a chain retrieved and used? | synthetic `multi_hop`; HotpotQA (bridge/comparison); LoCoMo `multi_hop`; LongMemEval `multi-session` | A–C2; ablation `hops_1`, `ppr_scoring` | recall_all@5, accuracy |
| 3 Knowledge updating | Current vs. historical value and time of change | synthetic `temporal_current/history/when`; LongMemEval `knowledge-update`, `temporal-reasoning` | A–C2; ablation `minus_temporal`, `basic_overwrite` | per-category accuracy |
| 4 Contradictions | Are genuine conflicts flagged and legitimate updates not? | synthetic (3 injected conflicts per episode; 9 updates/multi-valued controls) | C1; ablation `naive_detector`, `minus_contradiction`, conflict windows 1/7/30/90 days | detector P/R/F1, conflict-flag recall, false-flag rate |
| 5 Consolidation | Fewer stored facts without lost recall? | synthetic (each fact stated 1–3× with paraphrases) | C0 vs C1; ablation `minus_consolidation` | stored ÷ distinct facts; accuracy |
| 6 Efficiency | How do costs scale? | synthetic episodes with 10, 30, 60, 120 sessions (16 people) | B, C0, C1 with a mock reader | ingest ms/item, retrieval latency, peak allocation, stored units, embeddings, context size |

## Controlled variables

Same reader, embedding model, top-k (5 items), fact budget (8 facts), and question set for every
system; items are ingested in timestamp order; each episode starts from an empty memory.

## Synthetic benchmark (SYNTHETIC — clearly labelled as such)

Each episode: 12 fictional people, 6 fictional organisations, 8 cities, 30 sessions three weeks
apart (≈ 260 items). Facts: home city, employer, birthplace, manager, languages, hobby, siblings,
company headquarters. Events: 3 explicit moves (with optional "used to live in"), 2 implicit moves
(plain restatement ≥ 9 weeks later), 2 job changes, 2 employer conflicts (HR record vs. a chat
participant in the same session), 1 birthplace conflict, 3 added languages, and 2–4 small-talk
distractors per session. About 15% of fact statements use paraphrases **not** in the extractor's
lexicon (e.g. "earns a living at", "has made a home in"); the episode metadata counts them.
Questions: recall (13), multi-hop (≈ 10), temporal current/history/when (one set per update),
contradiction (one per conflict). Gold evidence is the set of items that stated each required fact.

## Public benchmarks

- **LoCoMo** — all 10 conversations, categories 1–4 (1,540 questions); category 5 (adversarial,
  no gold answer) excluded. One memory item per dialogue turn, session date attached.
- **LongMemEval_S (cleaned)** — stratified sample of 10 non-abstention questions per type
  (60 questions prepared, seed 42), each with its own ≈ 115k-token haystack of ≈ 50 sessions.
  15 of the 60 prepared questions were evaluated (2–3 per type, chosen by `stratified_sample` with seed 42; `--sample longmemeval=15 --seed 42`).
- **HotpotQA** distractor dev set — 300 random questions (seed 42), each a 10-paragraph memory.

## Expected outcomes vs. results

Hypotheses are in `docs/research_questions.md`. Actual numbers are only in
`results/tables/` (generated) and discussed in `docs/results_analysis.md`.
