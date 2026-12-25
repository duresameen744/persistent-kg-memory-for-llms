"""Graph retrieval: link the question to entities, expand over facts, rank evidence.

1. **Entity linking** - question n-grams and spaCy mentions are looked up in the
   alias index.  Each seed is weighted by inverse document frequency over
   memory items, so ubiquitous entities (the two speakers of a conversation)
   count for little.
2. **Expansion** - either breadth-first over fact edges with a per-hop decay
   (``bfs``) or Personalized PageRank over the entity-fact-item graph (``ppr``,
   as in HippoRAG).  Expansion is what enables multi-hop retrieval:
   ``Alice -works_at-> Nimbus Labs -located_in-> Berlin``.
3. **Ranking** - facts are scored by the scores of their endpoints, boosted when
   the question names their predicate; memory items are scored by the entities
   they mention.  The item ranking is what retrieval metrics are computed on.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import networkx as nx

from kg_memory.core.predicates import predicates_in_question
from kg_memory.core.schemas import Fact, FactStatus
from kg_memory.extraction.entity_extractor import EntityExtractor
from kg_memory.graph.entity_manager import EntityManager
from kg_memory.graph.graph_store import NetworkXGraphStore

_TOKEN = re.compile(r"[A-Za-z0-9][\w\-']*")


@dataclass
class GraphRetrievalResult:
    facts: list[tuple[Fact, float]] = field(default_factory=list)
    items: list[tuple[str, float]] = field(default_factory=list)
    seeds: dict[str, float] = field(default_factory=dict)
    nodes_visited: int = 0
    edges_visited: int = 0


class GraphRetriever:
    def __init__(
        self,
        store: NetworkXGraphStore,
        entities: EntityManager,
        extractor: EntityExtractor | None = None,
        max_hops: int = 2,
        hop_decay: float = 0.5,
        scoring: str = "bfs",
        ppr_alpha: float = 0.5,
    ) -> None:
        self.store = store
        self.entities = entities
        self.extractor = extractor
        self.max_hops = max_hops
        self.hop_decay = hop_decay
        self.scoring = scoring
        self.ppr_alpha = ppr_alpha

    # 1. entity linking ------------------------------------------------------------
    def idf(self, entity_id: str) -> float:
        n_items = max(1, self.store.count_items())
        df = len(self.store.items_mentioning(entity_id))
        return math.log((n_items + 1) / (df + 1)) + 1.0

    def link(self, question: str) -> dict[str, float]:
        aliases = self.entities.alias_index()
        tokens = [t.lower().removesuffix("'s") for t in _TOKEN.findall(question)]
        found: dict[str, float] = {}
        for n in (4, 3, 2, 1):
            for i in range(len(tokens) - n + 1):
                gram = " ".join(tokens[i : i + n])
                if gram in aliases and len(gram) > 2:
                    found.setdefault(aliases[gram], 1.0)
        if self.extractor is not None:
            for mention in self.extractor.extract(question):
                eid = aliases.get(mention.name.lower())
                if eid is not None:
                    found.setdefault(eid, 1.0)
        return {eid: self.idf(eid) for eid in found}

    # 2. expansion -----------------------------------------------------------------
    def _bfs(self, seeds: dict[str, float]) -> tuple[dict[str, float], int]:
        scores = dict(seeds)
        frontier = dict(seeds)
        edges = 0
        for _hop in range(self.max_hops):
            nxt: dict[str, float] = defaultdict(float)
            for node, score in frontier.items():
                for fact in self.store.facts_touching(node):
                    edges += 1
                    other = fact.object_id if fact.subject_id == node else fact.subject_id
                    weight = score * self.hop_decay * (0.5 if fact.valid_until is not None else 1.0)
                    if weight > nxt[other]:
                        nxt[other] = weight
            frontier = {n: s for n, s in nxt.items() if s > scores.get(n, 0.0)}
            scores.update(frontier)
            if not frontier:
                break
        return scores, edges

    def _ppr(self, seeds: dict[str, float]) -> tuple[dict[str, float], int]:
        graph = self.store.graph
        if graph.number_of_nodes() == 0 or not seeds:
            return dict(seeds), 0
        undirected = self._undirected()
        total = sum(seeds.values())
        personalization = {n: s / total for n, s in seeds.items()}
        pr = nx.pagerank(undirected, alpha=self.ppr_alpha, personalization=personalization, weight="weight")
        return pr, undirected.number_of_edges()

    def _undirected(self) -> nx.Graph:
        """Weighted undirected view of the store's graph, cached until the graph changes."""
        graph = self.store.graph
        signature = (graph.number_of_nodes(), graph.number_of_edges())
        cached = getattr(self, "_cache", None)
        if cached is not None and cached[0] == signature:
            return cached[1]
        undirected = nx.Graph()
        undirected.add_nodes_from(graph.nodes())
        for u, v, data in graph.edges(data=True):
            w = 1.0 if data.get("kind") == "fact" else 0.5
            if undirected.has_edge(u, v):
                undirected[u][v]["weight"] += w
            else:
                undirected.add_edge(u, v, weight=w)
        self._cache = (signature, undirected)
        return undirected

    # 3. ranking --------------------------------------------------------------------
    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        max_facts: int = 12,
        fact_filter: Callable[[list[Fact]], list[Fact]] | None = None,
    ) -> GraphRetrievalResult:
        """Rank facts and memory items for ``question``.

        ``fact_filter`` (e.g. the temporal view selector) is applied to the
        candidate facts before truncation to ``max_facts``.
        """
        seeds = self.link(question)
        if not seeds:
            return GraphRetrievalResult()
        scores, edges = self._ppr(seeds) if self.scoring == "ppr" else self._bfs(seeds)
        entity_scores = {n: s for n, s in scores.items() if self.store.has_entity(n)}
        wanted = predicates_in_question(question)

        fact_scores: dict[str, tuple[Fact, float]] = {}
        for node in entity_scores:
            for fact in self.store.facts_touching(node):
                if fact.status == FactStatus.MERGED or fact.fact_id in fact_scores:
                    continue
                s = entity_scores.get(fact.subject_id, 0.0) + entity_scores.get(fact.object_id, 0.0)
                if fact.predicate in wanted:
                    s *= 2.0
                if fact.subject_id in seeds:
                    s *= 1.5  # questions usually ask about a property of a named subject
                fact_scores[fact.fact_id] = (fact, s)
        ranked = sorted(fact_scores.values(), key=lambda fs: fs[1], reverse=True)
        if fact_filter is not None:
            keep = {f.fact_id for f in fact_filter([f for f, _ in ranked])}
            ranked = [fs for fs in ranked if fs[0].fact_id in keep]
        facts = ranked[:max_facts]

        item_scores: dict[str, float] = defaultdict(float)
        if self.scoring == "ppr":
            for node, s in scores.items():
                if self.store.get_item(node) is not None:
                    item_scores[node] = s
        else:
            for node, s in entity_scores.items():
                for item_id in self.store.items_mentioning(node):
                    item_scores[item_id] += s
        # items that carry the top facts are the facts' evidence: rank them first
        for rank, (fact, _s) in enumerate(facts):
            for prov in fact.provenance:
                item_scores[prov.item_id] += 1000.0 / (rank + 1)
        items = sorted(item_scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(top_k, 0)]
        return GraphRetrievalResult(
            facts=facts,
            items=items,
            seeds=seeds,
            nodes_visited=len(entity_scores),
            edges_visited=edges,
        )
