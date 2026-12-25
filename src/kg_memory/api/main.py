"""FastAPI service exposing the Knowledge Graph Memory.

Run:  ``uv run uvicorn kg_memory.api.main:app --reload``  then open http://127.0.0.1:8000/docs

The service keeps one in-process memory (the enhanced KG configuration by
default).  It never returns configuration secrets, and graph inspection is
bounded by ``limit`` parameters; there is no raw query language exposed.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from kg_memory.core.config import PROJECT_ROOT, SystemConfig, load_config
from kg_memory.core.exceptions import EntityNotFound
from kg_memory.core.schemas import Contradiction, Entity, EntityType, Fact, MemoryItem, QAExample, RetrievedEvidence
from kg_memory.llm.base import Reader
from kg_memory.llm.provider import create_reader
from kg_memory.pipelines.graph_memory_pipeline import GraphMemoryPipeline
from kg_memory.retrieval.vector_retriever import Embedder, VectorRetriever, chunk_items

log = logging.getLogger("kg_memory.api")


# ----------------------------------------------------------------------------- request / response
class AddMemoryRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)
    timestamp: datetime | None = None
    source: str = Field(default="api", max_length=100)
    speaker: str | None = Field(default=None, max_length=100)


class AddMemoryResponse(BaseModel):
    item_id: str
    facts: list[Fact]
    open_contradictions: int


class EntityRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    entity_type: EntityType = EntityType.CONCEPT


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    as_of: datetime | None = None


class QueryResponse(BaseModel):
    answer: str
    conflict_flagged: bool
    notes: list[str]
    evidence: list[RetrievedEvidence]
    latency_s: float


class RetrieveResponse(BaseModel):
    facts: list[Fact]
    items: list[dict[str, Any]]
    seeds: dict[str, float]


class CompareResponse(BaseModel):
    graph: list[str]
    vector: list[str]
    overlap: int


class EvaluateRequest(BaseModel):
    systems: list[str] = Field(default_factory=lambda: ["rag", "kg_basic", "graph_memory"], max_length=6)
    split: str = Field(default="dev", pattern="^(dev|test)$")
    limit: int = Field(default=1, ge=1, le=3)


class GraphView(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    stats: dict[str, int]


# ----------------------------------------------------------------------------- service
class MemoryService:
    def __init__(self, config: SystemConfig, reader: Reader | None = None, embedder: Embedder | None = None) -> None:
        self.config = config
        self.embedder = embedder or Embedder(config.embedding.model, config.embedding.device)
        self._reader = reader
        self.pipeline = GraphMemoryPipeline(config, self.reader_placeholder(), self.embedder)
        self.vector = VectorRetriever(self.embedder)

    def reader_placeholder(self) -> Reader:
        """The reader is created lazily so the API starts without loading a model."""
        service = self

        class _Lazy(Reader):
            name = "lazy"

            def answer(self, question, evidence, notes=None):  # type: ignore[no-untyped-def]
                if service._reader is None:
                    service._reader = create_reader(service.config.llm)
                return service._reader.answer(question, evidence, notes)

        return _Lazy()

    @property
    def memory(self):  # type: ignore[no-untyped-def]
        return self.pipeline.memory


def create_app(
    config: SystemConfig | None = None, reader: Reader | None = None, embedder: Embedder | None = None
) -> FastAPI:
    config = config or load_config("graph_memory", use_env=True)
    app = FastAPI(
        title="Persistent Knowledge Graph Memory for LLMs",
        version="0.1.0",
        description="Research API: temporal KG memory with contradiction detection and consolidation.",
    )
    service = MemoryService(config, reader, embedder)
    app.state.service = service

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "system": config.name, "stats": service.memory.stats()}

    @app.post("/memory/add", response_model=AddMemoryResponse)
    def add_memory(req: AddMemoryRequest) -> AddMemoryResponse:
        item = MemoryItem(
            item_id=f"api:{uuid.uuid4().hex[:10]}",
            text=req.text,
            timestamp=req.timestamp or datetime.now(),
            source=req.source,
            speaker=req.speaker,
        )
        facts = service.memory.add(item)
        service.vector.add(chunk_items([item]))
        open_c = len(service.memory.contradictions(open_only=True))
        log.info("added %s: %d facts", item.item_id, len(facts))
        return AddMemoryResponse(item_id=item.item_id, facts=facts, open_contradictions=open_c)

    @app.post("/memory/entities", response_model=Entity)
    def upsert_entity(req: EntityRequest) -> Entity:
        eid = service.memory.entities.resolve(req.name, req.entity_type)
        return service.memory.store.get_entity(eid)

    @app.get("/memory/entities", response_model=list[Entity])
    def list_entities(limit: int = Query(100, ge=1, le=1000), entity_type: EntityType | None = None) -> list[Entity]:
        ents = [e for e in service.memory.store.entities() if entity_type is None or e.entity_type == entity_type]
        ents.sort(key=lambda e: -e.mention_count)
        return ents[:limit]

    @app.post("/memory/retrieve", response_model=RetrieveResponse)
    def retrieve(req: QueryRequest) -> RetrieveResponse:
        res = service.pipeline._retriever.retrieve(req.question, top_k=service.config.retrieval.top_k)
        return RetrieveResponse(
            facts=[f for f, _ in res.facts],
            items=[{"item_id": i, "score": s} for i, s in res.items],
            seeds=res.seeds,
        )

    @app.post("/memory/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        q = QAExample(question_id="api", question=req.question, answers=[], category="api", as_of=req.as_of)
        out = service.pipeline.answer(q)
        return QueryResponse(
            answer=out.answer,
            conflict_flagged=out.conflict_flagged,
            notes=out.notes,
            evidence=out.evidence,
            latency_s=out.latency_s,
        )

    @app.get("/memory/graph", response_model=GraphView)
    def graph(limit: int = Query(200, ge=1, le=2000)) -> GraphView:
        store = service.memory.store
        nodes = [
            {"id": e.entity_id, "name": e.name, "type": e.entity_type.value, "mentions": e.mention_count}
            for e in list(store.entities())[:limit]
        ]
        edges = [
            {
                "fact_id": f.fact_id,
                "source": f.subject_id,
                "target": f.object_id,
                "predicate": f.predicate,
                "status": f.status.value,
            }
            for f in store.facts()[:limit]
        ]
        return GraphView(nodes=nodes, edges=edges, stats=store.stats())

    @app.get("/memory/history/{entity_id}", response_model=list[Fact])
    def history(entity_id: str) -> list[Fact]:
        try:
            service.memory.store.get_entity(entity_id)
        except EntityNotFound as exc:
            raise HTTPException(status_code=404, detail=f"unknown entity {entity_id}") from exc
        return service.memory.history(entity_id)

    @app.post("/memory/consolidate")
    def consolidate() -> dict[str, int]:
        return service.memory.consolidate()

    @app.get("/memory/contradictions", response_model=list[Contradiction])
    def contradictions(open_only: bool = False) -> list[Contradiction]:
        return service.memory.contradictions(open_only=open_only)

    @app.post("/memory/compare", response_model=CompareResponse)
    def compare(req: QueryRequest) -> CompareResponse:
        k = service.config.retrieval.top_k
        graph_ids = [i for i, _ in service.pipeline._retriever.retrieve(req.question, top_k=k).items]
        vector_ids: list[str] = []
        for chunk, _s in service.vector.search(req.question, top_k=k):
            vector_ids.extend(i for i in chunk.item_ids if i not in vector_ids)
        return CompareResponse(graph=graph_ids, vector=vector_ids, overlap=len(set(graph_ids) & set(vector_ids)))

    @app.post("/evaluate/run")
    def evaluate(req: EvaluateRequest) -> dict[str, Any]:
        """Small synthetic evaluation (at most 3 episodes) - full runs belong in experiments/."""
        from kg_memory.evaluation.runner import configs_from_names, run_systems

        try:
            configs = configs_from_names(req.systems)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        name = f"api_{datetime.now():%Y%m%d_%H%M%S}"
        q, _e = run_systems("synthetic", req.split, configs, name, limit=req.limit, reader=service._reader)
        summary = q.groupby("system")[["contains", "f1"]].mean().round(4)
        return {"run": name, "questions": len(q), "summary": summary.to_dict(orient="index")}

    @app.get("/evaluate/results")
    def results() -> list[dict[str, Any]]:
        raw = PROJECT_ROOT / "results" / "raw"
        runs = []
        for meta in sorted(raw.glob("*/run_meta.json")):
            data = json.loads(meta.read_text(encoding="utf-8"))
            runs.append(
                {
                    "run": meta.parent.name,
                    "dataset": data.get("dataset"),
                    "split": data.get("split"),
                    "reader": data.get("reader"),
                    "timestamp_utc": data.get("timestamp_utc"),
                    "systems": [c["name"] for c in data.get("configs", [])],
                }
            )
        return runs

    return app


def __getattr__(name: str) -> Any:
    """``kg_memory.api.main:app`` is built on first access (keeps imports side-effect free)."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
