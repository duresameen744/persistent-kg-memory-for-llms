"""Turn a :class:`MemoryItem` into candidate facts and entity mentions.

Pipeline per item:

1. first-person pronouns are replaced by the speaker's name;
2. sentence-initial "He/She" is resolved to the last PERSON seen in the item;
3. the pattern extractor runs on every sentence;
4. the dependency extractor adds open triples for sentences the patterns missed;
5. explicit years ("since 2019") set ``explicit_time``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from kg_memory.core.schemas import CandidateFact, EntityType, MemoryItem
from kg_memory.extraction.entity_extractor import EntityExtractor, EntityMention, load_nlp
from kg_memory.extraction.relation_extractor import (
    DependencyRelationExtractor,
    LLMRelationExtractor,
    PatternRelationExtractor,
    resolve_first_person,
)

if TYPE_CHECKING:  # pragma: no cover
    from spacy.language import Language

    from kg_memory.llm.base import LLMClient

_SINCE_YEAR = re.compile(r"\bsince\s+((?:19|20)\d{2})(?:-(\d{2})-(\d{2}))?\b", re.IGNORECASE)
_THIRD_PERSON = re.compile(r"^(He|She)\b")


@dataclass
class ExtractionResult:
    item_id: str
    facts: list[CandidateFact] = field(default_factory=list)
    entities: list[EntityMention] = field(default_factory=list)


class FactExtractor:
    """Combine pattern, dependency and (optionally) LLM extraction for memory items."""

    def __init__(
        self,
        mode: str = "pattern",
        nlp: Language | None = None,
        llm: LLMClient | None = None,
        use_dependency: bool = True,
        max_chars: int = 2000,
    ) -> None:
        self.mode = mode
        self.nlp = nlp or load_nlp()
        self.entities = EntityExtractor(self.nlp)
        self.patterns = PatternRelationExtractor()
        self.dependency = DependencyRelationExtractor() if use_dependency else None
        self.llm_extractor = LLMRelationExtractor(llm) if (mode == "llm" and llm) else None
        self.max_chars = max_chars

    def extract(self, item: MemoryItem) -> ExtractionResult:
        return self.extract_batch([item])[0]

    def extract_batch(self, items: list[MemoryItem]) -> list[ExtractionResult]:
        texts = [resolve_first_person(i.text[: self.max_chars], i.speaker) for i in items]
        results: list[ExtractionResult] = []
        for item, text, doc in zip(items, texts, self.nlp.pipe(texts, batch_size=64), strict=True):
            res = ExtractionResult(item_id=item.item_id, entities=self.entities.from_doc(doc))
            if item.speaker:
                res.entities.append(EntityMention(item.speaker, EntityType.PERSON, -1, -1))
            last_person: str | None = item.speaker
            seen: set[tuple[str, str, str]] = set()
            for sent in doc.sents:
                sent_text = sent.text
                if last_person and _THIRD_PERSON.match(sent_text):
                    sent_text = _THIRD_PERSON.sub(last_person, sent_text, count=1)
                persons = [e.text for e in sent.ents if e.label_ == "PERSON"]
                if persons:
                    last_person = persons[-1]
                found = self.patterns.extract(sent_text)
                if not found and self.dependency is not None:
                    found = self.dependency.extract(sent)
                for fact in found:
                    key = (fact.subject.lower(), fact.predicate, fact.object.lower())
                    if key not in seen:
                        seen.add(key)
                        res.facts.append(fact)
            if self.llm_extractor is not None:
                for fact in self.llm_extractor.extract(text):
                    key = (fact.subject.lower(), fact.predicate, fact.object.lower())
                    if key not in seen:
                        seen.add(key)
                        res.facts.append(fact)
            explicit = _explicit_time(text)
            if explicit is not None:
                for fact in res.facts:
                    fact.explicit_time = explicit
            results.append(res)
        return results


def _explicit_time(text: str) -> datetime | None:
    m = _SINCE_YEAR.search(text)
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2) or 1)
    day = int(m.group(3) or 1)
    try:
        return datetime(year, month, day)
    except ValueError:
        return None
