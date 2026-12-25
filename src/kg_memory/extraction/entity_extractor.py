"""Entity extraction with spaCy NER plus noun-chunk "concepts".

Named entities alone are too sparse for conversational text ("I went to a
pottery class"), so salient noun chunks are kept as CONCEPT entities.  They
are what lets graph retrieval link a question about "pottery" to the turns
that mention it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from kg_memory.core.schemas import EntityType

if TYPE_CHECKING:  # pragma: no cover
    from spacy.language import Language
    from spacy.tokens import Doc

NER_TYPE_MAP: dict[str, EntityType] = {
    "PERSON": EntityType.PERSON,
    "ORG": EntityType.ORG,
    "GPE": EntityType.LOCATION,
    "LOC": EntityType.LOCATION,
    "FAC": EntityType.LOCATION,
    "NORP": EntityType.CONCEPT,
    "PRODUCT": EntityType.CONCEPT,
    "EVENT": EntityType.CONCEPT,
    "WORK_OF_ART": EntityType.CONCEPT,
    "LANGUAGE": EntityType.CONCEPT,
    "DATE": EntityType.DATE,
}

# Generic nouns that carry little retrieval signal in conversation.
CONCEPT_STOPLIST = {
    "thing",
    "things",
    "lot",
    "lots",
    "time",
    "times",
    "way",
    "ways",
    "day",
    "days",
    "something",
    "anything",
    "everything",
    "nothing",
    "someone",
    "anyone",
    "everyone",
    "kind",
    "bit",
    "stuff",
    "one",
    "ones",
    "people",
    "part",
    "today",
    "yesterday",
    "tomorrow",
    "week",
    "year",
    "month",
    "moment",
    "idea",
    "question",
    "answer",
    "sure",
    "yes",
    "no",
    "thanks",
    "thank",
    "hey",
    "hi",
    "hello",
    "wow",
    "lol",
}

_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class EntityMention:
    name: str
    entity_type: EntityType
    start: int
    end: int


def normalize_name(name: str) -> str:
    """Canonical surface form: trimmed, single-spaced, no leading article / trailing 's."""
    name = _SPACE.sub(" ", name.strip().strip(".,;:!?\"'()[]"))
    name = re.sub(r"^(the|a|an)\s+", "", name, flags=re.IGNORECASE)
    name = re.sub(r"'s$", "", name)
    return name.strip()


@lru_cache(maxsize=1)
def load_nlp(model: str = "en_core_web_sm") -> Language:
    """Load (once) the spaCy pipeline used by all extractors."""
    import spacy

    return spacy.load(model)


class EntityExtractor:
    """Extract named entities and salient noun-chunk concepts from text."""

    def __init__(self, nlp: Language | None = None, include_concepts: bool = True) -> None:
        self.nlp = nlp or load_nlp()
        self.include_concepts = include_concepts

    def extract(self, text_or_doc: str | Doc) -> list[EntityMention]:
        doc = self.nlp(text_or_doc) if isinstance(text_or_doc, str) else text_or_doc
        return self.from_doc(doc)

    def from_doc(self, doc: Doc) -> list[EntityMention]:
        mentions: list[EntityMention] = []
        covered: set[int] = set()
        for ent in doc.ents:
            etype = NER_TYPE_MAP.get(ent.label_)
            if etype is None:
                continue
            name = normalize_name(ent.text)
            if len(name) < 2:
                continue
            mentions.append(EntityMention(name, etype, ent.start_char, ent.end_char))
            covered.update(range(ent.start, ent.end))
        if self.include_concepts:
            for chunk in doc.noun_chunks:
                if any(t.i in covered for t in chunk):
                    continue
                if chunk.root.pos_ not in {"NOUN", "PROPN"}:
                    continue
                words = [
                    t.lemma_.lower() for t in chunk if not (t.is_stop or t.is_punct or t.pos_ in {"PRON", "DET", "NUM"})
                ]
                name = " ".join(w for w in words if w.isascii() and any(c.isalpha() for c in w))
                if len(name) < 3 or name in CONCEPT_STOPLIST:
                    continue
                mentions.append(EntityMention(name, EntityType.CONCEPT, chunk.start_char, chunk.end_char))
        return mentions
