"""Relation extraction: surface patterns, dependency parses, or an LLM.

Three interchangeable extractors produce :class:`CandidateFact` objects:

* :class:`PatternRelationExtractor` - high-precision regular expressions built
  from the predicate schema (``core/predicates.py``).
* :class:`DependencyRelationExtractor` - open subject-verb-object triples read
  from spaCy dependency parses; recognised verb lemmas are mapped onto the
  schema, everything else becomes an *open* predicate such as ``go_to``.
* :class:`LLMRelationExtractor` - asks an LLM for JSON triples (needs a
  generative provider; malformed output is tolerated and logged).
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from kg_memory.core.predicates import LEMMA_INDEX, PREDICATES
from kg_memory.core.schemas import AssertionType, CandidateFact, EntityType
from kg_memory.extraction.entity_extractor import normalize_name

if TYPE_CHECKING:  # pragma: no cover
    from spacy.tokens import Span

    from kg_memory.llm.base import LLMClient

log = logging.getLogger(__name__)

_NAME = r"(?<![\w'])[A-Z][\w\-]*(?:\s+[A-Z][\w\-]*){0,3}"
_STOP_WORDS = r"(?:and|but|or|on|in|at|with|every|when|because|since|during|now)\b"
_PHRASE = rf"[A-Za-z][\w\-]*(?:\s+(?!{_STOP_WORDS})[a-z][\w\-]*){{0,2}}"
_ADVERBS = r"(?:(?:now|currently|also|recently|still|just|officially|apparently)\s+)*"
_LEADING_NOISE = {
    "yesterday",
    "today",
    "now",
    "also",
    "recently",
    "apparently",
    "according",
    "oh",
    "hey",
    "so",
    "well",
    "btw",
    "and",
    "but",
    "update",
    "news",
    "fyi",
    "actually",
    "last",
    "this",
    "in",
    "since",
    "as",
}
_FIRST_PERSON = [
    (re.compile(r"\bI'm\b"), "{name} is"),
    (re.compile(r"\bI've\b"), "{name} has"),
    (re.compile(r"\bI\b"), "{name}"),
    (re.compile(r"\b[Mm]y\b"), "{name}'s"),
    (re.compile(r"\b[Mm]e\b"), "{name}"),
]


_I_VERB = re.compile(
    r"\bI((?:\s+(?:really|also|now|still|just|currently|usually|often|actually|mostly))*)\s+([a-z]+)\b"
)
_NO_AGREEMENT = {
    "am",
    "was",
    "will",
    "would",
    "can",
    "could",
    "should",
    "might",
    "must",
    "may",
    "shall",
    "did",
    "had",
    "used",
    "never",
    "always",
    "not",
    "too",
    "and",
    "or",
    "but",
    "think",
}
_IRREGULAR = {"am": "is", "have": "has", "do": "does", "go": "goes", "be": "is"}


def _third_person(verb: str) -> str:
    """Present-tense agreement for a verb that followed "I" ("work" -> "works")."""
    if verb in _IRREGULAR:
        return _IRREGULAR[verb]
    if verb.endswith(("ed", "s")) or verb in _NO_AGREEMENT:
        return verb
    if verb.endswith(("sh", "ch", "x", "z", "o")):
        return verb + "es"
    if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def resolve_first_person(text: str, speaker: str | None) -> str:
    """Replace first-person pronouns with the speaker's name (conversation coreference).

    Verbs directly after "I" are put into the third person ("I work at X" ->
    "Ana works at X") so that the resolved sentence stays grammatical for the
    pattern and dependency extractors.
    """
    if not speaker:
        return text
    text = _I_VERB.sub(lambda m: f"I{m.group(1)} {_third_person(m.group(2))}", text)
    for pattern, repl in _FIRST_PERSON:
        text = pattern.sub(repl.format(name=speaker), text)
    return text


def _clean_subject(name: str) -> str:
    words = name.split()
    while words and words[0].lower() in _LEADING_NOISE:
        words = words[1:]
    return normalize_name(" ".join(words))


class PatternRelationExtractor:
    """Regular-expression extractor generated from the predicate schema."""

    def __init__(self) -> None:
        self._rules: list[tuple[re.Pattern[str], str, str, AssertionType, EntityType]] = []
        # longest phrases first so "has moved to" wins over "moved to"
        phrases = [
            (phrase, spec, assertion) for spec in PREDICATES.values() for phrase, assertion in spec.patterns.items()
        ]
        phrases.sort(key=lambda p: len(p[0]), reverse=True)
        for phrase, spec, assertion in phrases:
            obj = _NAME if spec.object_kind == "name" else _PHRASE
            obj_type = _object_type(spec.name)
            if phrase.startswith("'s "):
                regex = rf"(?P<subj>{_NAME})'s\s+{re.escape(phrase[3:])}\s+{_ADVERBS}(?P<obj>{obj})"
            else:
                regex = rf"(?P<subj>{_NAME})\s+{_ADVERBS}{re.escape(phrase)}\s+(?:the\s+)?(?P<obj>{obj})"
            regex += r"(?=$|[\s.,;:!?)])"
            self._rules.append((re.compile(regex), spec.name, phrase, assertion, obj_type))

    def extract(self, sentence: str) -> list[CandidateFact]:
        facts: list[CandidateFact] = []
        taken: list[tuple[int, int]] = []
        for regex, predicate, phrase, assertion, obj_type in self._rules:
            for m in regex.finditer(sentence):
                span = (m.start(), m.end())
                if any(s < span[1] and span[0] < e for s, e in taken):
                    continue  # a longer phrase already explained this text
                subj = _clean_subject(m.group("subj"))
                obj = normalize_name(m.group("obj"))
                if not subj or not obj or subj.lower() == obj.lower():
                    continue
                taken.append(span)
                facts.append(
                    CandidateFact(
                        subject=subj,
                        subject_type=EntityType.ORG if predicate == "located_in" else EntityType.PERSON,
                        predicate=predicate,
                        relation_text=phrase,
                        object=obj if obj_type != EntityType.CONCEPT else obj.lower(),
                        object_type=obj_type,
                        assertion=assertion,
                        confidence=0.9,
                        evidence=sentence.strip(),
                        extractor="pattern",
                    )
                )
        return facts


def _object_type(predicate: str) -> EntityType:
    return {
        "lives_in": EntityType.LOCATION,
        "located_in": EntityType.LOCATION,
        "born_in": EntityType.LOCATION,
        "works_at": EntityType.ORG,
        "studied_at": EntityType.ORG,
        "reports_to": EntityType.PERSON,
        "sibling_of": EntityType.PERSON,
        "friend_of": EntityType.PERSON,
        "married_to": EntityType.PERSON,
    }.get(predicate, EntityType.CONCEPT)


class DependencyRelationExtractor:
    """Open subject-verb-object extraction from a spaCy dependency parse."""

    SUBJ_DEPS = frozenset({"nsubj", "nsubjpass"})
    PRONOUNS = frozenset({"it", "that", "this", "they", "them", "he", "she", "we", "you", "which", "who", "what"})

    def extract(self, sent: Span) -> list[CandidateFact]:
        facts: list[CandidateFact] = []
        for tok in sent:
            if tok.pos_ not in {"VERB", "AUX"}:
                continue
            subjects = [c for c in tok.children if c.dep_ in self.SUBJ_DEPS]
            if not subjects:
                continue
            subj = self._phrase(subjects[0])
            if not subj or subj.lower() in self.PRONOUNS:
                continue
            particle = " ".join(c.lemma_ for c in tok.children if c.dep_ == "prt")
            base = f"{tok.lemma_} {particle}".strip().lower()
            for rel, obj_tok in self._objects(tok):
                obj = self._phrase(obj_tok)
                if not obj or obj.lower() in self.PRONOUNS or obj.lower() == subj.lower():
                    continue
                lemma = f"{base} {rel}".strip()
                if lemma in LEMMA_INDEX:
                    predicate, assertion = LEMMA_INDEX[lemma]
                    confidence = 0.75
                else:
                    if tok.lemma_.lower() == "be" and rel == "":
                        lemma = "is_a"
                    predicate = re.sub(r"\W+", "_", lemma).strip("_")
                    assertion = AssertionType.PAST if tok.tag_ == "VBD" else AssertionType.STATE
                    confidence = 0.6
                if not predicate:
                    continue
                facts.append(
                    CandidateFact(
                        subject=subj,
                        subject_type=_ent_type(subjects[0]),
                        predicate=predicate,
                        relation_text=lemma,
                        object=obj,
                        object_type=_ent_type(obj_tok),
                        assertion=assertion,
                        confidence=confidence,
                        evidence=sent.text.strip(),
                        extractor="dependency",
                    )
                )
        return facts

    @staticmethod
    def _objects(verb):  # type: ignore[no-untyped-def]
        for child in verb.children:
            if child.dep_ in {"dobj", "attr", "oprd"}:
                yield "", child
            elif child.dep_ in {"prep", "agent"}:
                for gchild in child.children:
                    if gchild.dep_ == "pobj":
                        yield child.lemma_.lower(), gchild

    @staticmethod
    def _phrase(tok) -> str:  # type: ignore[no-untyped-def]
        if tok.ent_type_ and tok.ent_iob_ in {"B", "I"}:
            ent = next((e for e in tok.doc.ents if e.start <= tok.i < e.end), None)
            if ent is not None:
                return normalize_name(ent.text)
        mods = [c for c in tok.lefts if c.dep_ in {"compound", "amod", "nmod"}]
        words = [*(m.text for m in mods), tok.text]
        text = normalize_name(" ".join(words))
        return text if tok.pos_ == "PROPN" else text.lower()


def _ent_type(tok) -> EntityType:  # type: ignore[no-untyped-def]
    from kg_memory.extraction.entity_extractor import NER_TYPE_MAP

    return NER_TYPE_MAP.get(tok.ent_type_, EntityType.CONCEPT)


class LLMRelationExtractor:
    """Ask a generative LLM for triples; tolerate and log malformed JSON."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def extract(self, text: str) -> list[CandidateFact]:
        from kg_memory.llm.prompt_templates import extraction_messages

        response = self.llm.generate(extraction_messages(text, sorted(PREDICATES)))
        return parse_llm_triples(response.text, evidence=text)


def parse_llm_triples(raw: str, evidence: str = "") -> list[CandidateFact]:
    """Parse ``[{"subject":..,"predicate":..,"object":..,"assertion":..}]`` from LLM text."""
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not match:
        log.warning("LLM extraction returned no JSON list: %.80s", raw)
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        log.warning("LLM extraction returned malformed JSON: %.80s", raw)
        return []
    facts: list[CandidateFact] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        subj, pred, obj = (str(item.get(k, "")).strip() for k in ("subject", "predicate", "object"))
        if not (subj and pred and obj):
            continue
        try:
            assertion = AssertionType(str(item.get("assertion", "state")).lower())
        except ValueError:
            assertion = AssertionType.STATE
        predicate = re.sub(r"\W+", "_", pred.lower()).strip("_")
        facts.append(
            CandidateFact(
                subject=normalize_name(subj),
                predicate=predicate,
                relation_text=pred,
                object=normalize_name(obj),
                object_type=_object_type(predicate),
                assertion=assertion,
                confidence=0.8,
                evidence=evidence,
                extractor="llm",
            )
        )
    return facts
