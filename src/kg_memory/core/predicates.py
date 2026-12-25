"""Predicate schema: canonical relations, their cardinality and surface paraphrases.

Cardinality drives temporal updating and contradiction detection:

* ``functional``  - one value at a time (lives_in, works_at).  A new value can be an
  *update* (the old fact's validity is closed) or a *contradiction*.
* ``immutable``   - one value forever (born_in).  Any second value is a contradiction.
* ``multi``       - many simultaneous values (speaks, friend_of).  Never contradictory.

Surface patterns are deliberately limited.  The synthetic benchmark also uses
paraphrases that are *not* listed here (see ``data/synthetic.py``) so that the
extraction layer is not evaluated only on phrasings it was written for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from kg_memory.core.schemas import AssertionType

Cardinality = Literal["functional", "immutable", "multi"]


@dataclass(frozen=True)
class PredicateSpec:
    name: str
    cardinality: Cardinality
    description: str
    symmetric: bool = False
    object_kind: Literal["name", "phrase"] = "name"
    # surface phrase -> assertion type.  Phrases may use "{S}" / "{O}" placeholders
    # implicitly: the extractor builds "{S} <phrase> {O}" unless the phrase starts
    # with "'s" (possessive form "{S}'s current city is {O}").
    patterns: dict[str, AssertionType] = field(default_factory=dict)
    # lemmatised verb phrases produced by the dependency extractor
    lemmas: dict[str, AssertionType] = field(default_factory=dict)


S, C, P = AssertionType.STATE, AssertionType.CHANGE, AssertionType.PAST

PREDICATES: dict[str, PredicateSpec] = {
    spec.name: spec
    for spec in [
        PredicateSpec(
            "lives_in",
            "functional",
            "the city where a person lives",
            patterns={
                "lives in": S,
                "is living in": S,
                "is a resident of": S,
                "resides in": S,
                "'s current city is": S,
                "'s home is in": S,
                "moved to": C,
                "has moved to": C,
                "relocated to": C,
                "has relocated to": C,
                "used to live in": P,
                "previously lived in": P,
            },
            lemmas={"live in": S, "reside in": S, "move to": C, "relocate to": C},
        ),
        PredicateSpec(
            "works_at",
            "functional",
            "the organisation that employs a person",
            patterns={
                "works at": S,
                "works for": S,
                "is employed by": S,
                "is an employee of": S,
                "'s employer is": S,
                "joined": C,
                "has joined": C,
                "started working at": C,
                "started a new job at": C,
                "used to work at": P,
                "previously worked at": P,
                "left": P,
            },
            lemmas={"work at": S, "work for": S, "employ by": S, "join": C, "leave": P},
        ),
        PredicateSpec(
            "located_in",
            "functional",
            "the city where an organisation is headquartered",
            patterns={
                "is headquartered in": S,
                "has its headquarters in": S,
                "is located in": S,
                "'s headquarters are in": S,
            },
            lemmas={"headquarter in": S, "locate in": S},
        ),
        PredicateSpec(
            "born_in",
            "immutable",
            "the city where a person was born",
            patterns={"was born in": S, "is a native of": S, "'s birthplace is": S},
            lemmas={"bear in": S},
        ),
        PredicateSpec(
            "reports_to",
            "functional",
            "a person's manager",
            patterns={"reports to": S, "is managed by": S, "'s manager is": S},
            lemmas={"report to": S, "manage by": S},
        ),
        PredicateSpec(
            "sibling_of",
            "multi",
            "a brother or sister",
            symmetric=True,
            patterns={
                "is the sister of": S,
                "is the brother of": S,
                "is a sibling of": S,
                "'s sister is": S,
                "'s brother is": S,
            },
        ),
        PredicateSpec(
            "friend_of",
            "multi",
            "a friend",
            symmetric=True,
            patterns={"is a friend of": S, "is friends with": S, "'s friend is": S},
        ),
        PredicateSpec(
            "married_to",
            "functional",
            "a spouse",
            symmetric=True,
            patterns={"is married to": S, "married": C, "'s spouse is": S},
            lemmas={"marry": C},
        ),
        PredicateSpec(
            "speaks",
            "multi",
            "a language a person speaks",
            patterns={"speaks": S, "is fluent in": S},
            lemmas={"speak": S},
        ),
        PredicateSpec(
            "enjoys",
            "multi",
            "a hobby",
            object_kind="phrase",
            patterns={"enjoys": S, "likes": S, "loves": S, "is into": S},
            lemmas={"enjoy": S, "like": S, "love": S},
        ),
        PredicateSpec(
            "studied_at",
            "multi",
            "a university a person attended",
            patterns={"studied at": S, "graduated from": S, "is an alumnus of": S},
            lemmas={"study at": S, "graduate from": S},
        ),
    ]
}

LEMMA_INDEX: dict[str, tuple[str, AssertionType]] = {
    lemma: (spec.name, assertion) for spec in PREDICATES.values() for lemma, assertion in spec.lemmas.items()
}


# Question words that signal which predicate a question is about (used to boost facts).
PREDICATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "lives_in": ("live", "lives", "living", "city", "resident", "reside", "home", "move", "moved", "moving"),
    "works_at": ("work", "works", "working", "employ", "employer", "job", "company", "employed"),
    "located_in": ("headquarter", "headquartered", "headquarters", "located", "based"),
    "born_in": ("born", "birthplace", "native"),
    "reports_to": ("manager", "report", "reports", "boss", "managed"),
    "sibling_of": ("sister", "brother", "sibling"),
    "friend_of": ("friend", "friends"),
    "married_to": ("married", "spouse", "wife", "husband"),
    "speaks": ("speak", "speaks", "language", "languages"),
    "enjoys": ("hobby", "hobbies", "enjoy", "enjoys", "like", "likes", "love"),
    "studied_at": ("study", "studied", "university", "graduate", "graduated", "alumnus"),
}


def predicates_in_question(question: str) -> set[str]:
    """Predicates whose keywords occur in ``question`` (lower-cased word match)."""
    words = set(question.lower().replace("?", " ").replace("'s", " ").split())
    return {p for p, kws in PREDICATE_KEYWORDS.items() if words.intersection(kws)}


def cardinality(predicate: str) -> Cardinality:
    """Cardinality of a predicate; open (unknown) predicates are treated as ``multi``."""
    spec = PREDICATES.get(predicate)
    return spec.cardinality if spec else "multi"


def is_symmetric(predicate: str) -> bool:
    spec = PREDICATES.get(predicate)
    return bool(spec and spec.symmetric)
