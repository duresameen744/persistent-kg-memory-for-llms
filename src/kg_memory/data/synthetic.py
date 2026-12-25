"""SYNTHETIC controlled benchmark ("SynthMem") for memory-specific behaviours.

Everything in this module is synthetic: fictional people and organisations,
templated statements and a known ground-truth timeline.  It exists to test
behaviours that public benchmarks do not isolate - temporal updates,
contradictions, paraphrased duplicates and multi-hop chains - with exact gold
labels.  It is *not* a substitute for LoCoMo / LongMemEval / HotpotQA.

Design choices that keep it honest:

* about 15 % of fact statements use paraphrases that are **not** in the
  extractor's lexicon (``HELD_OUT`` below), so extraction errors are possible;
* updates come in three flavours: explicit ("moved to"), implicit (a plain
  restatement months later) and past-tense ("used to live in");
* contradictions are injected only where the truth is genuinely ambiguous
  (two sources, same time window, or two birthplaces);
* small talk mentioning the same people and cities is mixed in as distractors.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from kg_memory.core.schemas import Episode, MemoryItem, QAExample

FIRST = [
    "Amara",
    "Bilal",
    "Chiara",
    "Dmitri",
    "Esra",
    "Farid",
    "Greta",
    "Hiroshi",
    "Ines",
    "Jonas",
    "Kavya",
    "Lukas",
    "Mei",
    "Nikolai",
    "Olusegun",
    "Priya",
    "Rafael",
    "Selin",
    "Tomasz",
    "Uzma",
    "Valentina",
    "Wei",
    "Yara",
    "Zoltan",
]
LAST = [
    "Okafor",
    "Siddiqui",
    "Rossi",
    "Volkov",
    "Demir",
    "Haddad",
    "Lindqvist",
    "Tanaka",
    "Moreau",
    "Becker",
    "Iyer",
    "Novak",
    "Chen",
    "Petrov",
    "Adeyemi",
    "Raman",
    "Duarte",
    "Kaya",
    "Kowalski",
    "Qureshi",
    "Bianchi",
    "Zhang",
    "Nasser",
    "Farkas",
]
CITIES = [
    "Lahore",
    "Berlin",
    "Lisbon",
    "Oslo",
    "Nairobi",
    "Osaka",
    "Dublin",
    "Prague",
    "Toronto",
    "Vienna",
    "Madrid",
    "Krakow",
    "Helsinki",
    "Porto",
]
ORGS = [
    "Nimbus Labs",
    "Quartz Analytics",
    "Helio Systems",
    "Arbor Robotics",
    "Corvid Health",
    "Lumen Bank",
    "Tessera Games",
    "Orchid Pharma",
    "Kestrel Logistics",
    "Basalt Energy",
]
LANGS = ["French", "German", "Urdu", "Spanish", "Japanese", "Swahili", "Portuguese", "Polish", "Turkish"]
HOBBIES = ["painting", "rock climbing", "chess", "pottery", "birdwatching", "sailing", "baking", "cycling"]

# (template, in_extractor_lexicon).  {s}=subject, {o}=object.  "1p" = first-person form.
TEMPLATES: dict[str, dict[str, list[tuple[str, bool]]]] = {
    "lives_in": {
        "state": [
            ("{s} lives in {o}.", True),
            ("{s} is a resident of {o}.", True),
            ("{s}'s current city is {o}.", True),
            ("{s} resides in {o}.", True),
            ("{s} has made a home in {o}.", False),
            ("{s} is settled in {o} these days.", False),
        ],
        "state1p": [
            ("I live in {o}.", True),
            ("I'm living in {o} at the moment.", True),
            ("These days I call {o} home.", False),
        ],
        "change": [
            ("{s} moved to {o}.", True),
            ("{s} has relocated to {o}.", True),
            ("{s} packed up and headed to {o} for good.", False),
        ],
        "change1p": [("I just moved to {o}!", True), ("I have relocated to {o}.", True)],
        "past": [("{s} used to live in {o}.", True), ("{s} previously lived in {o}.", True)],
    },
    "works_at": {
        "state": [
            ("{s} works at {o}.", True),
            ("{s} works for {o}.", True),
            ("{s} is employed by {o}.", True),
            ("{s}'s employer is {o}.", True),
            ("{s} is on the payroll of {o}.", False),
            ("{s} earns a living at {o}.", False),
        ],
        "state1p": [("I work at {o}.", True), ("I'm an employee of {o}.", False)],
        "change": [
            ("{s} joined {o}.", True),
            ("{s} started a new job at {o}.", True),
            ("{s} took up a position at {o}.", False),
        ],
        "change1p": [("I joined {o} this month.", True), ("I started working at {o}.", True)],
        "past": [("{s} used to work at {o}.", True), ("{s} previously worked at {o}.", True)],
    },
    "located_in": {
        "state": [
            ("{s} is headquartered in {o}.", True),
            ("{s} has its headquarters in {o}.", True),
            ("The head office of {s} sits in {o}.", False),
        ],
    },
    "born_in": {
        "state": [
            ("{s} was born in {o}.", True),
            ("{s} is a native of {o}.", True),
            ("{s} grew up as a child of {o}.", False),
        ],
        "state1p": [("I was born in {o}.", True)],
    },
    "reports_to": {
        "state": [
            ("{s} reports to {o}.", True),
            ("{s}'s manager is {o}.", True),
            ("{s} is managed by {o}.", True),
            ("{o} supervises {s}.", False),
        ],
        "state1p": [("My manager is {o}.", True)],
    },
    "sibling_of": {
        "state": [
            ("{s} is the sister of {o}.", True),
            ("{s} is a sibling of {o}.", True),
            ("{s} and {o} grew up in the same family.", False),
        ],
    },
    "speaks": {
        "state": [
            ("{s} speaks {o}.", True),
            ("{s} is fluent in {o}.", True),
            ("{s} can hold a conversation in {o}.", False),
        ],
        "state1p": [("I speak {o}.", True)],
        "add": [("{s} also speaks {o} now.", True), ("{s} is now fluent in {o} as well.", True)],
    },
    "enjoys": {
        "state": [("{s} enjoys {o}.", True), ("{s} loves {o}.", True), ("{s} spends weekends on {o}.", False)],
        "state1p": [("I really enjoy {o}.", True)],
    },
}

FILLER = [
    "{p} said the food in {c} was amazing.",
    "{p} visited {c} for a conference last week.",
    "{p} is reading a novel set in {c}.",
    "{p} thinks the weather in {c} has been strange lately.",
    "{p} watched a documentary about {h}.",
    "{p} recommended a cafe near the station.",
    "{p} asked whether anyone has tried {h}.",
    "{p} and {q} had lunch together.",
]
PERSON_TEMPLATE_SUBJECT_IS_PERSON = {"lives_in", "works_at", "born_in", "reports_to", "speaks", "enjoys"}


@dataclass
class _Stmt:
    session: int
    text: str
    speaker: str | None
    source: str
    facts: list[tuple[str, str, str]]
    seen_template: bool
    item_id: str = ""


@dataclass
class _World:
    people: list[str]
    orgs: list[str]
    cities: list[str]
    hq: dict[str, str]
    born: dict[str, str]
    manager: dict[str, str]
    siblings: dict[str, str]
    langs: dict[str, list[str]]
    hobby: dict[str, str]
    # (person, predicate) -> list of (value, start_session)
    timeline: dict[tuple[str, str], list[tuple[str, int]]] = field(default_factory=lambda: defaultdict(list))


class SyntheticGenerator:
    def __init__(
        self,
        seed: int,
        n_people: int = 12,
        n_sessions: int = 30,
        session_gap_days: int = 21,
        held_out_rate: float = 0.15,
        first_person_rate: float = 0.3,
    ) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.n_people = n_people
        self.n_sessions = n_sessions
        self.gap = session_gap_days
        self.held_out_rate = held_out_rate
        self.first_person_rate = first_person_rate
        self.start = datetime(2022, 1, 3, 9, 0)
        self.stmts: list[_Stmt] = []

    # ------------------------------------------------------------------ helpers
    def _date(self, session: int, minute: int = 0) -> datetime:
        return self.start + timedelta(days=session * self.gap, minutes=minute)

    def _pick_template(self, pred: str, kind: str) -> tuple[str, bool]:
        options = TEMPLATES[pred][kind]
        seen = [t for t in options if t[1]]
        unseen = [t for t in options if not t[1]]
        if unseen and self.rng.random() < self.held_out_rate:
            return self.rng.choice(unseen)
        return self.rng.choice(seen)

    def _say(
        self, session: int, pred: str, kind: str, s: str, o: str, source: str | None = None, speaker: str | None = None
    ) -> _Stmt:
        """Render one statement; first-person when the subject is a person and chance allows."""
        first_person = (
            source is None
            and pred in PERSON_TEMPLATE_SUBJECT_IS_PERSON
            and f"{kind}1p" in TEMPLATES[pred]
            and self.rng.random() < self.first_person_rate
        )
        if first_person:
            tpl, seen = self._pick_template(pred, f"{kind}1p")
            text, speaker, src = tpl.format(o=o), s, f"chat:{s}"
        else:
            tpl, seen = self._pick_template(pred, kind)
            if speaker is None:
                speaker = self.rng.choice([p for p in self.world.people if p != s and p != o])
            text, src = tpl.format(s=s, o=o), source or f"chat:{speaker}"
        stmt = _Stmt(session, text, speaker, src, [(s, pred, o)], seen)
        self.stmts.append(stmt)
        return stmt

    # ------------------------------------------------------------------ world
    def _build_world(self) -> _World:
        r = self.rng
        firsts = r.sample(FIRST, self.n_people)
        lasts = r.sample(LAST, self.n_people)
        people = [f"{f} {lname}" for f, lname in zip(firsts, lasts, strict=True)]
        orgs = r.sample(ORGS, 6)
        cities = r.sample(CITIES, 8)
        hq = {o: r.choice(cities) for o in orgs}
        born = {p: r.choice(cities) for p in people}
        manager = {p: r.choice([q for q in people if q != p]) for p in people}
        shuffled = people[:]
        r.shuffle(shuffled)
        siblings: dict[str, str] = {}
        for a, b in [(shuffled[0], shuffled[1]), (shuffled[2], shuffled[3])]:
            siblings[a], siblings[b] = b, a
        langs = {p: [r.choice(LANGS)] for p in people}
        hobby = {p: r.choice(HOBBIES) for p in people}
        return _World(people, orgs, cities, hq, born, manager, siblings, langs, hobby)

    # ------------------------------------------------------------------ generation
    def generate(self, episode_id: str) -> Episode:
        r = self.rng
        self.world = w = self._build_world()
        early = max(3, self.n_sessions // 3)
        evid: dict[tuple[str, str, str], list[_Stmt]] = defaultdict(list)

        def say(*args, **kw) -> _Stmt:  # type: ignore[no-untyped-def]
            st = self._say(*args, **kw)
            for f in st.facts:
                evid[f].append(st)
            return st

        # static and initial facts, each stated 1-3 times in the early third
        for org in w.orgs:
            say(
                r.randrange(early),
                "located_in",
                "state",
                org,
                w.hq[org],
                source="note:company_directory",
                speaker="Directory",
            )
        for p in w.people:
            city, org = r.choice(w.cities), r.choice(w.orgs)
            w.timeline[(p, "lives_in")].append((city, 0))
            w.timeline[(p, "works_at")].append((org, 0))
            for pred, obj in [
                ("lives_in", city),
                ("works_at", org),
                ("born_in", w.born[p]),
                ("reports_to", w.manager[p]),
                ("speaks", w.langs[p][0]),
                ("enjoys", w.hobby[p]),
            ]:
                for _ in range(r.choice([1, 2, 2, 3])):
                    say(r.randrange(early), pred, "state", p, obj)
            if p in w.siblings and p < w.siblings[p]:
                say(r.randrange(early), "sibling_of", "state", p, w.siblings[p])

        movers = r.sample(w.people, 7)
        explicit_movers, implicit_movers, job_changers = movers[:3], movers[3:5], movers[5:7]
        rest = [p for p in w.people if p not in movers]
        conflict_people = rest[:2]
        born_conflicts = rest[2:3]
        multi_lang = rest[3:6]
        changes: dict[tuple[str, str], tuple[str, str, int, _Stmt]] = {}

        for p in explicit_movers:
            old = w.timeline[(p, "lives_in")][-1][0]
            new = r.choice([c for c in w.cities if c != old])
            s = r.randrange(early + 1, self.n_sessions - 4)
            st = say(s, "lives_in", "change", p, new)
            w.timeline[(p, "lives_in")].append((new, s))
            changes[(p, "lives_in")] = (old, new, s, st)
            if r.random() < 0.7:
                say(r.randrange(s + 1, self.n_sessions), "lives_in", "past", p, old)
            say(r.randrange(s + 1, self.n_sessions), "lives_in", "state", p, new)
        for p in implicit_movers:
            old = w.timeline[(p, "lives_in")][-1][0]
            new = r.choice([c for c in w.cities if c != old])
            s = r.randrange(early + 3, self.n_sessions - 2)
            st = say(s, "lives_in", "state", p, new)
            w.timeline[(p, "lives_in")].append((new, s))
            changes[(p, "lives_in")] = (old, new, s, st)
        for p in job_changers:
            old = w.timeline[(p, "works_at")][-1][0]
            new = r.choice([o for o in w.orgs if o != old])
            s = r.randrange(early + 1, self.n_sessions - 4)
            st = say(s, "works_at", "change", p, new)
            w.timeline[(p, "works_at")].append((new, s))
            changes[(p, "works_at")] = (old, new, s, st)
            say(r.randrange(s + 1, self.n_sessions), "works_at", "state", p, new)

        conflicts: dict[tuple[str, str], list[str]] = {}
        for p in conflict_people:
            cur = w.timeline[(p, "works_at")][-1][0]
            other = r.choice([o for o in w.orgs if o != cur])
            s = r.randrange(early + 2, self.n_sessions - 1)
            st1 = self._say(s, "works_at", "state", p, cur, source="hr_record", speaker="HR")
            st2 = self._say(s, "works_at", "state", p, other)
            for st in (st1, st2):
                evid[st.facts[0]].append(st)
            conflicts[(p, "works_at")] = [cur, other]
        for p in born_conflicts:
            other = r.choice([c for c in w.cities if c != w.born[p]])
            say(r.randrange(early, self.n_sessions), "born_in", "state", p, other)
            conflicts[(p, "born_in")] = [w.born[p], other]
        for p in multi_lang:
            lang = r.choice([lg for lg in LANGS if lg not in w.langs[p]])
            w.langs[p].append(lang)
            say(r.randrange(early, self.n_sessions), "speaks", "add", p, lang)

        # distractor small talk
        for s in range(self.n_sessions):
            for _ in range(r.randint(2, 4)):
                p, q = r.sample(w.people, 2)
                text = r.choice(FILLER).format(p=p, q=q, c=r.choice(w.cities), h=r.choice(HOBBIES))
                self.stmts.append(_Stmt(s, text, None, "note:smalltalk", [], True))

        # order, ids, items
        self.stmts.sort(key=lambda st: st.session)
        items: list[MemoryItem] = []
        minute_in_session: dict[int, int] = defaultdict(int)
        for idx, st in enumerate(self.stmts):
            st.item_id = f"{episode_id}:m{idx:04d}"
            minute_in_session[st.session] += 1
            items.append(
                MemoryItem(
                    item_id=st.item_id,
                    text=st.text,
                    timestamp=self._date(st.session, minute_in_session[st.session]),
                    source=st.source,
                    speaker=st.speaker if st.source.startswith("chat:") else None,
                    metadata={"session": st.session, "seen_template": st.seen_template, "facts": st.facts},
                )
            )

        end = self._date(self.n_sessions + 1)
        questions = self._questions(episode_id, w, evid, changes, conflicts, end, born_conflicts)
        n_unique = len({f for st in self.stmts for f in st.facts})
        n_statements = sum(len(st.facts) for st in self.stmts)
        gold_pairs = [[p, pred] for (p, pred) in conflicts]
        nonconflict = [[p, "lives_in"] for p in explicit_movers + implicit_movers]
        nonconflict += [[p, "works_at"] for p in job_changers] + [[p, "speaks"] for p in multi_lang]
        return Episode(
            episode_id=episode_id,
            dataset="synthetic",
            items=items,
            questions=questions,
            metadata={
                "synthetic": True,
                "seed": self.seed,
                "gold_conflicts": gold_pairs,
                "gold_nonconflicts": nonconflict,
                "n_fact_statements": n_statements,
                "n_unique_facts": n_unique,
                "held_out_statements": sum(1 for st in self.stmts if st.facts and not st.seen_template),
            },
        )

    def _questions(self, eid, w, evid, changes, conflicts, end, born_conflicts) -> list[QAExample]:  # type: ignore[no-untyped-def]
        r = self.rng
        qs: list[QAExample] = []

        def ids(*facts: tuple[str, str, str]) -> tuple[list[str], list[list[str]]]:
            groups = [[st.item_id for st in evid[f]] for f in facts]
            return [i for g in groups for i in g], groups

        def add(
            cat: str, q: str, answers: list[str], facts: list[tuple[str, str, str]], conflict: bool = False
        ) -> None:
            flat, groups = ids(*facts)
            if not conflict and any(not g for g in groups):
                return  # a required fact was never stated
            qs.append(
                QAExample(
                    question_id=f"{eid}:q{len(qs):03d}",
                    question=q,
                    answers=answers,
                    category=cat,
                    evidence_ids=flat,
                    as_of=end,
                    expect_conflict=conflict,
                    metadata={"evidence_groups": groups},
                )
            )

        def current(p: str, pred: str) -> str:
            return w.timeline[(p, pred)][-1][0]

        stable = [p for p in w.people if p not in born_conflicts]
        for p in r.sample(stable, min(6, len(stable))):
            add("recall", f"Where was {p} born?", [w.born[p]], [(p, "born_in", w.born[p])])
        for p in r.sample(w.people, 4):
            add("recall", f"Who does {p} report to?", [w.manager[p]], [(p, "reports_to", w.manager[p])])
        for p in r.sample(w.people, 3):
            add("recall", f"What hobby does {p} enjoy?", [w.hobby[p]], [(p, "enjoys", w.hobby[p])])

        no_conflict = [p for p in w.people if (p, "works_at") not in conflicts]
        for p in r.sample(no_conflict, min(5, len(no_conflict))):
            org = current(p, "works_at")
            add(
                "multi_hop",
                f"In which city is the company that {p} works for headquartered?",
                [w.hq[org]],
                [(p, "works_at", org), (org, "located_in", w.hq[org])],
            )
        for p in r.sample(w.people, 4):
            m = w.manager[p]
            add(
                "multi_hop",
                f"Where does {p}'s manager live?",
                [current(m, "lives_in")],
                [(p, "reports_to", m), (m, "lives_in", current(m, "lives_in"))],
            )
        for p in [q for q in w.siblings if q < w.siblings[q]]:
            sib = w.siblings[p]
            if (sib, "works_at") in conflicts:
                continue
            org = current(sib, "works_at")
            pair = (p, "sibling_of", sib)
            add("multi_hop", f"Which company employs the sibling of {p}?", [org], [pair, (sib, "works_at", org)])

        for (p, pred), (old, new, _s, st) in changes.items():
            noun = "live" if pred == "lives_in" else "work"
            add("temporal_current", f"Where does {p} {noun} now?", [new], [(p, pred, new)])
            if pred == "lives_in":
                add("temporal_history", f"Where did {p} live before moving to {new}?", [old], [(p, pred, old)])
            else:
                add("temporal_history", f"Where did {p} previously work?", [old], [(p, pred, old)])
            if st.text and any(k in st.text for k in ("moved", "relocated", "joined", "started", "headed", "took up")):
                when_q = f"When did {p} move to {new}?" if pred == "lives_in" else f"When did {p} join {new}?"
                qs.append(
                    QAExample(
                        question_id=f"{eid}:q{len(qs):03d}",
                        question=when_q,
                        answers=[self._date(st.session).date().isoformat()],
                        category="temporal_when",
                        evidence_ids=[st.item_id],
                        as_of=end,
                        metadata={"evidence_groups": [[st.item_id]]},
                    )
                )

        for (p, pred), values in conflicts.items():
            q = f"Where does {p} work?" if pred == "works_at" else f"Where was {p} born?"
            add("contradiction", q, values, [(p, pred, v) for v in values], conflict=True)
        return qs


def generate_split(split: str, n_episodes: int, base_seed: int) -> list[Episode]:
    """``dev`` and ``test`` use disjoint seed ranges so tuning never sees test episodes."""
    return [SyntheticGenerator(seed=base_seed + i).generate(f"synth-{split}-{i:02d}") for i in range(n_episodes)]
