"""Converters from the official benchmark files to :class:`Episode` objects.

Raw files are downloaded by ``scripts/prepare_data.py`` into ``data/raw/`` and
are never committed.  See ``docs/dataset_documentation.md`` for licences,
sources and every preprocessing decision made here.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from kg_memory.core.schemas import Episode, MemoryItem, QAExample

# ------------------------------------------------------------------------------------- LoCoMo
LOCOMO_CATEGORIES = {1: "multi_hop", 2: "temporal", 3: "open_domain", 4: "single_hop", 5: "adversarial"}


def _locomo_date(text: str) -> datetime | None:
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    return None


def convert_locomo(path: Path, include_adversarial: bool = False) -> list[Episode]:
    """One episode per LoCoMo conversation; one memory item per dialogue turn.

    Image-sharing turns keep their BLIP caption (``[shares an image: ...]``) because
    some questions are answerable only from it.  Category 5 (adversarial, no gold
    answer) is excluded by default, following common practice for QA scoring.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    episodes = []
    for sample in data:
        conv = sample["conversation"]
        sid = sample["sample_id"]
        items: list[MemoryItem] = []
        n_sessions = max(int(m.group(1)) for k in conv if (m := re.fullmatch(r"session_(\d+)", k)))
        for s in range(1, n_sessions + 1):
            turns = conv.get(f"session_{s}") or []
            when = _locomo_date(conv.get(f"session_{s}_date_time", ""))
            for turn in turns:
                text = turn["text"]
                if turn.get("blip_caption"):
                    text = f"{text} [shares an image: {turn['blip_caption']}]"
                items.append(
                    MemoryItem(
                        item_id=f"{sid}:{turn['dia_id']}",
                        text=text,
                        timestamp=when,
                        source=f"chat:{turn['speaker']}",
                        speaker=turn["speaker"],
                        metadata={"session": s},
                    )
                )
        questions = []
        for i, qa in enumerate(sample["qa"]):
            cat = LOCOMO_CATEGORIES.get(qa["category"], str(qa["category"]))
            if cat == "adversarial" and not include_adversarial:
                continue
            answer = qa.get("answer", qa.get("adversarial_answer", ""))
            evidence = [f"{sid}:{e.strip()}" for e in qa.get("evidence", []) if e.strip()]
            questions.append(
                QAExample(
                    question_id=f"{sid}:q{i:04d}",
                    question=qa["question"],
                    answers=[str(answer)],
                    category=cat,
                    evidence_ids=evidence,
                    metadata={"evidence_groups": [[e] for e in evidence]},
                )
            )
        episodes.append(Episode(episode_id=sid, dataset="locomo", items=items, questions=questions))
    return episodes


# -------------------------------------------------------------------------------- LongMemEval
def _lme_date(text: str) -> datetime | None:
    try:
        return datetime.strptime(re.sub(r"\s*\(\w+\)\s*", " ", text).strip(), "%Y/%m/%d %H:%M")
    except ValueError:
        return None


def convert_longmemeval(path: Path, per_type: int = 10, seed: int = 42) -> list[Episode]:
    """Stratified sample of LongMemEval_S: ``per_type`` non-abstention questions per type.

    Each question is its own episode (its own ~115k-token haystack).  Items are
    turns with ids ``<session_id>::t<idx>``; ``has_answer`` turns are the gold
    evidence and ``answer_session_ids`` give session-level evidence, matching the
    official retrieval protocol (abstention questions are skipped there too).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    by_type: dict[str, list[dict]] = defaultdict(list)
    for inst in data:
        if inst["question_id"].endswith("_abs"):
            continue
        by_type[inst["question_type"]].append(inst)
    rng = random.Random(seed)
    chosen = []
    for qtype in sorted(by_type):
        pool = sorted(by_type[qtype], key=lambda x: x["question_id"])
        chosen.extend(rng.sample(pool, min(per_type, len(pool))))
    episodes = []
    for inst in chosen:
        items: list[MemoryItem] = []
        evidence: list[str] = []
        for sess_id, date, session in zip(
            inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"], strict=True
        ):
            when = _lme_date(date)
            for t, turn in enumerate(session):
                item_id = f"{sess_id}::t{t}"
                items.append(
                    MemoryItem(
                        item_id=item_id,
                        text=turn["content"],
                        timestamp=when,
                        source=f"chat:{turn['role']}",
                        speaker="User" if turn["role"] == "user" else "Assistant",
                    )
                )
                if turn.get("has_answer"):
                    evidence.append(item_id)
        q = QAExample(
            question_id=inst["question_id"],
            question=inst["question"],
            answers=[str(inst["answer"])],
            category=inst["question_type"],
            evidence_ids=evidence,
            as_of=_lme_date(inst.get("question_date", "")),
            metadata={"session_evidence": list(inst["answer_session_ids"]), "evidence_groups": [[e] for e in evidence]},
        )
        episodes.append(Episode(episode_id=inst["question_id"], dataset="longmemeval", items=items, questions=[q]))
    return episodes


# ---------------------------------------------------------------------------------- HotpotQA
def convert_hotpotqa(path: Path, n_tune: int = 100, n_test: int = 300, seed: int = 42) -> dict[str, list[Episode]]:
    """Disjoint random ``tune`` / ``test`` subsets of the HotpotQA *dev* (distractor) set.

    The official test set has no public labels, so the dev set is the evaluation
    pool; a separate ``tune`` slice is used for any development decision.
    Each question is an episode whose memory is its 10 paragraphs (2 gold + 8
    distractors); gold evidence = the supporting-fact paragraphs.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    splits = {"tune": idx[:n_tune], "test": idx[n_tune : n_tune + n_test]}
    out: dict[str, list[Episode]] = {}
    for split, ids in splits.items():
        episodes = []
        for i in ids:
            ex = data[i]
            qid = ex["_id"]
            items = [
                MemoryItem(item_id=f"{qid}::{title}", text=f"{title}: {''.join(sents).strip()}", source="wikipedia")
                for title, sents in ex["context"]
            ]
            gold_titles = list(dict.fromkeys(t for t, _ in ex["supporting_facts"]))
            evidence = [f"{qid}::{t}" for t in gold_titles]
            q = QAExample(
                question_id=qid,
                question=ex["question"],
                answers=[ex["answer"]],
                category=f"{ex['type']}",
                evidence_ids=evidence,
                metadata={"evidence_groups": [[e] for e in evidence], "level": ex.get("level")},
            )
            episodes.append(Episode(episode_id=qid, dataset="hotpotqa", items=items, questions=[q]))
        out[split] = episodes
    return out
