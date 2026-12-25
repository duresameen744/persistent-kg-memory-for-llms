"""Failure categorisation and case extraction.

Every incorrect answer is assigned exactly one category, checked in order:

``conflict_missed``   the question has an injected contradiction but no flag was raised
``false_conflict``    a flag was raised on a question without a contradiction (counted even if correct)
``no_context``        the system returned no evidence at all
``retrieval_miss``    no gold answer string occurs in the evidence given to the reader
``reader_error``      a gold answer occurs in the evidence but the reader chose another span
"""

from __future__ import annotations

import pandas as pd


def categorise(row: pd.Series) -> str:
    if row.get("expect_conflict") and not row.get("conflict_flagged"):
        return "conflict_missed"
    if row.get("conflict_flagged") and not row.get("expect_conflict"):
        return "false_conflict"
    if row.get("expect_conflict"):
        return "correct"
    if row.get("contains") == 1.0:
        return "correct"
    if not row.get("n_evidence"):
        return "no_context"
    if row.get("answer_in_context") == 1.0:
        return "reader_error"
    return "retrieval_miss"


def error_table(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each outcome category per system (and dataset)."""
    df = df.copy()
    df["outcome"] = df.apply(categorise, axis=1)
    table = df.groupby(["dataset", "system", "outcome"]).size().unstack(fill_value=0)
    return table.div(table.sum(axis=1), axis=0).round(3)


def failure_cases(df: pd.DataFrame, per_group: int = 3, seed: int = 0) -> str:
    """Markdown with sampled failures per (dataset, system, category, outcome)."""
    df = df.copy()
    df["outcome"] = df.apply(categorise, axis=1)
    lines = ["# Sampled failure cases", ""]
    bad = df[df["outcome"] != "correct"]
    for (dataset, system, outcome), grp in bad.groupby(["dataset", "system", "outcome"]):
        lines.append(f"## {dataset} / {system} / {outcome} ({len(grp)} cases)")
        for _, r in grp.sample(min(per_group, len(grp)), random_state=seed).iterrows():
            lines.append(f"- **[{r['category']}]** {r['question']}")
            lines.append(f"  - gold: `{r['gold']}` | answer: `{r['answer']}`")
            if r.get("notes"):
                lines.append(f"  - notes: {r['notes']}")
            ev = str(r.get("top_evidence") or "")[:400].replace("\n", " ")
            lines.append(f"  - top evidence: {ev}")
        lines.append("")
    return "\n".join(lines)
