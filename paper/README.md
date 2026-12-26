# Paper draft

`paper.md` is a workshop-style draft (≈ 6 pages when typeset). It is **not submitted and not
peer-reviewed**. Every number in it is copied from `results/tables/*.csv` produced by
`experiments/compare_results.py`; when results are regenerated, update the numbers from those files.

Suggested venues to consider (check each call's scope and deadlines before submitting): a student
research workshop at an ACL-family conference, or a workshop on knowledge graphs / memory for LLM
agents.

To typeset: `pandoc paper.md -o paper.pdf --citeproc` (references are written inline in IEEE style,
so no `.bib` file is needed), or move the text into the venue's LaTeX template.
