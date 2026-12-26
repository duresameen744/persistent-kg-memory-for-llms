"""Aggregate every run in results/raw/ into tables (CSV + Markdown), figures and error analysis.

    uv run python experiments/compare_results.py

Only results that exist on disk are reported; nothing is estimated or filled in.
"""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from _common import setup_logging

from kg_memory.core.config import PROJECT_ROOT
from kg_memory.evaluation.error_analysis import error_table, failure_cases
from kg_memory.evaluation.metrics import bootstrap_ci, paired_bootstrap_pvalue

RAW = PROJECT_ROOT / "results" / "raw"
TABLES = PROJECT_ROOT / "results" / "tables"
FIGS = PROJECT_ROOT / "results" / "figures"

# Fixed system order and fixed categorical colours (validated default palette, light surface).
SYSTEM_ORDER = ["vanilla", "rag", "kg_basic", "kg_enhanced", "kg_hybrid"]
LABELS = {
    "vanilla": "Vanilla",
    "rag": "Vector RAG",
    "kg_basic": "KG basic",
    "kg_enhanced": "KG enhanced",
    "kg_hybrid": "KG enhanced + hybrid",
}
COLORS = {
    "vanilla": "#257de0",
    "rag": "#f47230",
    "kg_basic": "#00b894",
    "kg_enhanced": "#f2a600",
    "kg_hybrid": "#ee7fac",
}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
DATASET_ORDER = ["synthetic", "hotpotqa", "locomo", "longmemeval"]


def load_runs(kind: str) -> pd.DataFrame:
    frames = []
    for path in sorted(RAW.glob(f"*_{kind}*/questions.csv")):
        if "_dev_" in path.parent.name or "_tune_" in path.parent.name:
            continue  # development runs are never reported
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_episodes(kind: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(RAW.glob(f"*_test_{kind}*/episodes.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def ordered(df: pd.DataFrame, col: str = "system") -> pd.DataFrame:
    order = {s: i for i, s in enumerate(SYSTEM_ORDER)}
    return df.sort_values(col, key=lambda s: s.map(lambda x: order.get(x, 99)))


def fmt_ci(values: pd.Series) -> str:
    vals = values.dropna().astype(float).tolist()
    if not vals:
        return "-"
    mean, lo, hi = bootstrap_ci(vals, n_boot=1000)
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"


def write(df: pd.DataFrame, name: str, index: bool = True) -> str:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)
    md = df.to_markdown(index=index, floatfmt=".3f")
    (TABLES / f"{name}.md").write_text(md + "\n", encoding="utf-8")
    return md


# ------------------------------------------------------------------------------------------ tables
def main_tables(q: pd.DataFrame) -> list[str]:
    out = []
    for ds in [d for d in DATASET_ORDER if d in set(q["dataset"])]:
        d = ordered(q[q["dataset"] == ds])
        rows = []
        for system, g in d.groupby("system", sort=False):
            row = {
                "system": system,
                "n": len(g),
                "accuracy (contains) [95% CI]": fmt_ci(g["contains"]),
                "EM": g["em"].mean(),
                "F1": g["f1"].mean(),
                "semantic sim.": g["semantic_sim"].mean(),
                "answer in context": g["answer_in_context"].mean(),
            }
            for col in ["recall@5", "hit@5", "recall_all@5", "mrr", "ndcg@5", "sess_recall_any@5", "sess_recall_all@5"]:
                if col in g and g[col].notna().any():
                    row[col] = g[col].mean()
            row["latency ms"] = 1000 * g["latency_s"].mean()
            row["context tokens"] = g["prompt_tokens"].mean()
            rows.append(row)
        table = pd.DataFrame(rows).set_index("system")
        out.append(f"### {ds}\n\n" + write(table, f"main_{ds}"))
        cat = d.pivot_table(index="category", columns="system", values="contains", aggfunc="mean")
        cat = cat[[s for s in SYSTEM_ORDER if s in cat.columns]]
        cat["n"] = d[d["system"] == d["system"].iloc[0]].groupby("category").size()
        out.append(f"#### {ds}: accuracy (contains) by category\n\n" + write(cat, f"by_category_{ds}"))
    return out


def significance(q: pd.DataFrame) -> str:
    rows = []
    for ds in [d for d in DATASET_ORDER if d in set(q["dataset"])]:
        d = q[q["dataset"] == ds]
        base = d[d["system"] == "rag"].set_index("question_id")
        for system in [s for s in SYSTEM_ORDER if s != "rag" and s in set(d["system"])]:
            other = d[d["system"] == system].set_index("question_id")
            for metric in ["contains", "hit@5"]:
                if metric not in d or base[metric].isna().all():
                    continue
                joined = base[[metric]].add_suffix("_rag").join(other[[metric]].add_suffix("_sys")).dropna()
                if joined.empty:
                    continue
                a, b = joined[f"{metric}_sys"].tolist(), joined[f"{metric}_rag"].tolist()
                rows.append(
                    {
                        "dataset": ds,
                        "system": system,
                        "metric": metric,
                        "n": len(joined),
                        "system mean": sum(a) / len(a),
                        "rag mean": sum(b) / len(b),
                        "difference": (sum(a) - sum(b)) / len(a),
                        "p (paired bootstrap)": paired_bootstrap_pvalue(a, b, n_boot=2000),
                    }
                )
    return write(pd.DataFrame(rows), "significance_vs_rag", index=False) if rows else ""


def memory_tables(q: pd.DataFrame, e: pd.DataFrame) -> list[str]:
    out = []
    s = q[q["dataset"] == "synthetic"]
    if s.empty:
        return out
    rows = []
    for system, g in ordered(s).groupby("system", sort=False):
        conf, nonconf = g[g["expect_conflict"]], g[~g["expect_conflict"]]
        rows.append(
            {
                "system": system,
                "recall acc.": g[g["category"] == "recall"]["contains"].mean(),
                "multi-hop acc.": g[g["category"] == "multi_hop"]["contains"].mean(),
                "multi-hop recall_all@5": g[g["category"] == "multi_hop"]["recall_all@5"].mean(),
                "temporal current acc.": g[g["category"] == "temporal_current"]["contains"].mean(),
                "historical acc.": g[g["category"] == "temporal_history"]["contains"].mean(),
                "change-date acc.": g[g["category"] == "temporal_when"]["contains"].mean(),
                "conflict flagged (recall)": conf["conflict_flagged"].mean(),
                "false conflict rate": nonconf["conflict_flagged"].mean(),
            }
        )
    out.append(
        "### Memory-specific behaviour (synthetic test)\n\n"
        + write(pd.DataFrame(rows).set_index("system"), "memory_synthetic")
    )
    es = e[e["dataset"] == "synthetic"] if not e.empty else e
    if not es.empty and "mem_facts_stored" in es:
        rows = []
        for system, g in ordered(es).groupby("system", sort=False):
            row = {
                "system": system,
                "fact statements (gold)": g["n_fact_statements"].sum(),
                "distinct facts (gold)": g["n_unique_facts"].sum(),
                "candidate facts extracted": g["mem_candidate_facts"].sum(),
                "facts stored": g["mem_facts_stored"].sum(),
                "stored / distinct": g["mem_facts_stored"].sum() / g["n_unique_facts"].sum(),
                "contradiction records": g["mem_contradictions"].sum(),
            }
            if "cd_tp" in g and g["cd_tp"].notna().any():
                tp, pred, gold = g["cd_tp"].sum(), g["cd_pred"].sum(), g["cd_gold"].sum()
                p = tp / pred if pred else 0.0
                r = tp / gold if gold else 0.0
                row.update(
                    {
                        "detector precision": p,
                        "detector recall": r,
                        "detector F1": 2 * p * r / (p + r) if p + r else 0.0,
                        "false flags on updates/multi-valued": g["cd_false_on_updates"].sum(),
                    }
                )
            rows.append(row)
        out.append(
            "### Storage and contradiction detection (synthetic test)\n\n"
            + write(pd.DataFrame(rows).set_index("system"), "storage_contradiction_synthetic")
        )
    return out


def ablation_table() -> str:
    paths = sorted(RAW.glob("*_test_ablation*/questions.csv"))
    if not paths:
        return ""
    q = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    e = pd.concat([pd.read_csv(p.parent / "episodes.csv") for p in paths], ignore_index=True)
    rows = []
    for system, g in q.groupby("system", sort=False):
        conf, nonconf = g[g["expect_conflict"]], g[~g["expect_conflict"]]
        ge = e[e["system"] == system]
        row = {
            "variant": system.removeprefix("abl_"),
            "accuracy": g["contains"].mean(),
            "temporal current": g[g["category"] == "temporal_current"]["contains"].mean(),
            "historical": g[g["category"] == "temporal_history"]["contains"].mean(),
            "multi-hop": g[g["category"] == "multi_hop"]["contains"].mean(),
            "hit@5": g["hit@5"].mean(),
            "conflict recall": conf["conflict_flagged"].mean(),
            "false conflict rate": nonconf["conflict_flagged"].mean(),
            "facts stored": ge["mem_facts_stored"].sum(),
        }
        if "cd_tp" in ge and ge["cd_tp"].notna().any():
            tp, pred, gold = ge["cd_tp"].sum(), ge["cd_pred"].sum(), ge["cd_gold"].sum()
            row["detector P"] = tp / pred if pred else 0.0
            row["detector R"] = tp / gold if gold else 0.0
        rows.append(row)
    return "### Ablations (synthetic test)\n\n" + write(pd.DataFrame(rows).set_index("variant"), "ablation_synthetic")


def efficiency_table() -> str:
    path = RAW / "efficiency" / "efficiency.csv"
    if not path.exists():
        return ""
    df = pd.read_csv(path)
    df["system"] = df["system"].replace({"graph_memory": "kg_enhanced"})
    return "### Efficiency scaling (synthetic, mock reader)\n\n" + write(
        df.set_index(["n_sessions", "system"]), "efficiency"
    )


# ------------------------------------------------------------------------------------------ figures
def _style(ax) -> None:  # type: ignore[no-untyped-def]
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_figure(q: pd.DataFrame, metric: str, title: str, fname: str) -> None:
    datasets = [d for d in DATASET_ORDER if d in set(q["dataset"]) and q[q["dataset"] == d][metric].notna().any()]
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.2 * len(datasets), 3.4), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], datasets, strict=True):
        d = q[q["dataset"] == ds]
        systems = [s for s in SYSTEM_ORDER if s in set(d["system"])]
        means, errs = [], []
        for s in systems:
            m, lo, hi = bootstrap_ci(d[d["system"] == s][metric].dropna().astype(float).tolist(), n_boot=500)
            means.append(m)
            errs.append((m - lo, hi - m))
        x = range(len(systems))
        ax.bar(x, means, width=0.72, color=[COLORS[s] for s in systems], edgecolor="white", linewidth=2)
        ax.errorbar(x, means, yerr=list(zip(*errs, strict=True)), fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
        for xi, m, (_, up) in zip(x, means, errs, strict=True):
            if not math.isnan(m):  # label sits above the CI cap so the two never overlap
                top = m + (0 if math.isnan(up) else up)
                ax.text(xi, top + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(list(x), [LABELS[s].replace(" + ", "\n+ ") for s in systems], rotation=35, ha="right", fontsize=8)
        ax.set_title(ds, fontsize=10, color=TEXT)
        ax.set_ylim(0, 1.08)
        _style(ax)
    axes[0][0].set_ylabel(title, fontsize=9, color=TEXT)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / fname, dpi=160)
    plt.close(fig)


def recall_curve_figure(q: pd.DataFrame) -> None:
    datasets = [d for d in DATASET_ORDER if d in set(q["dataset"]) and "hit@1" in q]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.2 * len(datasets), 3.2), sharey=True, squeeze=False)
    ks = [1, 3, 5, 10]
    for ax, ds in zip(axes[0], datasets, strict=True):
        d = q[q["dataset"] == ds]
        for s in [s for s in SYSTEM_ORDER if s in set(d["system"]) and s != "vanilla"]:
            g = d[d["system"] == s]
            ax.plot(
                ks,
                [g[f"hit@{k}"].mean() for k in ks],
                color=COLORS[s],
                linewidth=2,
                marker="o",
                markersize=5,
                label=LABELS[s],
            )
        ax.set_title(ds, fontsize=10, color=TEXT)
        ax.set_xticks(ks)
        ax.set_xlabel("k", fontsize=9, color=MUTED)
        ax.set_ylim(0, 1.02)
        _style(ax)
    axes[0][0].set_ylabel("Hit@k (gold evidence in top k)", fontsize=9, color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=len(labels), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))  # legend above the panels, clear of every line
    fig.savefig(FIGS / "retrieval_hit_at_k.png", dpi=160)
    plt.close(fig)


def synthetic_category_figure(q: pd.DataFrame) -> None:
    s = q[q["dataset"] == "synthetic"]
    if s.empty:
        return
    cats = ["recall", "multi_hop", "temporal_current", "temporal_history", "temporal_when"]
    systems = [x for x in SYSTEM_ORDER if x in set(s["system"])]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    width = 0.8 / len(systems)
    for i, sys_ in enumerate(systems):
        g = s[s["system"] == sys_]
        vals = [g[g["category"] == c]["contains"].mean() for c in cats]
        ax.bar(
            [c + i * width for c in range(len(cats))],
            vals,
            width=width * 0.92,
            color=COLORS[sys_],
            label=LABELS[sys_],
            edgecolor="white",
            linewidth=1,
        )
    ax.set_xticks([c + 0.4 - width / 2 for c in range(len(cats))], [c.replace("_", " ") for c in cats], fontsize=9)
    ax.set_ylabel("Accuracy (gold answer in output)", fontsize=9, color=TEXT)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False, ncol=len(systems), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "synthetic_by_category.png", dpi=160)
    plt.close(fig)


def efficiency_figure() -> None:
    path = RAW / "efficiency" / "efficiency.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df["system"] = df["system"].replace({"graph_memory": "kg_enhanced"})
    panels = [
        ("ingest_ms_per_item", "Ingest time per item (ms)"),
        ("retrieval_ms_median", "Median retrieval latency (ms)"),
        ("stored_units", "Stored facts / chunks"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, (col, label) in zip(axes, panels, strict=True):
        for s in [x for x in SYSTEM_ORDER if x in set(df["system"])]:
            g = df[df["system"] == s].sort_values("n_items")
            ax.plot(g["n_items"], g[col], color=COLORS[s], linewidth=2, marker="o", markersize=5, label=LABELS[s])
        ax.set_xlabel("memory items ingested", fontsize=9, color=MUTED)
        ax.set_title(label, fontsize=10, color=TEXT)
        _style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGS / "efficiency_scaling.png", dpi=160)
    plt.close(fig)


def main() -> None:
    setup_logging()
    q = pd.concat([load_runs("baselines"), load_runs("graph")], ignore_index=True)
    e = pd.concat([load_episodes("baselines"), load_episodes("graph")], ignore_index=True)
    sections = []
    if not q.empty:
        q["system"] = q["system"].replace({"graph_memory": "kg_enhanced"})
        if not e.empty:
            e["system"] = e["system"].replace({"graph_memory": "kg_enhanced"})
        sections += main_tables(q)
        sections += memory_tables(q, e)
        sig = significance(q)
        if sig:
            sections.append("### Paired bootstrap tests against vector RAG\n\n" + sig)
        err = error_table(q)
        sections.append("### Outcome categories (share of questions)\n\n" + write(err, "error_categories"))
        (TABLES / "failure_cases.md").write_text(failure_cases(q), encoding="utf-8")
        bar_figure(q, "contains", "Accuracy (gold answer in output)", "accuracy_by_dataset.png")
        bar_figure(q, "hit@5", "Hit@5 (gold evidence retrieved)", "hit5_by_dataset.png")
        recall_curve_figure(q)
        synthetic_category_figure(q)
    for extra in (ablation_table(), efficiency_table()):
        if extra:
            sections.append(extra)
    efficiency_figure()
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "ALL_RESULTS.md").write_text(
        "# Results (generated by experiments/compare_results.py)\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8"
    )
    meta = sorted(p.parent.name for p in RAW.glob("*/run_meta.json"))
    print(json.dumps({"runs": meta, "tables": str(TABLES), "figures": str(FIGS)}, indent=2))


if __name__ == "__main__":
    main()
