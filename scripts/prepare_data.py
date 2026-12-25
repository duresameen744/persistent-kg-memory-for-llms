"""Download the public benchmarks, verify checksums, and write processed episode files.

Usage:
    uv run python scripts/prepare_data.py                 # all datasets
    uv run python scripts/prepare_data.py --only locomo hotpotqa

Raw files go to data/raw/ (git-ignored; licences forbid or discourage redistribution).
Processed files go to data/processed/<dataset>_<split>.jsonl (also git-ignored).
Licences and sources are documented in docs/dataset_documentation.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from kg_memory.data.base import DATA_DIR, save_episodes
from kg_memory.data.benchmarks import convert_hotpotqa, convert_locomo, convert_longmemeval

RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

SOURCES = {
    "locomo": {
        # pinned to the last commit that touched the file (2024-08-10); licence CC BY-NC 4.0
        "url": "https://raw.githubusercontent.com/snap-research/locomo/"
        "cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json",
        "file": "locomo10.json",
        "sha256": None,  # recorded on first download in data/raw/CHECKSUMS.json
    },
    "longmemeval": {
        # cleaned release (2025/09), MIT licence; sha256 = Hugging Face LFS object id
        "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
        "file": "longmemeval_s_cleaned.json",
        "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    },
    "hotpotqa": {
        # official HotpotQA organisation on Hugging Face (the original CMU server was unreachable);
        # distractor setting, dev/validation split; licence CC BY-SA 4.0
        "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
        "1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
        "file": "hotpot_dev_distractor.parquet",
        "sha256": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str) -> Path:
    src = SOURCES[name]
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / src["file"]
    if not path.exists():
        print(f"[{name}] downloading {src['url']}")
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(src["url"]) as resp, tmp.open("wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
        tmp.replace(path)
    digest = sha256(path)
    if src["sha256"] and digest != src["sha256"]:
        sys.exit(f"[{name}] checksum mismatch: {digest} != {src['sha256']}")
    sums_path = RAW / "CHECKSUMS.json"
    sums = json.loads(sums_path.read_text()) if sums_path.exists() else {}
    sums[src["file"]] = digest
    sums_path.write_text(json.dumps(sums, indent=2))
    print(f"[{name}] ok sha256={digest[:16]}...")
    return path


def hotpot_records(path: Path) -> list[dict]:
    """Parquet rows -> the original HotpotQA JSON record layout."""
    import pandas as pd

    rows = []
    for r in pd.read_parquet(path).to_dict("records"):
        rows.append(
            {
                "_id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "type": r["type"],
                "level": r["level"],
                "supporting_facts": list(
                    zip(r["supporting_facts"]["title"], map(int, r["supporting_facts"]["sent_id"]), strict=True)
                ),
                "context": [
                    [str(t), [str(x) for x in s]]
                    for t, s in zip(r["context"]["title"], r["context"]["sentences"], strict=True)
                ],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=sorted(SOURCES), default=sorted(SOURCES))
    parser.add_argument("--lme-per-type", type=int, default=10, help="LongMemEval questions per type")
    parser.add_argument("--hotpot-test", type=int, default=300)
    parser.add_argument("--hotpot-tune", type=int, default=100)
    args = parser.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)

    if "locomo" in args.only:
        episodes = convert_locomo(download("locomo"))
        save_episodes(episodes, PROCESSED / "locomo_test.jsonl")
        print(f"[locomo] {len(episodes)} conversations, {sum(len(e.questions) for e in episodes)} questions")
    if "longmemeval" in args.only:
        episodes = convert_longmemeval(download("longmemeval"), per_type=args.lme_per_type)
        save_episodes(episodes, PROCESSED / "longmemeval_test.jsonl")
        print(f"[longmemeval] {len(episodes)} questions (stratified by type)")
    if "hotpotqa" in args.only:
        path = download("hotpotqa")
        tmp = RAW / "hotpot_dev_distractor.json"
        tmp.write_text(json.dumps(hotpot_records(path)), encoding="utf-8")
        splits = convert_hotpotqa(tmp, n_tune=args.hotpot_tune, n_test=args.hotpot_test)
        for split, episodes in splits.items():
            save_episodes(episodes, PROCESSED / f"hotpotqa_{split}.jsonl")
            print(f"[hotpotqa] {split}: {len(episodes)} questions")


if __name__ == "__main__":
    main()
