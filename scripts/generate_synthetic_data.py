"""Generate the SYNTHETIC controlled benchmark (dev and test splits use disjoint seeds).

Usage:
    uv run python scripts/generate_synthetic_data.py --dev 5 --test 10

Writes data/synthetic/synthetic_{dev,test}.jsonl (committed; generated, not collected)
and copies them to data/processed/ where the experiment runners read them.
"""

from __future__ import annotations

import argparse
import shutil

from kg_memory.data.base import DATA_DIR, save_episodes
from kg_memory.data.synthetic import generate_split

DEV_SEED, TEST_SEED = 1000, 2000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", type=int, default=5)
    parser.add_argument("--test", type=int, default=10)
    args = parser.parse_args()
    for split, n, seed in (("dev", args.dev, DEV_SEED), ("test", args.test, TEST_SEED)):
        episodes = generate_split(split, n, seed)
        path = DATA_DIR / "synthetic" / f"synthetic_{split}.jsonl"
        save_episodes(episodes, path)
        (DATA_DIR / "processed").mkdir(parents=True, exist_ok=True)
        shutil.copy(path, DATA_DIR / "processed" / path.name)
        n_q = sum(len(e.questions) for e in episodes)
        n_i = sum(len(e.items) for e in episodes)
        print(f"[synthetic] {split}: {n} episodes, {n_i} items, {n_q} questions -> {path}")


if __name__ == "__main__":
    main()
