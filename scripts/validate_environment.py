"""Check the environment and (optionally) pre-download the models used by the experiments.

    uv run python scripts/validate_environment.py                    # report only
    uv run python scripts/validate_environment.py --download-models  # also cache models (needs network once)

Experiments then run with HF_HUB_OFFLINE=1 so a network failure cannot change a run.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

PACKAGES = [
    "torch",
    "transformers",
    "sentence-transformers",
    "qdrant-client",
    "networkx",
    "spacy",
    "en-core-web-sm",
    "fastapi",
    "pydantic",
    "pandas",
    "matplotlib",
]
MODELS = {
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "reader": "distilbert/distilbert-base-cased-distilled-squad",
}


def tool(name: str, *args: str) -> str:
    path = shutil.which(name)
    if not path:
        return "not found"
    try:
        out = subprocess.run([path, *args], capture_output=True, text=True, timeout=20, check=False)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return "found (version unknown)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download-models", action="store_true")
    args = parser.parse_args()
    import psutil

    print(f"python   {platform.python_version()} ({sys.executable})")
    print(f"platform {platform.platform()}")
    print(f"cpu      {os.cpu_count()} logical cores, RAM {psutil.virtual_memory().total / 2**30:.1f} GB")
    for name, flag in (("uv", "--version"), ("git", "--version"), ("gh", "--version")):
        print(f"{name:<8} {tool(name, flag)}")
    ok = True
    for pkg in PACKAGES:
        try:
            print(f"  {pkg:<22} {version(pkg)}")
        except PackageNotFoundError:
            print(f"  {pkg:<22} MISSING")
            ok = False
    import torch

    print(f"torch device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if args.download_models:
        os.environ.pop("HF_HUB_OFFLINE", None)
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        SentenceTransformer(MODELS["embedding"])
        AutoTokenizer.from_pretrained(MODELS["reader"])
        AutoModelForQuestionAnswering.from_pretrained(MODELS["reader"])
        print("models cached:", ", ".join(MODELS.values()))
    import spacy

    spacy.load("en_core_web_sm")
    print("spaCy en_core_web_sm: ok")
    print("environment OK" if ok else "environment INCOMPLETE - run `uv sync`")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
