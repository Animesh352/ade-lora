"""Download ADE-Corpus-V2 (Gurulingappa et al., 2012) and verify checksums.

The files are fetched from a public GitHub mirror at a pinned commit. The
Hugging Face copy (ade_corpus_v2) drops the PubMed IDs, which this project
needs for a document-disjoint split, so it is not used.

Usage: python scripts/download_data.py [--out data/raw]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "2851af96e26050cf551a2e1f716ff861f7b1059b"
BASE = f"https://raw.githubusercontent.com/trunghlt/AdverseDrugReaction/{COMMIT}/ADE-Corpus-V2"
FILES = {
    "DRUG-AE.rel": "542cdc483ccc94927762eaf2c9a8ecac49a6c10037dda2895be6a6e20160f75a",
    "ADE-NEG.txt": "8f506c159042ce354fbf26981dc39971dde8f09b1158d94106eab1e516e53fcf",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        dest = out / name
        if not dest.exists() or sha256(dest) != digest:
            print(f"downloading {name}")
            urllib.request.urlretrieve(f"{BASE}/{name}", dest)
        got = sha256(dest)
        if got != digest:
            print(f"checksum mismatch for {name}: {got}", file=sys.stderr)
            return 1
        print(f"ok {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
