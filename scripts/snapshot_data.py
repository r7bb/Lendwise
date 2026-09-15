"""Pushes the raw dataset to cloud storage under its version tag.

    python scripts/snapshot_data.py --bucket gs://your-bucket

Local training does not need this: data/raw/train.csv is committed and
src/lendwise/data.py hashes it on every run. What this adds is the copy that
Phase 3's Cloud Run job and Phase 4's CI runner read, neither of which has the
repository's working tree.

The object key includes the content hash, so re-running against an edited file
writes a new object rather than overwriting the one an existing model was
trained on. That is the property that keeps "which rows produced this model"
answerable after the fact.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lendwise.config import load_config  # noqa: E402
from lendwise.data import snapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bucket", required=True, help="destination, e.g. gs://lendwise-data"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the upload without performing it",
    )
    args = parser.parse_args()

    cfg = load_config()
    version = snapshot(cfg)
    raw = cfg.path("raw_data")
    manifest = cfg.path("snapshot_dir") / f"{version.tag}.json"

    bucket = args.bucket.rstrip("/")
    destination = f"{bucket}/datasets/{version.tag}/{version.sha256[:12]}"

    print(f"dataset   {version.id}")
    print(f"rows      {version.n_rows:,}  columns {version.n_columns}")
    print(f"target    {destination}/")

    for source in (raw, manifest):
        command = ["gcloud", "storage", "cp", str(source), f"{destination}/{source.name}"]
        if args.dry_run:
            print("  would run:", " ".join(command))
            continue
        result = subprocess.run(command)
        if result.returncode != 0:
            print(f"upload failed for {source.name}", file=sys.stderr)
            return result.returncode

    if not args.dry_run:
        print("uploaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
