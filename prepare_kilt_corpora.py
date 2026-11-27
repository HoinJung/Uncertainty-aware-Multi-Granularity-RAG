#!/usr/bin/env python3
"""Rebuild the paper's NQ and HotpotQA corpora from the official KILT files."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


MANIFEST_DIR = Path(__file__).resolve().parent / "corpus_manifests"
POSITIVE_COUNTS = {"nq": 4274, "hotpotqa": 10519}
DISTRACTOR_COUNT = 10_000


def positive_ids(validation_path: Path) -> set[str]:
    with validation_path.open(encoding="utf-8") as handle:
        return {
            str(provenance["wikipedia_id"])
            for line in handle
            if line.strip()
            for output in json.loads(line).get("output") or []
            for provenance in output.get("provenance") or []
            if provenance.get("wikipedia_id")
        }


def load_manifest(dataset: str, validation_path: Path) -> list[str]:
    ids = (MANIFEST_DIR / f"{dataset}.txt").read_text(encoding="utf-8").splitlines()
    positive_count = POSITIVE_COUNTS[dataset]
    expected_count = positive_count + DISTRACTOR_COUNT
    if len(ids) != expected_count or len(set(ids)) != expected_count:
        raise ValueError(f"{dataset}: expected {expected_count:,} unique manifest IDs")
    if positive_ids(validation_path) != set(ids[:positive_count]):
        raise ValueError(f"{validation_path}: provenance IDs do not match the experiment manifest")
    return ids


def collect_documents(wikipedia: Path, required_ids: set[str]) -> dict[str, dict]:
    documents = {}
    remaining = required_ids.copy()
    with wikipedia.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            article = json.loads(line)
            doc_id = str(article["wikipedia_id"])
            if doc_id not in remaining:
                continue
            documents[doc_id] = {
                "doc_id": doc_id,
                "title": article["wikipedia_title"] or "",
                "text": "\n\n".join(article["text"]),
            }
            remaining.remove(doc_id)
            if not remaining:
                return documents
    missing = ", ".join(sorted(remaining)[:5])
    raise ValueError(f"{wikipedia}: missing {len(remaining):,} manifest IDs (e.g. {missing})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wikipedia", type=Path, required=True, help="KILT kilt_knowledgesource.json")
    parser.add_argument("--validation-dir", type=Path, required=True, help="Directory containing KILT *-dev-kilt.jsonl files")
    parser.add_argument("--output-dir", type=Path, default=Path("kilt_data_processing"))
    parser.add_argument("--datasets", nargs="+", choices=POSITIVE_COUNTS, default=list(POSITIVE_COUNTS))
    args = parser.parse_args()

    validation_paths = {dataset: args.validation_dir / f"{dataset}-dev-kilt.jsonl" for dataset in args.datasets}
    manifests = {dataset: load_manifest(dataset, path) for dataset, path in validation_paths.items()}
    required_ids = {doc_id for ids in manifests.values() for doc_id in ids}
    print(f"Scanning {args.wikipedia} for {len(required_ids):,} Wikipedia documents", flush=True)
    documents = collect_documents(args.wikipedia, required_ids)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temp_dir:
        for dataset, ids in manifests.items():
            staging = Path(temp_dir) / dataset
            staging.mkdir()
            with (staging / "corpus.jsonl").open("w", encoding="utf-8") as handle:
                for doc_id in ids:
                    handle.write(json.dumps(documents[doc_id], ensure_ascii=False) + "\n")
            shutil.copyfile(validation_paths[dataset], staging / "validation.jsonl")
        for dataset, ids in manifests.items():
            output = args.output_dir / dataset
            output.mkdir(exist_ok=True)
            for path in (Path(temp_dir) / dataset).iterdir():
                path.replace(output / path.name)
            print(f"{output}: wrote {len(ids):,} documents and validation.jsonl")


if __name__ == "__main__":
    main()
