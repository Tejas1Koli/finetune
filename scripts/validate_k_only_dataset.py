#!/usr/bin/env python3
"""Validate K-only JSONL splits and report aggregate, non-text metadata."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


SPLITS = ("train", "valid", "test")


def validate_dataset(dataset_dir: Path, min_words: int, max_words: int) -> tuple[dict, list[str]]:
    errors: list[str] = []
    split_stats: dict[str, dict[str, int | None]] = {}
    row_counts: Counter[str] = Counter()

    for split in SPLITS:
        path = dataset_dir / f"{split}.jsonl"
        word_total = 0
        min_observed: int | None = None
        max_observed: int | None = None
        if not path.is_file():
            errors.append(f"missing split file: {path.name}")
            split_stats[split] = {"rows": 0, "words": 0, "min_words": None, "max_words": None}
            continue

        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    errors.append(f"{path.name}:{line_number}: invalid JSON")
                    continue

                if not isinstance(record, dict):
                    errors.append(f"{path.name}:{line_number}: row must be a JSON object")
                    continue
                text = record.get("text")
                if not isinstance(text, str) or not text.strip():
                    errors.append(f"{path.name}:{line_number}: text must be non-empty")
                    continue

                word_count = len(text.split())
                row_counts[split] += 1
                word_total += word_count
                min_observed = word_count if min_observed is None else min(min_observed, word_count)
                max_observed = word_count if max_observed is None else max(max_observed, word_count)
                if not min_words <= word_count <= max_words:
                    errors.append(
                        f"{path.name}:{line_number}: word count outside {min_words}..{max_words}"
                    )

        split_stats[split] = {
            "rows": row_counts[split],
            "words": word_total,
            "min_words": min_observed,
            "max_words": max_observed,
        }

    manifest_path = dataset_dir / "manifest.jsonl"
    manifest_counts: Counter[str] = Counter()
    sources: dict[str, set[str]] = {split: set() for split in SPLITS}
    hashes: dict[str, set[str]] = {split: set() for split in SPLITS}
    if not manifest_path.is_file():
        errors.append("missing manifest.jsonl")
    else:
        with manifest_path.open(encoding="utf-8") as manifest:
            for line_number, line in enumerate(manifest, 1):
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    errors.append(f"manifest.jsonl:{line_number}: invalid JSON")
                    continue
                if not isinstance(entry, dict):
                    errors.append(f"manifest.jsonl:{line_number}: row must be a JSON object")
                    continue
                split = entry.get("split")
                source = entry.get("source")
                if split not in SPLITS or not isinstance(source, str) or not source:
                    errors.append(f"manifest.jsonl:{line_number}: invalid split or source")
                    continue
                manifest_counts[split] += 1
                sources[split].add(source)
                digest = entry.get("sha256")
                if isinstance(digest, str) and digest:
                    hashes[split].add(digest)

    for split in SPLITS:
        if manifest_counts[split] != row_counts[split]:
            errors.append(f"{split}: manifest rows do not match JSONL rows")

    source_overlaps: list[str] = []
    hash_overlaps: list[str] = []
    for index, first in enumerate(SPLITS):
        for second in SPLITS[index + 1 :]:
            if sources[first] & sources[second]:
                source_overlaps.append(f"{first}/{second}")
            if hashes[first] & hashes[second]:
                hash_overlaps.append(f"{first}/{second}")
    if source_overlaps:
        errors.append("source documents cross splits: " + ", ".join(source_overlaps))
    if hash_overlaps:
        errors.append("source hashes cross splits: " + ", ".join(hash_overlaps))

    summary = {
        "dataset_dir": dataset_dir.as_posix(),
        "split_rows": dict(row_counts),
        "total_rows": sum(row_counts.values()),
        "total_words": sum(int(stats["words"] or 0) for stats in split_stats.values()),
        "splits": split_stats,
        "manifest_rows": sum(manifest_counts.values()),
        "source_documents_by_split": {split: len(sources[split]) for split in SPLITS},
        "source_split_overlaps": source_overlaps,
        "hash_split_overlaps": hash_overlaps,
        "valid": not errors,
        "errors": errors,
    }
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", nargs="?", type=Path, default=Path("data/k_only_completion"))
    parser.add_argument("--min-words", type=int, default=120)
    parser.add_argument("--max-words", type=int, default=700)
    args = parser.parse_args()

    summary, errors = validate_dataset(args.dataset_dir, args.min_words, args.max_words)
    print(json.dumps(summary, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())