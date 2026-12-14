#!/usr/bin/env python3
"""Build deterministic, split JSONL data from plain-text K-only transcripts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASR_FIXES = [
    (re.compile(r"\b(?:j\.?\s*)?krish\s*na\s*m\s*(?:ur|or|ar)\s*th?i(?:'s|s)?\b", re.I), "Krishnamurti"),
    (re.compile(r"\bkrishnamurti\s*s\b", re.I), "Krishnamurti's"),
    (re.compile(r"\bson+on\b", re.I), "Saanen"),
    (re.compile(r"\bbrock\s*wood\b", re.I), "Brockwood"),
    (re.compile(r"\b(madras|chennai)\b", re.I), lambda match: match.group(1).title()),
    (re.compile(r"\[(?:music|applause|laughter|inaudible|silence)\]", re.I), ""),
    (re.compile(r"\((?:music|applause|laughter|inaudible)\)", re.I), ""),
    (re.compile(r"[ \t\u00a0]+"), " "),
]
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def normalise(text: str) -> str:
    """Flatten whitespace and apply lightweight transcript corrections."""
    text = text.replace("\n", " ").replace("\r", " ")
    for pattern, replacement in ASR_FIXES:
        text = pattern.sub(replacement, text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def chunk_text(text: str, min_words: int, max_words: int) -> list[str]:
    """Group sentences into bounded chunks, splitting unusually long sentences."""
    sentences = [sentence for sentence in SENTENCE_END.split(text) if sentence.strip()]
    chunks: list[str] = []
    current: list[str] = []
    word_count = 0

    for sentence in sentences:
        words = sentence.split()
        if len(words) > max_words:
            if current:
                chunks.append(" ".join(current))
                current, word_count = [], 0
            chunks.extend(
                " ".join(words[index : index + max_words])
                for index in range(0, len(words), max_words)
            )
        elif current and word_count + len(words) > max_words:
            chunks.append(" ".join(current))
            current, word_count = [sentence], len(words)
        else:
            current.append(sentence)
            word_count += len(words)

    if current:
        chunks.append(" ".join(current))
    return [chunk.strip() for chunk in chunks if min_words <= len(chunk.split()) <= max_words]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "k_only")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "k_only_completion")
    parser.add_argument("--min-words", type=int, default=120)
    parser.add_argument("--max-words", type=int, default=700)
    parser.add_argument("--valid-frac", type=float, default=0.02)
    parser.add_argument("--test-frac", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.min_words < 1 or args.max_words < args.min_words:
        parser.error("word limits must satisfy 1 <= min-words <= max-words")
    if args.valid_frac < 0 or args.test_frac < 0 or args.valid_frac + args.test_frac >= 1:
        parser.error("validation and test fractions must be non-negative and sum to less than 1")
    if not args.input.is_dir():
        parser.error(f"input directory does not exist: {args.input}")

    source_files = sorted(args.input.glob("*.json"))
    if not source_files:
        parser.error(f"no .json-named text files found in {args.input}")

    documents: list[dict[str, str | int]] = []
    skipped: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    for path in source_files:
        text = normalise(path.read_text(encoding="utf-8"))
        word_count = len(text.split())
        if word_count < args.min_words:
            skipped["too_short"] += 1
            continue

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            skipped["duplicate"] += 1
            continue
        seen_hashes.add(digest)
        documents.append({"source": path.name, "sha256": digest, "text": text, "words": word_count})

    if not documents:
        parser.error("no usable documents remain after filtering")

    rng = random.Random(args.seed)
    shuffled = documents.copy()
    rng.shuffle(shuffled)
    valid_count = max(1, round(len(shuffled) * args.valid_frac))
    test_count = max(1, round(len(shuffled) * args.test_frac))
    split_documents = {
        "valid": shuffled[:valid_count],
        "test": shuffled[valid_count : valid_count + test_count],
        "train": shuffled[valid_count + test_count :],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str | int]] = []
    stats: dict = {
        "input_dir": str(args.input),
        "seed": args.seed,
        "min_words": args.min_words,
        "max_words": args.max_words,
        "documents_found": len(source_files),
        "documents_used": len(documents),
        "skipped": dict(skipped),
        "splits": {},
    }

    for split_name, split_docs in split_documents.items():
        output_path = args.out / f"{split_name}.jsonl"
        example_count = 0
        word_total = 0
        with output_path.open("w", encoding="utf-8") as output_file:
            for document in split_docs:
                chunks = chunk_text(str(document["text"]), args.min_words, args.max_words)
                for chunk_index, chunk in enumerate(chunks):
                    output_file.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
                    chunk_words = len(chunk.split())
                    example_count += 1
                    word_total += chunk_words
                    manifest.append(
                        {
                            "split": split_name,
                            "source": document["source"],
                            "sha256": document["sha256"],
                            "chunk_index": chunk_index,
                            "words": chunk_words,
                        }
                    )
        stats["splits"][split_name] = {
            "documents": len(split_docs),
            "examples": example_count,
            "words": word_total,
            "approx_tokens": int(word_total * 1.32),
        }

    with (args.out / "manifest.jsonl").open("w", encoding="utf-8") as manifest_file:
        for row in manifest:
            manifest_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats["median_words_per_document"] = int(statistics.median(int(doc["words"]) for doc in documents))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())