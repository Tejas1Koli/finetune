#!/usr/bin/env python3
"""Keep K turns from the cleaned transcript text files."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "clean transcript"
OUTPUT = SOURCE / "k_only"
ANY_Q = re.compile(r"(?i)(?<![A-Za-z])Q:")
ANY_K = re.compile(r"(?i)(?<![A-Za-z])K:")
BRACKET_CUE = re.compile(r"\[[^\]]*\]")


def extract_k_only(text: str) -> str:
    parts: list[str] = []
    cursor = 0
    keep = True

    events = sorted(
        [(match.start(), match.end(), "Q") for match in ANY_Q.finditer(text)]
        + [(match.start(), match.end(), "K") for match in ANY_K.finditer(text)]
    )

    for start, end, label in events:
        if label == "Q" and keep:
            parts.append(text[cursor:start])
            keep = False
            cursor = end
        elif label == "K" and not keep:
            parts.append("\n")
            keep = True
            cursor = end

    if keep:
        parts.append(text[cursor:])

    cleaned = "".join(parts)
    cleaned = ANY_K.sub("", cleaned)
    cleaned = BRACKET_CUE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + ("\n" if cleaned.strip() else "")


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    for source_file in sorted(SOURCE.glob("*.json")):
        output_file = OUTPUT / source_file.name
        output_file.write_text(
            extract_k_only(source_file.read_text(encoding="utf-8")),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()