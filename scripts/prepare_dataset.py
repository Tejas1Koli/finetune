#!/usr/bin/env python3
"""
Turn the raw YouTube transcript JSONs into fine-tuning datasets for MLX-LM.

Input : transcripts/*.json  (video_id, title, segments[{text,start,duration}], is_generated)
Output: data/<variant>/{train,valid,test}.jsonl
        data/stats.json
        data/manifest.csv

Variants produced
-----------------
  completions_full    {"text": "..."}      voice/style continued-pretraining (all sources)
  completions_manual  {"text": "..."}      voice/style, human transcripts only
  chat_full           {"messages": [...]}  instruction style (all sources)
  chat_manual         {"messages": [...]}  instruction style, human transcripts only

Quality handling
----------------
* Human transcripts (`is_generated: false`) are clean prose: whitespace-normalised only.
* Auto captions have no punctuation and split mid-sentence. We re-join segments and
  use timing gaps to insert a full stop only after long pauses, a comma after short
  ones. Auto talks also begin with a formulaic "This is J. Krishnamurti's second
  public talk in Bombay 1980." preamble - stripped, otherwise 500+ examples would
  teach the model to open every answer that way.
* Titles are reduced to their topic before being turned into a prompt, e.g.
  "Audio | J. Krishnamurti - San Francisco 1975 - Public Talk 1 - Freedom is
  necessary to..."  ->  "Freedom is necessary to..."
* Chunks are de-duplicated, split by whole video (no leakage across splits).

Everything is deterministic for a given --seed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

# --------------------------------------------------------------------------- #
# text cleaning
# --------------------------------------------------------------------------- #

ASR_FIXES = [
    (re.compile(r"\b(?:j\.?\s*)?krish\s*na\s*m\s*(?:ur|or|ar)\s*th?i(?:'s|s)?\b", re.I), "Krishnamurti"),
    (re.compile(r"\bkrishnamurti\s*s\b", re.I), "Krishnamurti's"),
    (re.compile(r"\bson+on\b", re.I), "Saanen"),
    (re.compile(r"\bbrock\s*wood\b", re.I), "Brockwood"),
    (re.compile(r"\bnew\s+delhi\b", re.I), "New Delhi"),
    (re.compile(r"\b(madras|chennai)\b", re.I), lambda m: m.group(1).title()),
    (re.compile(r"\[(?:music|applause|laughter|inaudible|silence)\]", re.I), ""),
    (re.compile(r"\((?:music|applause|laughter|inaudible)\)", re.I), ""),
    (re.compile(r"[ \t\u00a0]+"), " "),
]

# "This is J. Krishnamurti's second public talk at Brockwood Park 1970."
# Also the unpunctuated ASR variant of the same sentence.
PREAMBLE = re.compile(
    r"^\s*(?:this is|this was|here is)\b[^.]{0,200}?\b(?:19|20)\d{2}\b\.?\s*",
    re.I,
)


def normalise(text: str) -> str:
    text = text.replace("\n", " ").replace("\r", " ")
    for pattern, repl in ASR_FIXES:
        text = pattern.sub(repl, text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def join_manual(segments: list[dict]) -> str:
    """Human captions already contain punctuation - just join them."""
    parts = [normalise(s.get("text", "")) for s in segments]
    return normalise(" ".join(p for p in parts if p))


def join_auto(segments: list[dict], pause_short: float = 0.45, pause_long: float = 1.10) -> str:
    """
    Auto captions are unpunctuated, lower-cased and split at arbitrary points.
    Re-join them, inserting a comma after a short pause and a full stop after a
    long one. We deliberately prefer commas: ASR pauses land on clause
    boundaries far more often than on sentence boundaries.
    """
    out: list[str] = []
    prev_end: float | None = None
    for seg in segments:
        text = normalise((seg.get("text") or "").strip())
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        duration = float(seg.get("duration", 0.0))
        gap = 0.0 if prev_end is None else start - prev_end
        prev_end = start + duration

        out.append(text)
        if text.endswith((".", "?", "!", ",", ";", ":")):
            out.append(" ")
        elif gap >= pause_long:
            out.append(". ")
        elif gap >= pause_short:
            out.append(", ")
        else:
            out.append(" ")
    text = normalise("".join(out))

    # Capitalise sentence starts and the standalone pronoun.
    text = re.sub(r"\bi\b", "I", text)
    text = re.sub(r"\bi'", "I'", text)
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text


def strip_preamble(text: str) -> str:
    text = PREAMBLE.sub("", text, count=1).strip()
    return re.sub(r"^([a-z])", lambda m: m.group(1).upper(), text)


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, max_words: int, min_words: int) -> list[str]:
    """Sentence-aware greedy chunking. Hard-splits run-on 'sentences'."""
    sentences = [s for s in SENTENCE_END.split(text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    count = 0

    for sentence in sentences:
        n = len(sentence.split())
        if n > max_words:  # unpunctuated / very long sentence -> hard split
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            words = sentence.split()
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i : i + max_words]))
            continue
        if count + n > max_words and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += n
    if current:
        chunks.append(" ".join(current))

    return [c.strip() for c in chunks if len(c.split()) >= min_words]


# --------------------------------------------------------------------------- #
# titles -> prompts
# --------------------------------------------------------------------------- #

SESSION_WORDS = (
    r"(?:public\s+(?:talk|q\s*&\s*a|discussion|meeting|dialogue)"
    r"|small\s+group\s+disc\w*|group\s+disc\w*|teacher\s+disc\w*"
    r"|students?\s+disc\w*|public\s+disc\w*|discussion|dialogue|convers\w*"
    r"|conversation|seminar|interview|talk|q\s*&\s*a|meeting)"
)

TITLE_PREFIX = re.compile(r"^(?:audio\s*\|\s*)?j\.?\s*krishnamurti\s*[-–—|:]*\s*", re.I)
TITLE_SUFFIX = re.compile(r"\s*[-–—|]\s*j\.?\s*krishnamurti\s*$", re.I)
LOCATION_YEAR = re.compile(r"^[\w ()./&,'’]+?\s+\d{4}(?:/\d{2,4})?\s*[-–—,]\s*")
SESSION_PREFIX = re.compile(
    r"^" + SESSION_WORDS + r"\.?\s*[\d.]*\s*(?:with\s+[^-–—]{0,60})?\s*[-–—,:]?\s*", re.I
)


def clean_title(title: str) -> str:
    """Reduce a YouTube title to the topic it is about ('' if there is none)."""
    t = (title or "").strip()
    t = re.sub(r"^audio\s*\|\s*", "", t, flags=re.I)
    t = TITLE_PREFIX.sub("", t)
    t = TITLE_SUFFIX.sub("", t)
    for _ in range(3):  # peel location/year and session labels in any order
        before = t
        t = LOCATION_YEAR.sub("", t)
        t = SESSION_PREFIX.sub("", t)
        t = re.sub(r"^[\s\-–—:,|]+", "", t)
        if t == before:
            break
    t = re.sub(r"\s+", " ", t).strip(" -–—|:,")
    t = re.sub(r"\.{2,}$", "", t).strip(" -–—|:,")
    if len(t.split()) < 2 or t.lower() in {"public", "talk", "audio", "krishnamurti"}:
        return ""
    return t


PROMPTS_TOPIC = [
    "What would you say about {topic}?",
    "Speak to me about {topic}.",
    "Can you talk about {topic}?",
    "I keep coming back to {topic}. What do you say?",
    "Please go deeper into {topic}.",
    "Tell me more about {topic}.",
]

PROMPTS_GENERIC = [
    "Please continue.",
    "Go on.",
    "What do you say?",
]


def to_chat(chunk: str, topic: str, rng: random.Random) -> dict | None:
    if topic and rng.random() < 0.75:
        prompt = rng.choice(PROMPTS_TOPIC).format(topic=topic.rstrip(" .?!"))
        if topic.endswith("?") and prompt.startswith(("Tell me", "Please go", "Speak to me", "Can you talk", "What would")):
            prompt = topic  # title already is a question - ask it directly
    else:
        prompt = rng.choice(PROMPTS_GENERIC)
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": chunk},
        ]
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="transcripts")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-words", type=int, default=700, help="words per training chunk (~900 tokens)")
    ap.add_argument("--min-words", type=int, default=120)
    ap.add_argument("--valid-frac", type=float, default=0.02)
    ap.add_argument("--test-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--languages", default="en,en-GB")
    ap.add_argument(
        "--auto-source",
        choices=["none", "all"],
        default="all",
        help="'none' = only human transcripts (clean but ~164k words); 'all' = include auto captions",
    )
    ap.add_argument("--auto-limit", type=int, default=0, help="max auto transcripts to use (0 = no limit)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    langs = {x.strip() for x in args.languages.split(",")}

    files = sorted(Path(args.input).glob("*.json"))
    if not files:
        print(f"error: no JSON files in {args.input}", file=sys.stderr)
        return 1

    auto_docs: list[dict] = []
    manual_docs: list[dict] = []
    dropped = Counter()

    for path in files:
        try:
            doc = json.loads(path.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"skip {path.name}: {exc}", file=sys.stderr)
            dropped["unreadable"] += 1
            continue
        if not doc.get("segments"):
            dropped["empty"] += 1
            continue
        if doc.get("language") not in langs:
            dropped["language"] += 1
            continue
        if doc.get("is_generated") and args.auto_source == "none":
            dropped["auto_disabled"] += 1
            continue
        (auto_docs if doc.get("is_generated") else manual_docs).append(doc)

    if args.auto_limit and len(auto_docs) > args.auto_limit:
        auto_docs = sorted(auto_docs, key=lambda d: d.get("video_id", ""))
        auto_docs = rng.sample(auto_docs, args.auto_limit)

    videos: dict[str, dict] = {}
    seen_hash: dict[str, str] = {}
    for doc, is_auto in [(d, False) for d in manual_docs] + [(d, True) for d in auto_docs]:
        path_name = doc.get("video_id", "?")
        segs = doc["segments"]
        text = join_auto(segs) if is_auto else join_manual(segs)
        if is_auto:
            text = strip_preamble(text)
        text = normalise(text)
        if len(text.split()) < args.min_words:
            dropped["too_short"] += 1
            continue
        digest = hashlib.sha1(re.sub(r"\W+", " ", text.lower()).encode()).hexdigest()
        if digest in seen_hash:
            dropped["duplicate"] += 1
            continue
        vid = doc.get("video_id") or path_name
        if vid in videos:
            dropped["duplicate_id"] += 1
            continue
        seen_hash[digest] = vid
        videos[vid] = {
            "video_id": vid,
            "title": doc.get("title") or "",
            "topic": clean_title(doc.get("title") or ""),
            "is_generated": is_auto,
            "text": text,
            "words": len(text.split()),
            "duration_s": round(float(segs[-1].get("start", 0.0)) + float(segs[-1].get("duration", 0.0)), 1),
        }

    manual = [v for v in videos.values() if not v["is_generated"]]
    both = list(videos.values())
    out_root = Path(args.out)
    manifest_rows: list[dict] = []
    report: dict = {
        "source_files": len(files),
        "videos_used": len(both),
        "videos_manual": len(manual),
        "videos_auto": len(both) - len(manual),
        "total_hours": round(sum(v["duration_s"] for v in both) / 3600, 1),
        "dropped": dict(dropped),
        "variants": {},
    }

    def write_split(pool: list[dict], path: Path, formatter) -> tuple[int, int]:
        n_chunks = n_words = 0
        seen: set[str] = set()
        with path.open("w", encoding="utf-8") as fh:
            for video in pool:
                for chunk in chunk_text(video["text"], args.max_words, args.min_words):
                    key = hashlib.sha1(re.sub(r"\W+", " ", chunk.lower()).encode()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    row = formatter(chunk, video["topic"])
                    if row is None:
                        continue
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_chunks += 1
                    n_words += len(chunk.split())
        return n_chunks, n_words

    for source_name, pool in (("manual", manual), ("full", both)):
        shuffled = list(pool)
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * args.valid_frac))
        n_test = max(1, int(len(shuffled) * args.test_frac))
        splits = {
            "valid": shuffled[:n_val],
            "test": shuffled[n_val : n_val + n_test],
            "train": shuffled[n_val + n_test :],
        }
        for variant in ("completions", "chat"):
            vdir = out_root / f"{variant}_{source_name}"
            vdir.mkdir(parents=True, exist_ok=True)
            fmt = (
                (lambda chunk, topic: {"text": chunk})
                if variant == "completions"
                else (lambda chunk, topic: to_chat(chunk, topic, rng))
            )
            stats = {}
            for split, vids in splits.items():
                n_chunks, n_words = write_split(vids, vdir / f"{split}.jsonl", fmt)
                stats[split] = {
                    "examples": n_chunks,
                    "words": n_words,
                    "approx_tokens": int(n_words * 1.32),
                }
            report["variants"][f"{variant}_{source_name}"] = stats
            print(
                f"{variant + '_' + source_name:20s} train={stats['train']['examples']:>6,} ex "
                f"({stats['train']['approx_tokens']:>10,} tok)  valid={stats['valid']['examples']:>4,}"
            )

        for split, vids in splits.items():
            for video in vids:
                manifest_rows.append(
                    {
                        "split": split,
                        "source": source_name,
                        "video_id": video["video_id"],
                        "is_generated": video["is_generated"],
                        "words": video["words"],
                        "minutes": round(video["duration_s"] / 60, 1),
                        "topic": video["topic"],
                        "title": video["title"],
                    }
                )

    with (out_root / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    report["median_words_per_video"] = int(statistics.median(v["words"] for v in both))
    report["empty_topics"] = sum(1 for v in both if not v["topic"])
    (out_root / "stats.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
