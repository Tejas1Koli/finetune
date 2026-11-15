# Data pipeline

Four stages take raw YouTube caption dumps to MLX/Transformers-ready JSONL.

```
transcripts/  →  clean transcript/  →  k_only/  →  data/k_only_completion/
```

---

## Stage 0 — `transcripts/`

One JSON file per video, 1,911 files.

```json
{
  "video_id": "--ZeD2gj5kc",
  "title": "Whatever you do out of confusion will be confused | J. Krishnamurti",
  "url": "https://www.youtube.com/watch?v=--ZeD2gj5kc",
  "language": "en",
  "is_generated": false,
  "segment_count": 61,
  "segments": [
    {"text": "You're an Englishman because you\nhave been conditioned from childhood",
     "start": 0.8, "duration": 5.14}
  ]
}
```

| Field | Meaning |
|---|---|
| `is_generated` | `true` → YouTube auto-caption (unpunctuated, lower-cased, split mid-sentence). `false` → human transcript (already punctuated). |
| `segments[].start` / `.duration` | Seconds from video start. The **gap between segments** is the only timing signal available. |
| `language` | ISO code. |
| `segment_count` | Number of caption segments. |

Distribution: 1,717 auto-caption, 194 human. Languages: `en` 1,872, `en-GB` 26,
`es` 7, `ru` 4, `ta` 1, `hi` 1.

---

## Stage 1 — `clean transcript/`

Caption segments joined into flowing prose. 1,911 files, **same `.json` extension but
the contents are plain UTF-8 text** — this trips up tooling that assumes `.json`
means JSON, and it is called out in the notebook (`# The source files are text despite
their .json names, so do not call json.loads here`).

Two joining strategies, chosen by `is_generated`:

**Human transcripts** (`join_manual`) — already punctuated, so segments are simply
concatenated.

**Auto captions** (`join_auto`) — no punctuation exists, so punctuation is *inferred
from the pause between segments*:

| Gap between segments | Insert |
|---|---|
| ≥ 1.10 s | `.` (full stop) |
| ≥ 0.45 s | `,` (comma) |
| < 0.45 s | ` ` (space) |

The implementation deliberately prefers commas: ASR pauses land on clause boundaries
far more often than sentence boundaries, and over-stopping produces a staccato voice
that does not match the source.

Normalisation (`normalise`) applied to both:

- ASR spellings corrected — `krish na m ur thi` → `Krishnamurti`, `son+on` → `Saanen`,
  `brock wood` → `Brockwood`, `madras/chennai` → title case
- Non-speech cues removed — `[music]`, `(applause)`, `[laughter]`, `[inaudible]`,
  `[silence]` in either bracket style
- Newlines flattened to spaces, whitespace collapsed
- Punctuation spacing normalised (`\s+([,.;:!?])` → `\1`, `([,.;:!?])(?=[A-Za-z])` → `\1 `)
- Standalone `i` / `i'` capitalised to `I` / `I'`
- Sentence-start letters capitalised (auto captions only)

Auto captions additionally have a formulaic preamble stripped:

```
"This is J. Krishnamurti's second public talk at Brockwood Park 1970."
```

The `PREAMBLE` regex matches `this is|this was|here is` … up to a 4-digit year at the
start of a document. Left in place, 500+ examples would teach the model to open every
answer with that sentence.

> **No committed script produces this directory.** See README → "Known gaps" #1.
> `scripts/prepare_dataset.py` performs equivalent normalisation but writes a
> different set of outputs.

---

## Stage 2 — `k_only/`

`scripts/extract_k_only.py`. Output lives at the repo root `k_only/` (the script's
`OUTPUT` constant currently points at `clean transcript/k_only/` — see Known gaps #2).

### Goal

Keep only what Krishnamurti **said**, discarding the questions put to him. The result
is a corpus of unbroken philosophical monologue — ideal for continued pretraining,
since the model learns the voice without learning to answer questions it never saw.

### Algorithm

1. Scan the text for `Q:` and `K:` markers (case-insensitive, not preceded by a
   letter). Merge and sort all matches by position.
2. Walk the markers keeping a `keep` flag, initially `True`:
   - `Q:` while `keep` → append everything up to the marker, set `keep = False`
     (the question text is dropped)
   - `K:` while not `keep` → append a newline, set `keep = True` (the answer starts)
3. Append any trailing text if `keep` is still `True`.
4. Post-process: remove all `K:` markers, remove all `[...]` bracketed cues, collapse
   runs of spaces, normalise newlines, strip.

Text before the first `Q:` is kept — that is usually the talk's introduction.

### Effect

| Metric | Value |
|---|---|
| Files in `clean transcript/` with `Q:`/`K:` markers | 878 of 1,911 |
| Files in `k_only/` still containing `Q:`/`K:` markers | **0** |
| Files in `k_only/` still containing `[...]` cues | **0** |
| Files whose content is unchanged | 501 (no markers to begin with) |

---

## Stage 3 — `data/k_only_completion/`

Produced by `k_only_pretraining.ipynb` cells 2–7. This is the dataset every current
training run consumes.

### Normalisation

Stage-2 output is re-normalised with the same `normalise()` function (without the
auto-caption-specific logic, since `k_only/` text is already joined).

### Filtering

| Rule | Effect |
|---|---|
| Fewer than 120 words | Dropped (`too_short`) — 7 documents |
| Identical SHA-256 of normalised text | Dropped (`duplicate`) — 1 document |

**1,903 of 1,911 documents used.**

### Chunking

`chunk_text()` is sentence-aware and greedy:

1. Split the document on `(?<=[.!?])\s+`
2. Accumulate sentences into a chunk until adding the next would exceed 700 words
3. A single sentence longer than 700 words is hard-split on word boundaries
4. Drop any resulting chunk shorter than 120 words

Result: 120–700 word chunks, ~160–925 tokens.

### Splitting

Documents — **never chunks** — are shuffled with `random.Random(42)` and cut:

| Split | Fraction | Documents | Chunks |
|---|---|---|---|
| valid | 2% | 38 | 231 |
| test | 1% | 19 | 121 |
| train | remainder | 1,846 | 12,010 |

Because the unit is the document, no transcript can appear in two splits.

### Output format

`train.jsonl` / `valid.jsonl` / `test.jsonl` — one JSON object per line:

```json
{"text": "You're an Englishman because you have been conditioned from childhood\nto think that you're an Englishman, ..."}
```

Each row is a **raw completion**, not a chat message. `{"messages": [...]}` is only
produced by the older `prepare_dataset.py` path.

| File | Rows |
|---|---|
| `train.jsonl` | 12,010 |
| `valid.jsonl` | 231 |
| `test.jsonl` | 121 |
| `manifest.jsonl` | 12,362 |
| `stats.json` | — |

### `manifest.jsonl`

Kept separate so the training rows stay minimal:

```json
{"split": "train", "source": "--ZeD2gj5kc.json", "sha256": "…", "chunk_index": 0, "words": 412}
```

Maps every chunk back to its source file, content hash, and position.

### `stats.json`

```json
{
  "input_dir": ".../k_only", "seed": 42,
  "min_words": 120, "max_words": 700,
  "documents_used": 1903,
  "skipped": {"too_short": 7, "duplicate": 1},
  "splits": {
    "train": {"documents": 1846, "examples": 12010, "words": 7861817, "approx_tokens": 10377598},
    "valid": {"documents": 38,   "examples": 231,   "words": 149822,  "approx_tokens": 197765},
    "test":  {"documents": 19,   "examples": 121,   "words": 79524,   "approx_tokens": 104972}
  }
}
```

Token counts are an **estimate** of `words × 1.32`, for planning only — training
always uses the real model tokenizer.

---

## Stage 3b — the older full-corpus path

`scripts/prepare_dataset.py` reads `transcripts/` directly (not `k_only/`) and emits
**four** variants:

| Variant | Format | Source |
|---|---|---|
| `completions_full` | `{"text": ...}` | All transcripts |
| `completions_manual` | `{"text": ...}` | Human transcripts only (~164k words) |
| `chat_full` | `{"messages": [...]}` | All transcripts |
| `chat_manual` | `{"messages": [...]}` | Human transcripts only |

It also writes `data/manifest.csv` and `data/stats.json`.

The chat format pairs each chunk with a prompt built from the video title:

- `clean_title()` reduces a YouTube title to its topic, stripping `Audio |`,
  `J. Krishnamurti -`, location+year prefixes, and session labels
  (`Public Talk 1`, `Q&A`, `Group Discussion`, …) in any order, up to 3 passes
- 75% of the time a topic prompt is used — *"What would you say about {topic}?"*,
  *"Speak to me about {topic}."*, *"Please go deeper into {topic}."* — otherwise a
  generic one: *"Please continue."*, *"Go on."*, *"What do you say?"*
- If the title is already a question, it is used verbatim as the prompt

The `data/manifest.csv` and `data/stats.json` currently in the repo were produced by
this script, but from an **older revision** with a different stats schema, and the
four variant directories they describe are no longer on disk.

### Command

```bash
python scripts/prepare_dataset.py \
  --input transcripts \
  --out data \
  --max-words 700 --min-words 120 \
  --valid-frac 0.02 --test-frac 0.01 \
  --languages en,en-GB \
  --auto-source all \
  --seed 42
```

`--auto-source none` restricts to human transcripts only. `--auto-limit N` caps the
number of auto-caption documents (sampled deterministically).

---

## Stage 4 — `data/k_only_completion_half/`

A 50% subset used for quicker runs:

| File | Rows |
|---|---|
| `train.jsonl` | 6,005 |
| `valid.jsonl` | 231 |

No `test.jsonl`, no `manifest.jsonl`, no `stats.json`.

Consumed by:
- `smol_lm_cpt.ipynb` — trains on half of `k_only_completion/train.jsonl`, validates on
  `k_only_completion_half/valid.jsonl`
- `adapters/smol_lm_mlx/` — the MLX SmolLM-360M run

---

## Validation

`k_only_pretraining.ipynb` cell 6 defines `validate_dataset()`:

1. Every JSONL row parses and has non-empty `text`
2. The set of source SHA-256 hashes is collected per split from `manifest.jsonl`
3. The three hash sets must be **pairwise disjoint**

```
train ∩ valid = ∅,  train ∩ test = ∅,  valid ∩ test = ∅
```

An intersection raises `AssertionError('Source leakage detected between splits')`.
This is the check that guarantees the 12,010-row train set never contains a chunk of
a transcript that also appears in the evaluation set.

`prepare_dataset.py` enforces the same property by shuffling documents rather than
chunks.

---

## Reproducibility

| Knob | Value | Where |
|---|---|---|
| Seed | 42 | notebook cell 2 (`SEED`), `prepare_dataset.py --seed` |
| Split fractions | valid 2%, test 1% | notebook cell 2, `--valid-frac` / `--test-frac` |
| Chunk bounds | 120–700 words | notebook cell 2, `--min-words` / `--max-words` |
| Token estimate | words × 1.32 | `approximate_tokens()` / `--` in `prepare_dataset.py` |

Both dataset builders are deterministic for a given seed: same seed + same input
directory → byte-identical JSONL.
