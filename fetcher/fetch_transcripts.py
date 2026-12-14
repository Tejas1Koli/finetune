#!/usr/bin/env python3
"""
Resumable transcript fetcher for @KFoundation.

Behavior:
  - Skips any video already saved in transcripts/{id}.json
  - One request every 5-10s (random jitter)
  - On HTTP 429 / IP block: STOP immediately, do NOT retry that video
  - While blocked: probe the caption endpoint ONCE PER HOUR
  - When probe succeeds: resume automatically from where it stopped
  - Records videos with no captions so they are never re-checked
  - Fully resumable: safe to kill and restart anytime

Uses youtube-transcript-api directly and does not configure proxies.
"""
import json
import random
import sys
import time
from pathlib import Path

from youtube_transcript_api import YouTubeTranscriptApi

ROOT = Path(__file__).parent
LIST_FILE = ROOT / "video_list.txt"
OUT_DIR = ROOT / "transcripts"
STATE_FILE = ROOT / "fetch_state.json"
SKIP_FILE = ROOT / "skipped_no_captions.json"

OUT_DIR.mkdir(exist_ok=True)

MIN_DELAY = 5.0
MAX_DELAY = 10.0
PROBE_INTERVAL = 3600  # seconds between probes while blocked
PROBE_VID = "OEQGs-wTVT8"  # known-good video with English captions

api = YouTubeTranscriptApi()


class Blocked(Exception):
    """YouTube returned 429 / IP block on the caption endpoint."""


class NoCaptions(Exception):
    """Video has no caption tracks (or captions disabled)."""


# ---------------------------------------------------------------- state

def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"blocked": False, "next_probe_at": 0, "ok": 0, "no_caps": 0, "errors": 0}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def load_skipped():
    if SKIP_FILE.exists():
        try:
            return set(json.loads(SKIP_FILE.read_text()))
        except Exception:
            pass
    return set()


def save_skipped(skipped):
    SKIP_FILE.write_text(json.dumps(sorted(skipped), indent=2))


def load_videos():
    videos = []
    with LIST_FILE.open() as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "|" not in line:
                continue
            vid, title = line.split("|", 1)
            videos.append((vid.strip(), title.strip()))
    return videos


# ---------------------------------------------------------------- fetch

def _is_block(exc):
    name = type(exc).__name__
    if name in ("IpBlocked", "RequestBlocked", "TooManyRequests"):
        return True
    msg = str(exc).lower()
    return "blocked" in msg or "too many requests" in msg


def _to_segments(snippets):
    out = []
    for s in snippets:
        text = (s.text or "").strip()
        if not text:
            continue
        out.append({
            "text": text,
            "start": round(float(s.start), 3),
            "duration": round(float(s.duration), 3),
        })
    return out


def fetch_one(vid, title):
    """Return record dict. Raises Blocked / NoCaptions / RuntimeError."""
    fetched = None
    try:
        fetched = api.fetch(vid, languages=["en"])
    except Exception as e:
        if _is_block(e):
            raise Blocked()
        # No English track — try any available language
        try:
            tracks = list(api.list(vid))
            if not tracks:
                raise NoCaptions()
            try:
                fetched = tracks[0].fetch()
            except Exception as e2:
                if _is_block(e2):
                    raise Blocked()
                raise NoCaptions()
        except NoCaptions:
            raise
        except Exception as e3:
            if _is_block(e3):
                raise Blocked()
            raise NoCaptions()

    segments = _to_segments(fetched.snippets)
    if not segments:
        raise NoCaptions()

    return {
        "video_id": vid,
        "title": title,
        "url": f"https://www.youtube.com/watch?v={vid}",
        "language": getattr(fetched, "language_code", "en"),
        "is_generated": bool(getattr(fetched, "is_generated", True)),
        "segment_count": len(segments),
        "segments": segments,
    }


def probe():
    """True if the caption endpoint currently works (HTTP 200)."""
    try:
        f = api.fetch(PROBE_VID, languages=["en"])
        return len(f.snippets) > 0
    except Exception as e:
        return not _is_block(e) and False


# ---------------------------------------------------------------- main

def wait_until_probe(state):
    """Sleep until next_probe_at, then probe. Loop until unblocked."""
    while True:
        wait = state.get("next_probe_at", 0) - time.time()
        if wait > 0:
            print(f"[blocked] next probe in {wait/60:.1f} min — sleeping", flush=True)
            time.sleep(wait)
        print("[probe] checking caption endpoint...", flush=True)
        if probe():
            print("[probe] OK — block lifted, resuming", flush=True)
            state["blocked"] = False
            state["next_probe_at"] = 0
            save_state(state)
            return
        state["next_probe_at"] = time.time() + PROBE_INTERVAL
        save_state(state)
        print(f"[probe] still blocked — next probe in {PROBE_INTERVAL/60:.0f} min", flush=True)


def main():
    videos = load_videos()
    state = load_state()
    skipped = load_skipped()

    pending = [(v, t) for v, t in videos
               if not (OUT_DIR / f"{v}.json").exists() and v not in skipped]

    print(f"total={len(videos)} saved={len(videos) - len(pending) - len(skipped)} "
          f"skipped_no_caps={len(skipped)} pending={len(pending)}", flush=True)

    idx = 0
    total = len(pending)
    while idx < total:
        if state.get("blocked"):
            wait_until_probe(state)

        vid, title = pending[idx]
        i = idx + 1
        try:
            record = fetch_one(vid, title)
            (OUT_DIR / f"{vid}.json").write_text(
                json.dumps(record, ensure_ascii=False))
            state["ok"] = state.get("ok", 0) + 1
            save_state(state)
            idx += 1
            print(f"[{i}/{total}] {vid} OK ({record['segment_count']} segs) "
                  f"session_saved={state['ok']}", flush=True)
        except Blocked:
            print(f"[{i}/{total}] {vid} 429 BLOCKED — stopping, will probe hourly", flush=True)
            state["blocked"] = True
            state["next_probe_at"] = time.time() + PROBE_INTERVAL
            save_state(state)
            continue  # do not advance; wait_until_probe handles it
        except NoCaptions:
            skipped.add(vid)
            save_skipped(skipped)
            state["no_caps"] = state.get("no_caps", 0) + 1
            save_state(state)
            idx += 1
            print(f"[{i}/{total}] {vid} no captions", flush=True)
        except Exception as e:
            state["errors"] = state.get("errors", 0) + 1
            save_state(state)
            idx += 1
            print(f"[{i}/{total}] {vid} error: {type(e).__name__}: {str(e)[:100]}", flush=True)

        if idx < total:
            time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    print(f"DONE session_saved={state.get('ok')} no_caps={state.get('no_caps')} "
          f"errors={state.get('errors')}", flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted — state saved, safe to resume", flush=True)
        sys.exit(0)
