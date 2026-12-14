# YouTube Transcript Fetcher

A small, resumable utility for retrieving caption tracks for a user-supplied list of YouTube video IDs. It uses `youtube-transcript-api` directly, makes one request at a time with a 5–10 second delay, and stops processing when the service reports a block. It uses no proxies or third-party transcript services.

## Setup

Use Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local-only `video_list.txt`, with one `video_id|title` per line. Do not commit this file unless you have permission to publish the list.

Run from this directory:

```bash
python fetch_transcripts.py
```

## Resume and output

The script skips IDs that already have a JSON output or are recorded as having no captions. New records are written to `transcripts/{video_id}.json`; progress is stored in `fetch_state.json` and `skipped_no_captions.json`. These files are local data and are intentionally excluded from Git. If the caption service blocks requests, the script pauses new fetches and probes at most once per hour before resuming.

## Responsible use

Use only where you have permission, follow YouTube and library terms, and respect caption-service limits. A `429` or block is a signal to stop, not to switch IPs, proxies, or services to bypass the limit. The repository does not include transcripts, video lists, logs, state files, proxy lists, or a virtual environment.