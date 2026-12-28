"""Capture a classroom-safe sample of real English public posts from Bluesky Jetstream.

Uses Bluesky's official unauthenticated public Jetstream WebSocket:
    wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post

Saves:
  - data/raw/bluesky_stream_sample.csv (gitignored raw capture, up to TARGET_KEEP rows)
  - data/bluesky_demo_stream.csv (tracked curated offline replay fixture, DEMO_ROWS rows)
  - outputs/m5_bluesky_capture_summary.json (exact capture/filter counts and endpoint metadata)

Run:
    python scripts/capture_bluesky_sample.py
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import pandas as pd
import websockets

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_RAW_DIR, OUTPUTS_DIR  # noqa: E402

ENDPOINTS = [
    "wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post",
    "wss://jetstream1.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post",
    "wss://jetstream2.us-west.bsky.network/subscribe?wantedCollections=app.bsky.feed.post",
]

TARGET_KEEP = 150
DEMO_ROWS = 60
MAX_SECONDS = 35
MIN_CHARS = 25
MAX_CHARS = 200

# Classroom-safe profanity/NSFW/spam filter (whole-word, case-insensitive)
BLOCK_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|asshole\w*|cunt\w*|dick\w*|porn\w*|nsfw|onlyfans|nude\w*|naked|slut\w*|whore\w*|bastard\w*|motherfuck\w*|cock\w*|pussy|rape\w*|raping|pedophil\w*|epstein|jav\w*|stepmom|stepson|kill\s+yourself|kys|nigg\w*|faggot\w*|solana|pumpswap|coingecko|prnewswire|telegram)\b",
    re.IGNORECASE,
)
URL_RE = re.compile(r"https?://\S+|www\.\S+|\b\S+\.(?:com|org|net|io|tokyo|co|uk|de|jp)/\S*", re.IGNORECASE)
WS_RE = re.compile(r"\s+")
COMMON_EN_WORDS = frozenset({
    "the", "and", "to", "of", "in", "is", "it", "for", "on", "with", "that", "this",
    "my", "me", "you", "we", "they", "was", "are", "be", "have", "had", "not", "but",
    "just", "so", "really", "feel", "love", "today", "good", "time", "from", "about",
})


def clean_display_text(raw: str) -> str:
    """Normalize whitespace and drop raw URLs for clean display."""
    t = URL_RE.sub("", raw)
    t = WS_RE.sub(" ", t).strip()
    return t


def is_clean_english_human_post(text: str) -> bool:
    """Ensure the post is predominantly Latin/English human text (emojis allowed)."""
    if text.startswith("[") or text.count("#") > 2:
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 20:
        return False
    ascii_letters = sum(1 for ch in letters if ch.isascii())
    if (ascii_letters / len(letters)) < 0.95:
        return False
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 6:
        return False
    en_hits = sum(1 for w in words if w in COMMON_EN_WORDS)
    return en_hits >= 2


async def capture_posts() -> tuple[list[dict[str, str]], dict[str, object]]:
    stats: dict[str, int] = {
        "events_received": 0,
        "post_creates": 0,
        "dropped_non_english": 0,
        "dropped_reply": 0,
        "dropped_length_or_script": 0,
        "dropped_safety_filter": 0,
        "dropped_duplicate": 0,
        "kept": 0,
    }
    kept: list[dict[str, str]] = []
    seen: set[str] = set()
    used_endpoint = ""

    for url in ENDPOINTS:
        try:
            async with websockets.connect(url, open_timeout=10, close_timeout=5) as ws:
                used_endpoint = url
                deadline = asyncio.get_event_loop().time() + MAX_SECONDS
                while len(kept) < TARGET_KEEP and asyncio.get_event_loop().time() < deadline:
                    remaining = max(0.5, deadline - asyncio.get_event_loop().time())
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=min(5.0, remaining))
                    except asyncio.TimeoutError:
                        continue
                    stats["events_received"] += 1
                    try:
                        evt = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("kind") != "commit":
                        continue
                    commit = evt.get("commit") or {}
                    if commit.get("operation") != "create" or commit.get("collection") != "app.bsky.feed.post":
                        continue
                    stats["post_creates"] += 1
                    record = commit.get("record") or {}
                    langs = record.get("langs") or []
                    if not any(str(lg).lower().startswith("en") for lg in langs):
                        stats["dropped_non_english"] += 1
                        continue
                    if record.get("reply") is not None:
                        stats["dropped_reply"] += 1
                        continue
                    text = clean_display_text(str(record.get("text") or ""))
                    if not (MIN_CHARS <= len(text) <= MAX_CHARS) or not is_clean_english_human_post(text):
                        stats["dropped_length_or_script"] += 1
                        continue
                    if BLOCK_RE.search(text):
                        stats["dropped_safety_filter"] += 1
                        continue
                    key = text.lower()
                    if key in seen:
                        stats["dropped_duplicate"] += 1
                        continue
                    seen.add(key)
                    created_at = str(record.get("createdAt") or datetime.now(timezone.utc).isoformat())
                    kept.append({
                        "captured_at_utc": created_at,
                        "source": "bluesky_jetstream",
                        "text": text,
                    })
                    stats["kept"] = len(kept)
            if kept:
                break
        except Exception as exc:
            print(f"[WARN] Endpoint {url} failed: {exc}", file=sys.stderr)

    summary = {
        "endpoint": used_endpoint,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "filters": {
            "collection": "app.bsky.feed.post",
            "operation": "create",
            "language": "en*",
            "exclude_replies": True,
            "length_chars": [MIN_CHARS, MAX_CHARS],
            "min_ascii_letter_ratio": 0.90,
            "classroom_safety_filter": True,
        },
        "counts": stats,
    }
    return kept, summary


def main() -> None:
    kept, summary = asyncio.run(capture_posts())
    if not kept:
        raise RuntimeError("No Bluesky posts captured. Check network connectivity.")

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(kept)
    raw_out = DATA_RAW_DIR / "bluesky_stream_sample.csv"
    df.to_csv(raw_out, index=False)

    demo_df = df.head(DEMO_ROWS).copy()
    demo_out = ROOT_DIR / "data" / "bluesky_demo_stream.csv"
    demo_df.to_csv(demo_out, index=False)

    summary["raw_csv"] = str(raw_out.relative_to(ROOT_DIR))
    summary["demo_csv"] = str(demo_out.relative_to(ROOT_DIR))
    summary["demo_rows"] = int(len(demo_df))

    summary_path = OUTPUTS_DIR / "m5_bluesky_capture_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
