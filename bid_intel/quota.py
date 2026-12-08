"""
Daily caps for the public demo.

The demo runs on the owner's model quota, so a signed-in visitor has to be
stopped from spending all of it — one enthusiastic afternoon would exhaust the
free tier and leave the app answering 429s during an interview.

Counters live in a small JSON file next to the cache rather than in session
state, because session state is per browser and the quota is per account: two
visitors in two tabs share one budget. The file resets itself when the UTC date
changes, so there is nothing to clean up.

This is deliberately not a distributed lock. The demo runs as a single
Streamlit process, so a file read-modify-write is enough; under real
concurrency the worst case is one extra call slipping through, which is not
worth a database to prevent.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / ".cache" / "daily_usage.json"


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


def upload_limit() -> int:
    """Uploads allowed per day. One by default: an upload runs the whole
    extraction workflow, which is the expensive thing."""
    return _limit("BID_INTEL_DAILY_UPLOADS", 1)


def llm_limit() -> int:
    """LLM calls allowed per day across all visitors."""
    return _limit("BID_INTEL_DAILY_LLM_CALLS", 60)


def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def _read() -> dict:
    try:
        data = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if data.get("date") != _today():  # a new UTC day wipes the counters
        return {"date": _today(), "uploads": 0, "llm_calls": 0}
    return {
        "date": data["date"],
        "uploads": int(data.get("uploads", 0)),
        "llm_calls": int(data.get("llm_calls", 0)),
    }


def _write(data: dict) -> None:
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        # A read-only filesystem means no counting; never block the app for it.
        pass


def usage() -> dict:
    """Today's counts, plus the limits, for display."""
    data = _read()
    return {**data, "upload_limit": upload_limit(), "llm_limit": llm_limit()}


def uploads_left() -> int:
    return max(0, upload_limit() - _read()["uploads"])


def llm_calls_left() -> int:
    return max(0, llm_limit() - _read()["llm_calls"])


def record_upload() -> None:
    data = _read()
    data["uploads"] += 1
    _write(data)


def record_llm_call(n: int = 1) -> None:
    data = _read()
    data["llm_calls"] += n
    _write(data)
