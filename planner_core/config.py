from datetime import datetime
from typing import Optional
import os
import re

import streamlit as st


COHERE_RPM_LIMIT = 20
COHERE_MONTHLY_LIMIT = 1000
ESTIMATED_RESEARCH_CALLS = 4
ESTIMATED_PLANNER_CALLS = 1
ESTIMATED_SEARCHES_PER_TRIP = 3
SESSION_MAX_TRIPS = 3
SESSION_MAX_FOLLOWUPS = 8

RESEARCH_CACHE_TTL_SEC = 60 * 60 * 24 * 3
PLAN_CACHE_TTL_SEC = 60 * 60 * 24
MAX_RESEARCH_CONTEXT_CHARS = 3500
HEAVY_DRIVE_KM_THRESHOLD = 120.0
HEAVY_DRIVE_MIN_THRESHOLD = 180

PLACEHOLDER_KEYS = {
    "your-cohere-key",
    "your-serpapi-key",
    "paste-your-real-cohere-key-here",
    "paste-your-real-serpapi-key-here",
}

MOTIVE_OPTIONS = [
    "Actually Unwind",
    "Photos & Content",
    "Eat & Wander Local",
    "Hit the Icons",
]
PACE_OPTIONS = ["Slow", "Balanced", "Packed"]
BUDGET_OPTIONS = ["Budget", "Mid-Range", "Treat Yourself"]
DEFAULT_FOLLOWUP_OPTIONS = [
    "Cut the per-person budget",
    "Swap a far stop to cut driving time",
    "Make the schedule more relaxed",
]


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def get_configured_secret(name: str) -> str:
    """Read a key from environment variables or Streamlit secrets."""
    value = os.getenv(name, "").strip()
    if not value:
        try:
            value = str(st.secrets.get(name, "")).strip()
        except (AttributeError, KeyError, OSError, RuntimeError):
            value = ""
    return "" if value.lower() in PLACEHOLDER_KEYS else value


def next_month_reset_date(now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    if now.month == 12:
        return f"{now.year + 1}-01-01"
    return f"{now.year}-{now.month + 1:02d}-01"
