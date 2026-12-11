from datetime import datetime
import json
import threading
import time
import urllib.parse
import urllib.request
from typing import Optional

import streamlit as st

from planner_core.config import (
    COHERE_MONTHLY_LIMIT,
    COHERE_RPM_LIMIT,
    PLAN_CACHE_TTL_SEC,
    RESEARCH_CACHE_TTL_SEC,
    next_month_reset_date,
)


class CohereUsageTracker:
    """Thread-safe tracker for rolling per-minute and monthly Cohere usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call_timestamps: list[float] = []
        self._month_key = datetime.now().strftime("%Y-%m")
        self._month_calls = 0

    def _prune(self, now_ts: float) -> None:
        self._call_timestamps = [stamp for stamp in self._call_timestamps if stamp > now_ts - 60]
        current_month = datetime.now().strftime("%Y-%m")
        if current_month != self._month_key:
            self._month_key = current_month
            self._month_calls = 0

    def get_status(self) -> dict:
        with self._lock:
            now_ts = time.time()
            self._prune(now_ts)
            rpm_used = len(self._call_timestamps)
            rpm_remaining = max(0, COHERE_RPM_LIMIT - rpm_used)
            rpm_reset_sec = (
                max(1, int(60 - (now_ts - self._call_timestamps[0])))
                if self._call_timestamps
                else 0
            )
            return {
                "rpm_used": rpm_used,
                "rpm_limit": COHERE_RPM_LIMIT,
                "rpm_remaining": rpm_remaining,
                "rpm_reset_sec": rpm_reset_sec,
                "month_used": self._month_calls,
                "month_limit": COHERE_MONTHLY_LIMIT,
                "month_remaining": max(0, COHERE_MONTHLY_LIMIT - self._month_calls),
                "month_reset_date": next_month_reset_date(),
            }

    def can_run(self, estimated_calls: int) -> tuple[bool, str]:
        status = self.get_status()
        if status["month_remaining"] < estimated_calls:
            return (
                False,
                f"Monthly Cohere trial quota reached ({status['month_used']}/{status['month_limit']} calls). "
                f"Resets on {status['month_reset_date']}, or add your own keys in the sidebar.",
            )
        if status["rpm_remaining"] < estimated_calls:
            wait = status["rpm_reset_sec"] or 60
            return (
                False,
                f"Cohere per-minute limit is cooling down ({status['rpm_used']}/{status['rpm_limit']} calls in the last 60s). "
                f"Try again in ~{wait}s.",
            )
        return True, ""

    def record_calls(self, count: int) -> None:
        if count < 0:
            raise ValueError("Call count cannot be negative.")
        with self._lock:
            now_ts = time.time()
            self._prune(now_ts)
            self._call_timestamps.extend([now_ts] * count)
            self._month_calls += count


class ServerTripCache:
    """Thread-safe in-process cache for destination research and exact plans."""

    def __init__(self, max_research: int = 100, max_plans: int = 200) -> None:
        self._lock = threading.Lock()
        self._research: dict[str, tuple[float, str]] = {}
        self._plans: dict[tuple, tuple[float, dict]] = {}
        self._max_research = max_research
        self._max_plans = max_plans

    def get_research(self, dest_key: str) -> Optional[str]:
        with self._lock:
            entry = self._research.get(dest_key)
            if entry is None:
                return None
            saved_at, content = entry
            if time.time() - saved_at > RESEARCH_CACHE_TTL_SEC:
                del self._research[dest_key]
                return None
            return content

    def set_research(self, dest_key: str, content: str) -> None:
        with self._lock:
            if dest_key not in self._research and len(self._research) >= self._max_research:
                oldest_key = min(self._research, key=lambda key: self._research[key][0])
                del self._research[oldest_key]
            self._research[dest_key] = (time.time(), content)

    def get_plan(self, plan_key: tuple) -> Optional[dict]:
        with self._lock:
            entry = self._plans.get(plan_key)
            if entry is None:
                return None
            saved_at, payload = entry
            if time.time() - saved_at > PLAN_CACHE_TTL_SEC:
                del self._plans[plan_key]
                return None
            return payload

    def set_plan(self, plan_key: tuple, payload: dict) -> None:
        with self._lock:
            if plan_key not in self._plans and len(self._plans) >= self._max_plans:
                oldest_key = min(self._plans, key=lambda key: self._plans[key][0])
                del self._plans[oldest_key]
            self._plans[plan_key] = (time.time(), payload)

    def stats(self) -> tuple[int, int]:
        with self._lock:
            return len(self._research), len(self._plans)


@st.cache_resource
def get_cohere_tracker() -> CohereUsageTracker:
    return CohereUsageTracker()


@st.cache_resource
def get_trip_cache() -> ServerTripCache:
    return ServerTripCache()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_serpapi_quota(api_key: str) -> dict:
    """Fetch SerpAPI account quota without using a search credit."""
    query = urllib.parse.urlencode({"api_key": api_key})
    request = urllib.request.Request(
        f"https://serpapi.com/account.json?{query}",
        headers={"User-Agent": "AI-Travel-Planner/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}
