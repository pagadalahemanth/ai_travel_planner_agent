from datetime import datetime, timedelta
from textwrap import dedent
from typing import Optional
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request

from agno.agent import Agent
from agno.models.cohere import Cohere
from agno.run.agent import RunOutput
from agno.tools.serpapi import SerpApiTools
from icalendar import Calendar, Event
import streamlit as st


# --- Quota, Cache & Guardrail Settings ---
COHERE_RPM_LIMIT = 20                 # Cohere Trial: 20 requests / minute
COHERE_MONTHLY_LIMIT = 1000           # Cohere Trial: 1,000 calls / month
ESTIMATED_RESEARCH_CALLS = 4          # ~3-4 Researcher tool-calling turns
ESTIMATED_PLANNER_CALLS = 1           # 1 Planner call
ESTIMATED_SEARCHES_PER_TRIP = 3       # Researcher runs 3 searches on a fresh destination
SESSION_MAX_TRIPS = 3                 # Per-visitor cap on shared keys (cache hits are free!)
SESSION_MAX_FOLLOWUPS = 8             # Per-visitor follow-up cap on shared keys (0 searches)

RESEARCH_CACHE_TTL_SEC = 60 * 60 * 24 * 3  # 3 days (shared across users)
PLAN_CACHE_TTL_SEC = 60 * 60 * 24          # 24 hours (shared across users)
MAX_RESEARCH_CONTEXT_CHARS = 3500          # Keeps follow-up token usage lean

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


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def get_configured_secret(name: str) -> str:
    """Read a key from env vars or Streamlit secrets, ignoring empty or placeholder values."""
    value = os.getenv(name, "").strip()
    if not value:
        try:
            value = str(st.secrets.get(name, "")).strip()
        except Exception:
            value = ""
    return "" if value.lower() in PLACEHOLDER_KEYS else value


def next_month_reset_date(now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    if now.month == 12:
        return f"{now.year + 1}-01-01"
    return f"{now.year}-{now.month + 1:02d}-01"


class CohereUsageTracker:
    """Thread-safe shared tracker for Cohere Trial RPM (rolling 60s) and monthly calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call_timestamps: list[float] = []
        self._month_key: str = datetime.now().strftime("%Y-%m")
        self._month_calls: int = 0

    def _prune(self, now_ts: float) -> None:
        cutoff = now_ts - 60.0
        self._call_timestamps = [t for t in self._call_timestamps if t > cutoff]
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
            month_remaining = max(0, COHERE_MONTHLY_LIMIT - self._month_calls)
            return {
                "rpm_used": rpm_used,
                "rpm_limit": COHERE_RPM_LIMIT,
                "rpm_remaining": rpm_remaining,
                "rpm_reset_sec": rpm_reset_sec,
                "month_used": self._month_calls,
                "month_limit": COHERE_MONTHLY_LIMIT,
                "month_remaining": month_remaining,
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
        with self._lock:
            now_ts = time.time()
            self._prune(now_ts)
            self._call_timestamps.extend([now_ts] * count)
            self._month_calls += count


class ServerTripCache:
    """Thread-safe shared cache for destination research & exact itineraries (never caches errors)."""

    def __init__(self, max_research: int = 100, max_plans: int = 200) -> None:
        self._lock = threading.Lock()
        self._research: dict[str, tuple[float, str]] = {}
        self._plans: dict[tuple, tuple[float, str]] = {}
        self._max_research = max_research
        self._max_plans = max_plans

    def get_research(self, dest_key: str) -> Optional[str]:
        with self._lock:
            entry = self._research.get(dest_key)
            if not entry:
                return None
            saved_at, content = entry
            if time.time() - saved_at > RESEARCH_CACHE_TTL_SEC:
                self._research.pop(dest_key, None)
                return None
            return content

    def set_research(self, dest_key: str, content: str) -> None:
        with self._lock:
            if len(self._research) >= self._max_research:
                oldest_key = min(self._research, key=lambda k: self._research[k][0])
                self._research.pop(oldest_key, None)
            self._research[dest_key] = (time.time(), content)

    def get_plan(self, plan_key: tuple) -> Optional[str]:
        with self._lock:
            entry = self._plans.get(plan_key)
            if not entry:
                return None
            saved_at, content = entry
            if time.time() - saved_at > PLAN_CACHE_TTL_SEC:
                self._plans.pop(plan_key, None)
                return None
            return content

    def set_plan(self, plan_key: tuple, content: str) -> None:
        with self._lock:
            if len(self._plans) >= self._max_plans:
                oldest_key = min(self._plans, key=lambda k: self._plans[k][0])
                self._plans.pop(oldest_key, None)
            self._plans[plan_key] = (time.time(), content)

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
    """Query SerpAPI's free Account API (0 search credits used)."""
    try:
        query = urllib.parse.urlencode({"api_key": api_key})
        url = f"https://serpapi.com/account.json?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": "AI-Travel-Planner/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"error": str(exc)}


def get_run_error(run_output: Optional[RunOutput]) -> Optional[str]:
    """Return an error message if Agno captured a failed API call inside RunOutput."""
    if run_output is None:
        return "Agent returned no output."
    status = str(getattr(run_output, "status", "")).lower()
    content = str(getattr(run_output, "content", "") or "")
    if "error" in status:
        return content or "Agent run failed."
    lowered = content.lower()
    if "status_code: 401" in lowered or "incorrect api key" in lowered:
        return content
    if "status_code: 429" in lowered or "too many requests" in lowered:
        return content
    return None


def show_friendly_api_error(error_text: str) -> None:
    lowered = error_text.lower()
    if "401" in lowered or "incorrect api key" in lowered or "invalid api token" in lowered:
        st.error(
            "Invalid Cohere API key (401). Check your secrets configuration or enter a valid key in the sidebar."
        )
    elif "429" in lowered or "rate limit" in lowered or "too many requests" in lowered:
        st.error(
            "API rate limit hit right now (Cohere Trial allows 20 requests/min). "
            "Please wait ~60 seconds and try again, or enter your own keys in the sidebar."
        )
    else:
        st.error(f"Something went wrong: {error_text}")


def generate_ics_content(plan_text: str, destination: str = "Travel", start_date: Optional[datetime] = None) -> bytes:
    """Generate an ICS calendar file from a day-by-day itinerary."""
    cal = Calendar()
    cal.add("prodid", "-//AI Travel Planner//github.com//")
    cal.add("version", "2.0")

    if start_date is None:
        start_date = datetime.today()

    day_pattern = re.compile(
        r"(?:^|\n)[#*\s]*Day\s+(\d+)[:\s\-–—\*]+(.*?)(?=(?:\n[#*\s]*Day\s+\d+[:\s\-–—\*])|$)",
        re.DOTALL | re.IGNORECASE,
    )
    days = day_pattern.findall(plan_text)

    if not days:
        event = Event()
        event.add("summary", f"{destination} Itinerary")
        event.add("description", plan_text.strip())
        event.add("dtstart", start_date.date())
        event.add("dtend", start_date.date())
        event.add("dtstamp", datetime.now())
        cal.add_component(event)
    else:
        for day_num, day_content in days:
            day_num_int = int(day_num)
            current_date = start_date + timedelta(days=day_num_int - 1)

            event = Event()
            event.add("summary", f"{destination} — Day {day_num_int}")
            event.add("description", day_content.strip())
            event.add("dtstart", current_date.date())
            event.add("dtend", current_date.date())
            event.add("dtstamp", datetime.now())
            cal.add_component(event)

    return cal.to_ical()


def parse_concierge_reply(raw_reply: str) -> tuple[str, Optional[str]]:
    """Split conversational reply from an optional <UPDATED_ITINERARY> block."""
    match = re.search(
        r"<UPDATED_ITINERARY>(.*?)</UPDATED_ITINERARY>",
        raw_reply,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return raw_reply.strip(), None
    updated_plan = match.group(1).strip()
    chat_note = (raw_reply[: match.start()] + raw_reply[match.end() :]).strip()
    if not chat_note:
        chat_note = "Done — I've updated your itinerary above, and your calendar file is synced."
    return chat_note, updated_plan


def build_agents(cohere_api_key: str, serp_api_key: str) -> tuple[Agent, Agent, Agent]:
    model = Cohere(id="command-a-03-2025", api_key=cohere_api_key)

    researcher = Agent(
        name="Researcher",
        role="Researches real places, neighborhoods, food, photo spots, and stays for a destination",
        model=model,
        description=dedent(
            """\
            You are a sharp travel researcher. Given a destination, run 3 targeted Google searches
            to gather genuine local highlights, walkable neighborhoods, food spots, hidden gems,
            and stays across budgets.
            """
        ),
        instructions=[
            "Generate 3 focused search terms covering: (1) top neighborhoods & highlights, (2) local food & hidden gems, (3) practical stays & best timing.",
            "Call `search_google` for each term.",
            "Return a concise, well-organized factual summary (max ~450 words) of the 10–12 best real places and neighborhoods found. No fluff.",
        ],
        tools=[SerpApiTools(api_key=serp_api_key)],
        add_datetime_to_context=True,
    )

    planner = Agent(
        name="Planner",
        role="Creates observant, vibe-matched, neighborhood-clustered itineraries",
        model=model,
        description=dedent(
            """\
            You are an observant, effortlessly charming travel planner—warm, perceptive, and witty,
            never cheesy or pushy. You read between the lines of what a traveler actually wants
            and build practical, anti-generic plans.
            """
        ),
        instructions=[
            "Start with ONE short, sharp, friendly sentence 'reading' their trip based on their motive, pace, budget, and note (no roleplay clichés or mention of TV characters).",
            "Group each day around 1–2 walkable neighborhoods so the traveler isn't zigzagging across town.",
            "Format every day starting with `### Day 1: <Short Area Theme>`, `### Day 2: ...`, etc., with crisp Morning / Afternoon / Evening bullets.",
            "Match the motive directly: 'Photos & Content' -> golden-hour angles, aesthetic cafés, crowd-free windows; 'Actually Unwind' -> unhurried mornings, scenic pauses, zero FOMO; 'Eat & Wander Local' -> markets, beloved local spots, backstreets; 'Hit the Icons' -> landmarks timed smartly to dodge crowds + one nearby detour.",
            "End every day with a 1-line `**Plan B (Rain / Crowds / Low Energy):**` swap.",
            "Add a brief 2–3 line stay-area recommendation at the end matching their budget.",
            "Stay grounded in the provided research. Never invent fake places. Keep the entire response crisp and scannable.",
        ],
        add_datetime_to_context=True,
    )

    concierge = Agent(
        name="Concierge",
        role="Answers follow-up questions and updates the itinerary using cached research without new web searches",
        model=model,
        description=dedent(
            """\
            You are the same sharp, warm, observant travel planner continuing the conversation.
            You answer follow-up questions concisely or refine the existing itinerary in place.
            """
        ),
        instructions=[
            "Keep conversational replies crisp, perceptive, and helpful (3–6 lines unless updating the itinerary).",
            "If the user only asks a question (timing, budget, walkability, photo tips, packing, food), answer directly without rewriting the whole itinerary.",
            "If the user asks to change, swap, shorten, slow down, or adjust the itinerary, write a 1–2 line friendly note first, then provide the FULL updated day-by-day itinerary wrapped strictly inside <UPDATED_ITINERARY> and </UPDATED_ITINERARY> tags.",
            "Keep `### Day N:` headings and `**Plan B:**` lines intact whenever you output <UPDATED_ITINERARY>.",
            "Never invent places outside what you know from the trip research and reliable general geography.",
        ],
        add_datetime_to_context=True,
    )

    return researcher, planner, concierge


# --- Page Config & Session State ---
st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="centered")

if "saved_trips" not in st.session_state:
    st.session_state.saved_trips = {}       # trip_id -> dict
if "active_trip_id" not in st.session_state:
    st.session_state.active_trip_id = None
if "session_trips_used" not in st.session_state:
    st.session_state.session_trips_used = 0
if "session_followups_used" not in st.session_state:
    st.session_state.session_followups_used = 0


# --- Resolve Keys & Sidebar (Decluttered) ---
shared_cohere_key = get_configured_secret("COHERE_API_KEY")
shared_serp_key = get_configured_secret("SERPAPI_API_KEY")
has_shared_keys = bool(shared_cohere_key and shared_serp_key)

cohere_tracker = get_cohere_tracker()
trip_cache = get_trip_cache()

with st.sidebar:
    st.header("✈️ Trip Console")

    # Optional BYOK (collapsed when shared keys exist)
    with st.expander("🔑 Use your own API keys (optional)", expanded=not has_shared_keys):
        if has_shared_keys:
            st.caption("Shared demo keys are active. Add your own keys only if you want unlimited trips.")
        else:
            st.caption("No server keys configured. Add your Cohere & SerpAPI keys to begin.")
        user_cohere_key = st.text_input("Cohere API Key", type="password", key="byok_cohere")
        user_serp_key = st.text_input("SerpAPI Key", type="password", key="byok_serp")

    using_own_keys = bool(user_cohere_key.strip() and user_serp_key.strip())
    cohere_api_key = user_cohere_key.strip() if using_own_keys else shared_cohere_key
    serp_api_key = user_serp_key.strip() if using_own_keys else shared_serp_key

    # Compact session summary
    if using_own_keys:
        st.success("Using your own keys (no session cap).")
    elif has_shared_keys:
        trips_left = max(0, SESSION_MAX_TRIPS - st.session_state.session_trips_used)
        followups_left = max(0, SESSION_MAX_FOLLOWUPS - st.session_state.session_followups_used)
        st.progress(trips_left / SESSION_MAX_TRIPS)
        st.caption(
            f"**{trips_left}/{SESSION_MAX_TRIPS}** new trips left  ·  "
            f"**{followups_left}/{SESSION_MAX_FOLLOWUPS}** follow-ups left  \n"
            "_Cached trips & follow-ups use 0 web searches._"
        )

    # Recent Trips Switcher (appears once user plans 2+ trips in this session)
    if len(st.session_state.saved_trips) >= 2:
        st.divider()
        st.subheader("Recent Trips")
        trip_ids = list(st.session_state.saved_trips.keys())
        current_idx = (
            trip_ids.index(st.session_state.active_trip_id)
            if st.session_state.active_trip_id in trip_ids
            else len(trip_ids) - 1
        )
        selected_id = st.radio(
            "Switch trip (0 quota used)",
            options=trip_ids,
            index=current_idx,
            format_func=lambda tid: st.session_state.saved_trips[tid]["label"],
            label_visibility="collapsed",
        )
        if selected_id != st.session_state.active_trip_id:
            st.session_state.active_trip_id = selected_id
            st.rerun()

    # Live API Quotas (tucked cleanly in a collapsed expander)
    serp_quota: Optional[dict] = fetch_serpapi_quota(serp_api_key) if serp_api_key else None
    cohere_status = cohere_tracker.get_status()
    cached_dests, cached_plans = trip_cache.stats()

    if cohere_api_key or serp_api_key:
        with st.expander("📊 Live API Quotas", expanded=False):
            if serp_quota and "error" not in serp_quota:
                monthly_limit = int(serp_quota.get("searches_per_month", 250) or 250)
                searches_left = int(
                    serp_quota.get("total_searches_left", serp_quota.get("plan_searches_left", 0))
                )
                hourly_used = int(serp_quota.get("this_hour_searches", 0))
                hourly_limit = int(serp_quota.get("account_rate_limit_per_hour", 50) or 50)
                renewal_date = serp_quota.get("plan_renewal_date", "Monthly billing date")
                st.caption(
                    f"**Web Search (SerpAPI)**  \n"
                    f"Monthly: **{searches_left} / {monthly_limit}** left (resets {renewal_date})  \n"
                    f"This hour: **{hourly_used} / {hourly_limit}** used"
                )
            elif serp_api_key:
                st.caption("**Web Search (SerpAPI):** Live quota unavailable right now.")

            if cohere_api_key:
                reset_note = (
                    f"resets in ~{cohere_status['rpm_reset_sec']}s"
                    if cohere_status["rpm_reset_sec"] > 0
                    else "ready"
                )
                st.caption(
                    f"**AI Model (Cohere Trial)**  \n"
                    f"Per minute: **{cohere_status['rpm_remaining']} / {cohere_status['rpm_limit']}** left ({reset_note})  \n"
                    f"Monthly (app-tracked): **{cohere_status['month_remaining']} / {cohere_status['month_limit']}** left "
                    f"(resets {cohere_status['month_reset_date']})"
                )

            st.caption(f"**Server Cache:** {cached_dests} places · {cached_plans} plans saved")


# --- Main App UI ---
st.title("✈️ AI Travel Planner")
st.caption("Tell me where you're headed—and what you're actually going for.")

if not (cohere_api_key and serp_api_key):
    st.info("Add your Cohere and SerpAPI keys in the sidebar (or configure Streamlit Secrets) to start planning.")
    st.stop()

# Compact Vibe-First Intake
row1_col1, row1_col2 = st.columns([3, 1])
with row1_col1:
    destination = st.text_input("Destination", placeholder="e.g., Kyoto, Goa, Lisbon")
with row1_col2:
    num_days = st.number_input("Days", min_value=1, max_value=30, value=5)

row2_col1, row2_col2, row2_col3 = st.columns([2, 1, 1])
with row2_col1:
    motive = st.selectbox("The real motive", MOTIVE_OPTIONS, index=0)
with row2_col2:
    pace = st.selectbox("Pace", PACE_OPTIONS, index=1)
with row2_col3:
    budget = st.selectbox("Budget", BUDGET_OPTIONS, index=1)

personal_note = st.text_input(
    "Anything I should notice? (optional)",
    placeholder="e.g., hate waking up before 10am, vegetarian, travelling with parents...",
)

plan_clicked = st.button("Plan My Trip", type="primary", use_container_width=True)

if plan_clicked:
    clean_dest = destination.strip()
    if not clean_dest:
        st.warning("Give me at least a destination—I'm good, not psychic.")
    else:
        dest_key = normalize_text(clean_dest)
        note_key = normalize_text(personal_note)
        plan_key = (dest_key, int(num_days), motive, pace, budget, note_key)
        trip_id = f"{dest_key}|{int(num_days)}|{motive}|{pace}|{budget}|{note_key}"

        cached_plan = trip_cache.get_plan(plan_key)
        cached_research = trip_cache.get_research(dest_key)

        # Case 1: Exact plan already cached (0 searches, 0 Cohere calls, 0 session quota!)
        if cached_plan:
            if trip_id not in st.session_state.saved_trips:
                st.session_state.saved_trips[trip_id] = {
                    "id": trip_id,
                    "label": f"{clean_dest} ({num_days}d · {motive})",
                    "destination": clean_dest,
                    "num_days": int(num_days),
                    "motive": motive,
                    "pace": pace,
                    "budget": budget,
                    "note": personal_note.strip(),
                    "research_summary": (cached_research or "")[:MAX_RESEARCH_CONTEXT_CHARS],
                    "itinerary": cached_plan,
                    "messages": [],
                    "cache_badge": "⚡ Instant plan loaded from cache (0 searches · 0 AI calls used)",
                }
            st.session_state.active_trip_id = trip_id
            st.rerun()

        # Otherwise we need Planner (1 call) and possibly Researcher (~4 calls + 3 searches)
        needs_research = cached_research is None
        estimated_cohere_calls = (
            ESTIMATED_RESEARCH_CALLS + ESTIMATED_PLANNER_CALLS
            if needs_research
            else ESTIMATED_PLANNER_CALLS
        )

        if not using_own_keys and st.session_state.session_trips_used >= SESSION_MAX_TRIPS:
            st.error(
                f"You've used all {SESSION_MAX_TRIPS} new trips for this session. "
                "You can still chat with your current plan below, or add your own keys in the sidebar."
            )
        elif needs_research and serp_quota and "error" not in serp_quota and int(
            serp_quota.get("total_searches_left", serp_quota.get("plan_searches_left", 0))
        ) < ESTIMATED_SEARCHES_PER_TRIP:
            renewal_date = serp_quota.get("plan_renewal_date", "the next billing cycle")
            st.error(
                f"SerpAPI monthly search quota is exhausted (resets on {renewal_date}). "
                "Add your own SerpAPI key in the sidebar to research brand-new places."
            )
        else:
            allowed, limit_msg = (
                (True, "") if using_own_keys else cohere_tracker.can_run(estimated_cohere_calls)
            )
            if not allowed:
                st.warning(limit_msg)
            else:
                researcher, planner, _ = build_agents(cohere_api_key, serp_api_key)
                try:
                    research_text = cached_research
                    if needs_research:
                        with st.spinner(f"Scouting {clean_dest}..."):
                            research_out: RunOutput = researcher.run(
                                f"Research {clean_dest} for travelers: top walkable neighborhoods, local highlights, "
                                f"photo-worthy spots, great local food, hidden gems, and stays across budgets.",
                                stream=False,
                            )
                        research_err = get_run_error(research_out)
                        if research_err:
                            show_friendly_api_error(research_err)
                            st.stop()
                        research_text = str(research_out.content or "").strip()
                        trip_cache.set_research(dest_key, research_text)
                        fetch_serpapi_quota.clear()

                    with st.spinner("Tailoring your itinerary..."):
                        planner_prompt = dedent(
                            f"""\
                            Destination: {clean_dest}
                            Duration: {num_days} days
                            Real Motive: {motive}
                            Pace: {pace}
                            Budget: {budget}
                            Personal Note: {personal_note.strip() or "None"}

                            Research Notes:
                            {(research_text or "")[:MAX_RESEARCH_CONTEXT_CHARS]}

                            Build the itinerary now.
                            """
                        )
                        plan_out: RunOutput = planner.run(planner_prompt, stream=False)

                    plan_err = get_run_error(plan_out)
                    if plan_err:
                        show_friendly_api_error(plan_err)
                    else:
                        itinerary_text = str(plan_out.content or "").strip()
                        trip_cache.set_plan(plan_key, itinerary_text)

                        badge = (
                            "♻️ Reused cached destination research (0 web searches used)"
                            if not needs_research
                            else ""
                        )
                        st.session_state.saved_trips[trip_id] = {
                            "id": trip_id,
                            "label": f"{clean_dest} ({num_days}d · {motive})",
                            "destination": clean_dest,
                            "num_days": int(num_days),
                            "motive": motive,
                            "pace": pace,
                            "budget": budget,
                            "note": personal_note.strip(),
                            "research_summary": (research_text or "")[:MAX_RESEARCH_CONTEXT_CHARS],
                            "itinerary": itinerary_text,
                            "messages": [],
                            "cache_badge": badge,
                        }
                        st.session_state.active_trip_id = trip_id

                        if not using_own_keys:
                            st.session_state.session_trips_used += 1
                            cohere_tracker.record_calls(estimated_cohere_calls)
                        st.rerun()

                except Exception as exc:
                    show_friendly_api_error(str(exc))


# --- Active Trip Display + Smart Follow-Up Concierge (0 Web Searches) ---
active_trip = (
    st.session_state.saved_trips.get(st.session_state.active_trip_id)
    if st.session_state.active_trip_id
    else None
)

if active_trip:
    st.divider()

    header_col, dl_col = st.columns([3, 1.3])
    with header_col:
        st.subheader(f"{active_trip['destination']} · {active_trip['num_days']} Days")
        meta_line = f"{active_trip['motive']} · {active_trip['pace']} pace · {active_trip['budget']}"
        if active_trip.get("cache_badge"):
            meta_line += f"  \n{active_trip['cache_badge']}"
        st.caption(meta_line)
    with dl_col:
        ics_bytes = generate_ics_content(
            active_trip["itinerary"],
            destination=active_trip["destination"],
        )
        safe_filename = re.sub(r"[^a-z0-9]+", "_", normalize_text(active_trip["destination"])).strip("_") or "travel"
        st.download_button(
            label="📅 Download .ics",
            data=ics_bytes,
            file_name=f"{safe_filename}_itinerary.ics",
            mime="text/calendar",
            use_container_width=True,
        )

    st.markdown(active_trip["itinerary"])

    # --- Smart Follow-Up Concierge ---
    st.divider()
    st.markdown("#### 💬 Refine or ask anything")
    st.caption("Uses your saved trip research — **0 web searches** used. Ask to swap a day and the calendar updates too.")

    # Quick-tap suggestion chips
    chip_col1, chip_col2, chip_col3 = st.columns(3)
    quick_prompt: Optional[str] = None
    with chip_col1:
        if st.button("✨ More photo-worthy", use_container_width=True):
            quick_prompt = "Make the spots and timing more aesthetic and photo-worthy (golden hour, best angles)."
    with chip_col2:
        if st.button("💸 Make it cheaper", use_container_width=True):
            quick_prompt = "Adjust this itinerary to be more budget-friendly while keeping the same vibe."
    with chip_col3:
        if st.button("🗺️ More hidden gems", use_container_width=True):
            quick_prompt = "Swap the most touristy stop for an underrated local hidden gem."

    # Display conversation history for this trip
    for msg in active_trip["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed_prompt = st.chat_input("e.g., Swap Day 2 afternoon for something indoors, or ask best sunset time...")
    followup_prompt = quick_prompt or typed_prompt

    if followup_prompt:
        if not using_own_keys and st.session_state.session_followups_used >= SESSION_MAX_FOLLOWUPS:
            st.warning(
                f"You've reached the {SESSION_MAX_FOLLOWUPS} follow-up limit for this session. "
                "Add your own API keys in the sidebar for unlimited tweaks."
            )
        else:
            allowed, limit_msg = (
                (True, "") if using_own_keys else cohere_tracker.can_run(ESTIMATED_PLANNER_CALLS)
            )
            if not allowed:
                st.warning(limit_msg)
            else:
                _, _, concierge = build_agents(cohere_api_key, serp_api_key)
                recent_history = active_trip["messages"][-4:]
                history_text = "\n".join(
                    f"{m['role'].capitalize()}: {m['content']}" for m in recent_history
                )
                concierge_prompt = dedent(
                    f"""\
                    Trip Context:
                    - Destination: {active_trip['destination']} ({active_trip['num_days']} days)
                    - Motive: {active_trip['motive']} | Pace: {active_trip['pace']} | Budget: {active_trip['budget']}
                    - Personal Note: {active_trip['note'] or "None"}

                    Current Itinerary:
                    {active_trip['itinerary']}

                    Cached Research Notes:
                    {active_trip['research_summary']}

                    Recent Chat:
                    {history_text or "None"}

                    User Follow-up:
                    {followup_prompt}
                    """
                )
                try:
                    with st.spinner("Thinking..."):
                        reply_out: RunOutput = concierge.run(concierge_prompt, stream=False)

                    reply_err = get_run_error(reply_out)
                    if reply_err:
                        show_friendly_api_error(reply_err)
                    else:
                        chat_note, updated_plan = parse_concierge_reply(str(reply_out.content or ""))
                        active_trip["messages"].append({"role": "user", "content": followup_prompt})
                        active_trip["messages"].append({"role": "assistant", "content": chat_note})
                        if updated_plan:
                            active_trip["itinerary"] = updated_plan
                            active_trip["cache_badge"] = "✏️ Customized via follow-up (calendar synced)"
                        if not using_own_keys:
                            st.session_state.session_followups_used += 1
                            cohere_tracker.record_calls(ESTIMATED_PLANNER_CALLS)
                        st.rerun()

                except Exception as exc:
                    show_friendly_api_error(str(exc))