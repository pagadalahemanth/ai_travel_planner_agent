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


# --- Quota & Guardrail Settings (Cohere Trial + SerpAPI Free) ---
COHERE_RPM_LIMIT = 20           # Cohere Trial limit: 20 requests / minute
COHERE_MONTHLY_LIMIT = 1000     # Cohere Trial limit: 1,000 calls / month
ESTIMATED_COHERE_CALLS_PER_TRIP = 5  # ~3-4 Researcher turns + 1 Planner call
ESTIMATED_SEARCHES_PER_TRIP = 3      # Researcher generates 3 search queries
SESSION_MAX_TRIPS = 3                # Per-visitor cap when using shared keys


def get_configured_secret(name: str) -> str:
    """Read a key from env vars or Streamlit secrets without crashing if secrets.toml is missing."""
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def next_month_reset_date(now: Optional[datetime] = None) -> str:
    """Return the first day of next month (YYYY-MM-DD)."""
    now = now or datetime.now()
    if now.month == 12:
        return f"{now.year + 1}-01-01"
    return f"{now.year}-{now.month + 1:02d}-01"


class CohereUsageTracker:
    """Thread-safe shared tracker for Cohere Trial RPM (rolling 60s) and monthly call counts."""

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
                f"Please wait ~{wait}s and try again.",
            )
        return True, ""

    def record_calls(self, count: int) -> None:
        with self._lock:
            now_ts = time.time()
            self._prune(now_ts)
            self._call_timestamps.extend([now_ts] * count)
            self._month_calls += count


@st.cache_resource
def get_cohere_tracker() -> CohereUsageTracker:
    """Shared across all users on the same Streamlit server instance."""
    return CohereUsageTracker()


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


def generate_ics_content(plan_text: str, start_date: Optional[datetime] = None) -> bytes:
    """Generate an ICS calendar file from a travel itinerary text."""
    cal = Calendar()
    cal.add("prodid", "-//AI Travel Planner//github.com//")
    cal.add("version", "2.0")

    if start_date is None:
        start_date = datetime.today()

    day_pattern = re.compile(r"Day (\d+)[:\s]+(.*?)(?=Day \d+|$)", re.DOTALL)
    days = day_pattern.findall(plan_text)

    if not days:
        event = Event()
        event.add("summary", "Travel Itinerary")
        event.add("description", plan_text)
        event.add("dtstart", start_date.date())
        event.add("dtend", start_date.date())
        event.add("dtstamp", datetime.now())
        cal.add_component(event)
    else:
        for day_num, day_content in days:
            day_num_int = int(day_num)
            current_date = start_date + timedelta(days=day_num_int - 1)

            event = Event()
            event.add("summary", f"Day {day_num_int} Itinerary")
            event.add("description", day_content.strip())
            event.add("dtstart", current_date.date())
            event.add("dtend", current_date.date())
            event.add("dtstamp", datetime.now())
            cal.add_component(event)

    return cal.to_ical()


# --- Page Config & Session State ---
st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="centered")

if "itinerary" not in st.session_state:
    st.session_state.itinerary = None
if "session_trips_used" not in st.session_state:
    st.session_state.session_trips_used = 0


# --- Resolve API Keys (Zero-Friction by Default + Optional BYOK in Sidebar) ---
shared_cohere_key = get_configured_secret("COHERE_API_KEY")
shared_serp_key = get_configured_secret("SERPAPI_API_KEY")
has_shared_keys = bool(shared_cohere_key and shared_serp_key)

with st.sidebar:
    st.header("📊 Usage & Limits")

    with st.expander("🔑 Use your own API keys (optional)", expanded=not has_shared_keys):
        if has_shared_keys:
            st.caption("Shared demo keys are active. Enter your own keys only if you want unlimited session trips.")
        else:
            st.caption("No server keys configured. Enter your Cohere and SerpAPI keys to start.")
        user_cohere_key = st.text_input("Cohere API Key", type="password", key="byok_cohere")
        user_serp_key = st.text_input("SerpAPI Key", type="password", key="byok_serp")

    using_own_keys = bool(user_cohere_key.strip() and user_serp_key.strip())
    cohere_api_key = user_cohere_key.strip() if using_own_keys else shared_cohere_key
    serp_api_key = user_serp_key.strip() if using_own_keys else shared_serp_key

    # 1. Per-session limit display
    if using_own_keys:
        st.success("Using your own API keys (no session cap).")
    elif has_shared_keys:
        trips_left = max(0, SESSION_MAX_TRIPS - st.session_state.session_trips_used)
        st.subheader("Your Session")
        st.progress(trips_left / SESSION_MAX_TRIPS)
        st.caption(f"**{trips_left} / {SESSION_MAX_TRIPS}** free trips remaining in this session.")

    # 2. Live SerpAPI Quota (exact from SerpAPI Account API)
    serp_quota: Optional[dict] = None
    if serp_api_key:
        st.subheader("Live Web Search (SerpAPI)")
        serp_quota = fetch_serpapi_quota(serp_api_key)
        if serp_quota and "error" not in serp_quota:
            monthly_limit = int(serp_quota.get("searches_per_month", 250) or 250)
            searches_left = int(
                serp_quota.get("total_searches_left", serp_quota.get("plan_searches_left", 0))
            )
            hourly_used = int(serp_quota.get("this_hour_searches", 0))
            hourly_limit = int(serp_quota.get("account_rate_limit_per_hour", 50) or 50)
            renewal_date = serp_quota.get("plan_renewal_date", "Monthly billing date")
            est_trips_left = searches_left // ESTIMATED_SEARCHES_PER_TRIP

            st.progress(min(1.0, max(0.0, searches_left / max(1, monthly_limit))))
            st.caption(
                f"**{searches_left} / {monthly_limit}** searches left (~{est_trips_left} trips)  \n"
                f"This hour: **{hourly_used} / {hourly_limit}** used  \n"
                f"Resets on: **{renewal_date}**"
            )
        else:
            st.caption("Live SerpAPI quota unavailable right now.")

    # 3. Cohere Trial Tracker (RPM + Monthly)
    cohere_tracker = get_cohere_tracker()
    cohere_status = cohere_tracker.get_status()
    if cohere_api_key:
        st.subheader("AI Model (Cohere Trial)")
        rpm_ratio = cohere_status["rpm_remaining"] / max(1, cohere_status["rpm_limit"])
        st.progress(min(1.0, max(0.0, rpm_ratio)))
        reset_note = (
            f"resets in **~{cohere_status['rpm_reset_sec']}s**"
            if cohere_status["rpm_reset_sec"] > 0
            else "ready now"
        )
        st.caption(
            f"Per minute: **{cohere_status['rpm_remaining']} / {cohere_status['rpm_limit']}** calls left ({reset_note})  \n"
            f"Monthly (app-tracked): **{cohere_status['month_remaining']} / {cohere_status['month_limit']}** left  \n"
            f"Resets on: **{cohere_status['month_reset_date']}**"
        )
        st.caption(
            f"_1 itinerary uses ~{ESTIMATED_COHERE_CALLS_PER_TRIP} AI calls & ~{ESTIMATED_SEARCHES_PER_TRIP} web searches._"
        )


# --- Main App UI ---
st.title("✈️ AI Travel Planner")
st.caption("Research your destination and build a personalized day-by-day itinerary with Cohere + live web search.")

if not (cohere_api_key and serp_api_key):
    st.info("Add your Cohere and SerpAPI keys in the sidebar (or configure `.streamlit/secrets.toml`) to start planning.")
    st.stop()

researcher = Agent(
    name="Researcher",
    role="Searches for travel destinations, activities, and accommodations based on user preferences",
    model=Cohere(id="command-a-03-2025", api_key=cohere_api_key),
    description=dedent(
        """\
        You are a world-class travel researcher. Given a travel destination and the number of days the user wants to travel for,
        generate a list of search terms for finding relevant travel activities and accommodations.
        Then search the web for each term, analyze the results, and return the 10 most relevant results.
        """
    ),
    instructions=[
        "Given a travel destination and the number of days the user wants to travel for, first generate a list of 3 search terms related to that destination and the number of days.",
        "For each search term, `search_google` and analyze the results.",
        "From the results of all searches, return the 10 most relevant results to the user's preferences.",
        "Remember: the quality of the results is important.",
    ],
    tools=[SerpApiTools(api_key=serp_api_key)],
    add_datetime_to_context=True,
)

planner = Agent(
    name="Planner",
    role="Generates a draft itinerary based on user preferences and research results",
    model=Cohere(id="command-a-03-2025", api_key=cohere_api_key),
    description=dedent(
        """\
        You are a senior travel planner. Given a travel destination, the number of days the user wants to travel for, and a list of research results,
        your goal is to generate a draft itinerary that meets the user's needs and preferences.
        """
    ),
    instructions=[
        "Given a travel destination, the number of days the user wants to travel for, and a list of research results, generate a draft itinerary that includes suggested activities and accommodations.",
        "Ensure the itinerary is well-structured, informative, and engaging.",
        "Ensure you provide a nuanced and balanced itinerary, quoting facts where possible.",
        "Remember: the quality of the itinerary is important.",
        "Focus on clarity, coherence, and overall quality.",
        "Never make up facts or plagiarize. Always provide proper attribution.",
    ],
    add_datetime_to_context=True,
)

destination = st.text_input("Where do you want to go?", placeholder="e.g., Kyoto, Japan")
num_days = st.number_input("How many days do you want to travel for?", min_value=1, max_value=30, value=5)

col1, col2 = st.columns(2)

with col1:
    generate_clicked = st.button("Generate Itinerary", type="primary", use_container_width=True)

with col2:
    if st.session_state.itinerary:
        ics_content = generate_ics_content(st.session_state.itinerary)
        st.download_button(
            label="Download Itinerary (.ics)",
            data=ics_content,
            file_name="travel_itinerary.ics",
            mime="text/calendar",
            use_container_width=True,
        )

if generate_clicked:
    if not destination.strip():
        st.warning("Please enter a destination before generating an itinerary.")
    elif not using_own_keys and st.session_state.session_trips_used >= SESSION_MAX_TRIPS:
        st.error(
            f"You've used all {SESSION_MAX_TRIPS} free trips for this session. "
            "Add your own Cohere & SerpAPI keys in the sidebar to continue."
        )
    elif serp_quota and "error" not in serp_quota and int(
        serp_quota.get("total_searches_left", serp_quota.get("plan_searches_left", 0))
    ) < ESTIMATED_SEARCHES_PER_TRIP:
        renewal_date = serp_quota.get("plan_renewal_date", "the next billing cycle")
        st.error(
            f"SerpAPI monthly search quota is exhausted (resets on {renewal_date}). "
            "Enter your own SerpAPI key in the sidebar to keep going."
        )
    else:
        allowed, limit_msg = (True, "") if using_own_keys else cohere_tracker.can_run(ESTIMATED_COHERE_CALLS_PER_TRIP)
        if not allowed:
            st.warning(limit_msg)
        else:
            try:
                with st.spinner("Researching your destination..."):
                    research_results: RunOutput = researcher.run(
                        f"Research {destination.strip()} for a {num_days} day trip",
                        stream=False,
                    )

                with st.spinner("Creating your personalized itinerary..."):
                    prompt = f"""
                    Destination: {destination.strip()}
                    Duration: {num_days} days
                    Research Results: {research_results.content}

                    Please create a detailed itinerary based on this research.
                    """
                    response: RunOutput = planner.run(prompt, stream=False)

                st.session_state.itinerary = response.content
                if not using_own_keys:
                    st.session_state.session_trips_used += 1
                    cohere_tracker.record_calls(ESTIMATED_COHERE_CALLS_PER_TRIP)
                fetch_serpapi_quota.clear()
                st.rerun()

            except Exception as exc:
                err_text = str(exc).lower()
                if "429" in err_text or "rate limit" in err_text or "too many requests" in err_text:
                    st.error(
                        "API rate limit hit right now (Cohere Trial allows 20 requests/min). "
                        "Please wait ~60 seconds and try again, or enter your own keys in the sidebar."
                    )
                else:
                    st.error(f"Could not generate itinerary: {exc}")

if st.session_state.itinerary:
    st.divider()
    st.markdown(st.session_state.itinerary)