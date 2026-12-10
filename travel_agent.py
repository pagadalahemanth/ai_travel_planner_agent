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
ESTIMATED_PLANNER_CALLS = 1           # 1 Planner / Concierge call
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

DEFAULT_FOLLOWUP_OPTIONS = [
    "Cut the per-person budget",
    "Swap a touristy stop for a local spot",
    "Make the schedule more relaxed",
]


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
        self._plans: dict[tuple, tuple[float, dict]] = {}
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

    def get_plan(self, plan_key: tuple) -> Optional[dict]:
        with self._lock:
            entry = self._plans.get(plan_key)
            if not entry:
                return None
            saved_at, payload = entry
            if time.time() - saved_at > PLAN_CACHE_TTL_SEC:
                self._plans.pop(plan_key, None)
                return None
            return payload

    def set_plan(self, plan_key: tuple, payload: dict) -> None:
        with self._lock:
            if len(self._plans) >= self._max_plans:
                oldest_key = min(self._plans, key=lambda k: self._plans[k][0])
                self._plans.pop(oldest_key, None)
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


def extract_ai_followup(text: str) -> tuple[str, str, list[str]]:
    """Extract optional <FOLLOWUP_QUESTION> and <FOLLOWUP_OPTIONS> tags from a model response."""
    q_match = re.search(
        r"<FOLLOWUP_QUESTION>(.*?)</FOLLOWUP_QUESTION>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    opt_match = re.search(
        r"<FOLLOWUP_OPTIONS>(.*?)</FOLLOWUP_OPTIONS>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    clean_text = re.sub(
        r"<FOLLOWUP_QUESTION>.*?</FOLLOWUP_QUESTION>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    clean_text = re.sub(
        r"<FOLLOWUP_OPTIONS>.*?</FOLLOWUP_OPTIONS>",
        "",
        clean_text,
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()

    question = q_match.group(1).strip() if q_match else ""
    options: list[str] = []
    if opt_match:
        for line in opt_match.group(1).splitlines():
            cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
            if cleaned:
                options.append(cleaned)
    return clean_text, question, options[:3]


def parse_concierge_reply(raw_reply: str) -> tuple[str, Optional[str], str, list[str]]:
    """Split conversational reply, optional <UPDATED_ITINERARY>, and optional next follow-up prompt."""
    without_q, next_q, next_opts = extract_ai_followup(raw_reply)

    match = re.search(
        r"<UPDATED_ITINERARY>(.*?)</UPDATED_ITINERARY>",
        without_q,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return without_q.strip(), None, next_q, next_opts

    updated_plan = match.group(1).strip()
    chat_note = (without_q[: match.start()] + without_q[match.end() :]).strip()
    if not chat_note:
        chat_note = "Done — I've updated your itinerary above, and your calendar download is synced."
    return chat_note, updated_plan, next_q, next_opts


def generate_ics_content(plan_text: str, destination: str = "Travel", start_date: Optional[datetime] = None) -> bytes:
    """Generate an ICS calendar file from a day-by-day itinerary."""
    cal = Calendar()
    cal.add("prodid", "-//AI Travel Planner//github.com//")
    cal.add("version", "2.0")

    if start_date is None:
        start_date = datetime.today()

    day_pattern = re.compile(
        r"(?:^|\n)[#*\s]*Day\s+(\d+)[:\s\-–—\*]+(.*?)(?=(?:\n###\s+)|(?:\n[#*\s]*Day\s+\d+[:\s\-–—\*])|$)",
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


def build_agents(cohere_api_key: str, serp_api_key: str) -> tuple[Agent, Agent, Agent]:
    model = Cohere(id="command-a-03-2025", api_key=cohere_api_key)

    researcher = Agent(
        name="Researcher",
        role="Disambiguates the exact real-world destination and researches verified local places, food, and stays",
        model=model,
        description=dedent(
            """\
            You are a sharp travel researcher. Before searching, you ALWAYS lock onto one exact
            real-world City, State/Region, Country using the destination name and any user clues
            (such as spelling variants or local context like 'cricket' -> India).
            """
        ),
        instructions=[
            "FIRST, resolve the exact real-world `City, State/Region, Country` (e.g., 'Hasan' + 'cricket' -> 'Hassan, Karnataka, India'). Never search an ambiguous single word on its own.",
            "Include that full `City, State, Country` in ALL 3 Google search queries: (1) top areas & sights, (2) beloved local food & group-friendly eateries, (3) stays & rough local prices.",
            "Call `search_google` for each of the 3 queries.",
            "CRITICAL GEO CHECK: Discard every search result belonging to any other city or country. Never mix two cities.",
            "Start your output with `Resolved Location: <City, State/Region, Country>` followed by a concise factual brief (max ~450 words) of real spots, neighborhoods, food, stays, and typical local costs.",
        ],
        tools=[SerpApiTools(api_key=serp_api_key)],
        add_datetime_to_context=True,
    )

    planner = Agent(
        name="Planner",
        role="Creates observant, human-read, group-aware itineraries with per-person budget splits and one smart follow-up question",
        model=model,
        description=dedent(
            """\
            You are an observant, witty, disarmingly sharp travel planner—like a perceptive friend
            who catches what people didn't explicitly say, never uses travel-brochure clichés,
            and builds realistic plans for real humans.
            """
        ),
        instructions=[
            "BANNED CLICHÉS: Never use 'soak up', 'savor', 'hidden gem', 'best-kept secrets', 'culinary journey', 'vibrant', 'nestled', or 'tapestry'. Write like a sharp, grounded human.",
            "GEOGRAPHIC INTEGRITY: Use ONLY places physically in or within practical day-trip distance of the `Resolved Location` in the research. Never include places from another city or country.",
            "Start with a compact `**The Cold Read:**` (2 crisp bullets max) noticing real human details from their inputs—such as confirming an ambiguous place name, anticipating energy/hunger after a scheduled event, or how their group size shapes the day.",
            "STRICT SCHEDULE LOGIC: If the Personal Note gives a fixed commitment (e.g., 'cricket match on Day 1 till 12'), explicitly put that in its real time slot (e.g., `Morning (until 12:00 PM): Your cricket match`) and start the trip activities AFTER it—never place post-noon plans under Morning.",
            "Format each day starting with `### Day 1: <Short Area Theme>`, `### Day 2: ...`, clustering each day around 1–2 practical areas.",
            "Tailor to their motive & group size (for 2+ friends, favor shareable food, good group seating, and shared transport).",
            "End every day with a 1-line `**Plan B (Rain / Crowds / Low Energy):**` swap.",
            "After the days, add `### Stay & Rough Split` with: (1) 1–2 real stay areas/options for their budget & group size, and (2) a crisp 3–4 bullet per-person cost estimate in the destination's local currency (Stay split across the group + Food/day + Local transport split = **Est. total per person**; if 1 person, show solo estimate).",
            "Right below that, add a 1-line `**Honest Catch:**` giving one blunt, practical reality check (travel time, heat, crowds, or what to skip).",
            "FINALLY, at the very end, ask ONE sharp, trip-specific follow-up question about an unspoken detail you noticed (e.g., squad vibe, vehicle/transport choice, morning vs. late-night crowd) wrapped strictly in:\n<FOLLOWUP_QUESTION>Your single short question here</FOLLOWUP_QUESTION>\n<FOLLOWUP_OPTIONS>\nOption 1 (3-6 words)\nOption 2 (3-6 words)\nOption 3 (3-6 words)\n</FOLLOWUP_OPTIONS>",
        ],
        add_datetime_to_context=True,
    )

    concierge = Agent(
        name="Concierge",
        role="Answers follow-up questions and updates the itinerary + budget split using cached research without web searches",
        model=model,
        description=dedent(
            """\
            You are the same sharp, observant travel planner continuing the conversation.
            Zero clichés, realistic logistics, accurate group budget splits.
            """
        ),
        instructions=[
            "Keep conversational replies crisp and human (2–5 lines). Never use brochure clichés.",
            "If the user only asks a question (walkability, weather, timing, costs), answer directly without rewriting the itinerary.",
            "If the user answers your follow-up question OR asks to change/swap/adjust the plan or budget split, write a 1–2 line perceptive note first, then output the FULL updated itinerary (including `**The Cold Read:**`, `### Day N:` headings, `**Plan B:**`, `### Stay & Rough Split`, and `**Honest Catch:**`) wrapped strictly inside <UPDATED_ITINERARY> and </UPDATED_ITINERARY> tags.",
            "Never introduce places from another city or country.",
            "Optionally, if there is one more high-value detail worth tuning, include a fresh <FOLLOWUP_QUESTION> and <FOLLOWUP_OPTIONS> (3 short options) at the very end; otherwise omit those tags.",
        ],
        add_datetime_to_context=True,
    )

    return researcher, planner, concierge


def run_followup(
    active_trip: dict,
    followup_prompt: str,
    display_user_msg: str,
    cohere_api_key: str,
    serp_api_key: str,
    using_own_keys: bool,
    cohere_tracker: CohereUsageTracker,
) -> None:
    """Run a 0-search concierge turn and update active_trip in place."""
    if not using_own_keys and st.session_state.session_followups_used >= SESSION_MAX_FOLLOWUPS:
        st.warning(
            f"You've reached the {SESSION_MAX_FOLLOWUPS} follow-up limit for this session. "
            "Add your own API keys in the sidebar for unlimited tweaks."
        )
        return

    allowed, limit_msg = (
        (True, "") if using_own_keys else cohere_tracker.can_run(ESTIMATED_PLANNER_CALLS)
    )
    if not allowed:
        st.warning(limit_msg)
        return

    _, _, concierge = build_agents(cohere_api_key, serp_api_key)
    recent_history = active_trip["messages"][-4:]
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent_history
    )
    concierge_prompt = dedent(
        f"""\
        Trip Context:
        - Destination: {active_trip['destination']} ({active_trip['num_days']} days, {active_trip['num_people']} people)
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
        with st.spinner("Tuning your plan..."):
            reply_out: RunOutput = concierge.run(concierge_prompt, stream=False)

        reply_err = get_run_error(reply_out)
        if reply_err:
            show_friendly_api_error(reply_err)
            return

        chat_note, updated_plan, next_q, next_opts = parse_concierge_reply(
            str(reply_out.content or "")
        )
        active_trip["messages"].append({"role": "user", "content": display_user_msg})
        active_trip["messages"].append({"role": "assistant", "content": chat_note})
        if updated_plan:
            active_trip["itinerary"] = updated_plan
            active_trip["cache_badge"] = "✏️ Customized via follow-up (calendar & split synced)"
        if next_q:
            active_trip["ai_question"] = next_q
            active_trip["ai_options"] = next_opts or DEFAULT_FOLLOWUP_OPTIONS
        else:
            active_trip["ai_question"] = ""
            active_trip["ai_options"] = DEFAULT_FOLLOWUP_OPTIONS

        if not using_own_keys:
            st.session_state.session_followups_used += 1
            cohere_tracker.record_calls(ESTIMATED_PLANNER_CALLS)
        st.rerun()

    except Exception as exc:
        show_friendly_api_error(str(exc))


# --- Page Config & Session State ---
st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="centered")

if "saved_trips" not in st.session_state:
    st.session_state.saved_trips = {}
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


# --- Main App UI (Form kept open as requested) ---
st.title("✈️ AI Travel Planner")
st.caption("Tell me where you're headed—and what you're actually going for.")

if not (cohere_api_key and serp_api_key):
    st.info("Add your Cohere and SerpAPI keys in the sidebar (or configure Streamlit Secrets) to start planning.")
    st.stop()

row1_col1, row1_col2, row1_col3 = st.columns([2.6, 1, 1])
with row1_col1:
    destination = st.text_input("Destination", placeholder="e.g., Hassan, Karnataka or Goa")
with row1_col2:
    num_days = st.number_input("Days", min_value=1, max_value=30, value=3)
with row1_col3:
    num_people = st.number_input("People", min_value=1, max_value=20, value=4)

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
        st.warning("Give me at least a destination—I'm observant, not psychic.")
    else:
        dest_key = normalize_text(clean_dest)
        note_key = normalize_text(personal_note)
        plan_key = (dest_key, int(num_days), int(num_people), motive, pace, budget, note_key)
        trip_id = f"{dest_key}|{int(num_days)}|{int(num_people)}|{motive}|{pace}|{budget}|{note_key}"

        cached_plan = trip_cache.get_plan(plan_key)
        cached_research = trip_cache.get_research(dest_key)

        # Case 1: Exact plan already cached (0 searches, 0 Cohere calls, 0 session quota!)
        if cached_plan:
            if trip_id not in st.session_state.saved_trips:
                st.session_state.saved_trips[trip_id] = {
                    "id": trip_id,
                    "label": f"{clean_dest} ({num_days}d · {num_people}p)",
                    "destination": clean_dest,
                    "num_days": int(num_days),
                    "num_people": int(num_people),
                    "motive": motive,
                    "pace": pace,
                    "budget": budget,
                    "note": personal_note.strip(),
                    "research_summary": (cached_research or "")[:MAX_RESEARCH_CONTEXT_CHARS],
                    "itinerary": cached_plan["itinerary"],
                    "ai_question": cached_plan.get("ai_question", ""),
                    "ai_options": cached_plan.get("ai_options", DEFAULT_FOLLOWUP_OPTIONS),
                    "messages": [],
                    "cache_badge": "⚡ Instant plan loaded from cache (0 searches · 0 AI calls used)",
                }
            st.session_state.active_trip_id = trip_id
            st.rerun()

        needs_research = cached_research is None
        estimated_cohere_calls = (
            ESTIMATED_RESEARCH_CALLS + ESTIMATED_PLANNER_CALLS
            if needs_research
            else ESTIMATED_PLANNER_CALLS
        )

        if not using_own_keys and st.session_state.session_trips_used >= SESSION_MAX_TRIPS:
            st.error(
                f"You've used all {SESSION_MAX_TRIPS} new trips for this session. "
                "You can still refine your current plan below, or add your own keys in the sidebar."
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
                        with st.spinner(f"Locking onto {clean_dest} and scouting real spots..."):
                            research_prompt = dedent(
                                f"""\
                                Destination input: {clean_dest}
                                Group size: {num_people} people
                                Extra clues from traveler: {personal_note.strip() or "None"}

                                Resolve the exact City, State/Region, Country first, then run 3 searches
                                using that full location name and return a clean factual summary.
                                """
                            )
                            research_out: RunOutput = researcher.run(research_prompt, stream=False)
                        research_err = get_run_error(research_out)
                        if research_err:
                            show_friendly_api_error(research_err)
                            st.stop()
                        research_text = str(research_out.content or "").strip()
                        trip_cache.set_research(dest_key, research_text)
                        fetch_serpapi_quota.clear()

                    with st.spinner("Reading between the lines and building your plan..."):
                        planner_prompt = dedent(
                            f"""\
                            Destination input: {clean_dest}
                            Duration: {num_days} days
                            Group Size: {num_people} {"person (solo)" if num_people == 1 else "friends/travelers"}
                            Real Motive: {motive}
                            Pace: {pace}
                            Budget Tier: {budget}
                            Personal Note: {personal_note.strip() or "None"}

                            Verified Research Notes:
                            {(research_text or "")[:MAX_RESEARCH_CONTEXT_CHARS]}

                            Build the itinerary, per-person rough split, Honest Catch, and your 1 smart follow-up question now.
                            """
                        )
                        plan_out: RunOutput = planner.run(planner_prompt, stream=False)

                    plan_err = get_run_error(plan_out)
                    if plan_err:
                        show_friendly_api_error(plan_err)
                    else:
                        itinerary_text, ai_question, ai_options = extract_ai_followup(
                            str(plan_out.content or "")
                        )
                        final_options = ai_options if ai_options else DEFAULT_FOLLOWUP_OPTIONS

                        trip_cache.set_plan(
                            plan_key,
                            {
                                "itinerary": itinerary_text,
                                "ai_question": ai_question,
                                "ai_options": final_options,
                            },
                        )

                        badge = (
                            "♻️ Reused cached destination research (0 web searches used)"
                            if not needs_research
                            else ""
                        )
                        st.session_state.saved_trips[trip_id] = {
                            "id": trip_id,
                            "label": f"{clean_dest} ({num_days}d · {num_people}p)",
                            "destination": clean_dest,
                            "num_days": int(num_days),
                            "num_people": int(num_people),
                            "motive": motive,
                            "pace": pace,
                            "budget": budget,
                            "note": personal_note.strip(),
                            "research_summary": (research_text or "")[:MAX_RESEARCH_CONTEXT_CHARS],
                            "itinerary": itinerary_text,
                            "ai_question": ai_question,
                            "ai_options": final_options,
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


# --- Active Trip Display + Flipped Follow-Up Concierge (Inline, 0 Web Searches) ---
active_trip = (
    st.session_state.saved_trips.get(st.session_state.active_trip_id)
    if st.session_state.active_trip_id
    else None
)

if active_trip:
    st.divider()

    header_col, dl_col = st.columns([3, 1.3])
    with header_col:
        people_label = (
            "Solo" if active_trip["num_people"] == 1 else f"{active_trip['num_people']} friends"
        )
        st.subheader(f"{active_trip['destination']} · {active_trip['num_days']} Days ({people_label})")
        meta_line = f"{active_trip['motive']} · {active_trip['pace']} pace · {active_trip['budget']}"
        if active_trip.get("cache_badge"):
            meta_line += f"  \n{active_trip['cache_badge']}"
        st.caption(meta_line)
    with dl_col:
        ics_bytes = generate_ics_content(
            active_trip["itinerary"],
            destination=active_trip["destination"],
        )
        safe_filename = (
            re.sub(r"[^a-z0-9]+", "_", normalize_text(active_trip["destination"])).strip("_")
            or "travel"
        )
        st.download_button(
            label="📅 Download .ics",
            data=ics_bytes,
            file_name=f"{safe_filename}_itinerary.ics",
            mime="text/calendar",
            use_container_width=True,
        )

    st.markdown(active_trip["itinerary"])

    # --- Flipped Follow-Up Concierge (Inline — never overlaps top form) ---
    st.divider()
    st.markdown("#### 💬 Quick Follow-Up")
    st.caption("0 web searches used · Updates the plan, budget split, and `.ics` calendar in place.")

    # Show the AI's 1 smart question + clickable answers
    ai_q = active_trip.get("ai_question", "")
    ai_opts = active_trip.get("ai_options") or DEFAULT_FOLLOWUP_OPTIONS

    if ai_q:
        st.info(f"**One quick read before we lock this in:** {ai_q}")

    opt_cols = st.columns(len(ai_opts))
    selected_option: Optional[str] = None
    for idx, opt_label in enumerate(ai_opts):
        with opt_cols[idx]:
            if st.button(opt_label, key=f"ai_opt_{active_trip['id']}_{idx}", use_container_width=True):
                selected_option = opt_label

    # Conversation history for this trip
    for msg in active_trip["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Inline follow-up input (stays cleanly inside this section)
    with st.form(key=f"followup_form_{active_trip['id']}", clear_on_submit=True):
        in_col, btn_col = st.columns([4.5, 1])
        with in_col:
            typed_prompt = st.text_input(
                "Ask a follow-up",
                placeholder="Swap a spot, change group size/budget split, or ask timing...",
                label_visibility="collapsed",
            )
        with btn_col:
            send_clicked = st.form_submit_button("Send", use_container_width=True)

    if selected_option:
        if ai_q:
            prompt_to_send = (
                f"In response to your question ('{ai_q}'), my answer is: {selected_option}. "
                "Update the itinerary and per-person budget split accordingly."
            )
        else:
            prompt_to_send = selected_option
        run_followup(
            active_trip=active_trip,
            followup_prompt=prompt_to_send,
            display_user_msg=selected_option,
            cohere_api_key=cohere_api_key,
            serp_api_key=serp_api_key,
            using_own_keys=using_own_keys,
            cohere_tracker=cohere_tracker,
        )
    elif send_clicked and typed_prompt.strip():
        clean_followup = typed_prompt.strip()
        run_followup(
            active_trip=active_trip,
            followup_prompt=clean_followup,
            display_user_msg=clean_followup,
            cohere_api_key=cohere_api_key,
            serp_api_key=serp_api_key,
            using_own_keys=using_own_keys,
            cohere_tracker=cohere_tracker,
        )