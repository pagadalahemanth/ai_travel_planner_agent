import json
import re
from textwrap import dedent
from typing import Optional

import streamlit as st
from agno.run.agent import RunOutput

from planner_core.agents import (
    build_agents,
    get_run_error,
    parse_concierge_reply,
    parse_planner_output,
    show_friendly_api_error,
)
from planner_core.calendar_export import generate_ics_content
from planner_core.config import (
    BUDGET_OPTIONS,
    DEFAULT_FOLLOWUP_OPTIONS,
    ESTIMATED_PLANNER_CALLS,
    ESTIMATED_RESEARCH_CALLS,
    ESTIMATED_SEARCHES_PER_TRIP,
    MAX_RESEARCH_CONTEXT_CHARS,
    MOTIVE_OPTIONS,
    PACE_OPTIONS,
    SESSION_MAX_FOLLOWUPS,
    SESSION_MAX_TRIPS,
    get_configured_secret,
    normalize_text,
)
from planner_core.quota import (
    CohereUsageTracker,
    fetch_serpapi_quota,
    get_cohere_tracker,
    get_trip_cache,
)
from planner_core.routing import build_trip_route_data, refresh_trip_routes, render_route_section


def init_session_state() -> None:
    defaults = {
        "saved_trips": {},
        "active_trip_id": None,
        "session_trips_used": 0,
        "session_followups_used": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    for trip in st.session_state.saved_trips.values():
        if not isinstance(trip, dict):
            continue
        trip.setdefault("num_people", 1)
        trip.setdefault("route_data", None)
        trip.setdefault("route_stops", None)
        trip.setdefault("route_warning", None)
        trip.setdefault("messages", [])
        trip.setdefault("ai_question", "")
        trip.setdefault("ai_options", DEFAULT_FOLLOWUP_OPTIONS)


def render_sidebar() -> tuple[str, str, bool, Optional[dict]]:
    shared_cohere = get_configured_secret("COHERE_API_KEY")
    shared_serp = get_configured_secret("SERPAPI_API_KEY")
    has_shared_keys = bool(shared_cohere and shared_serp)
    cohere_tracker = get_cohere_tracker()
    trip_cache = get_trip_cache()

    with st.sidebar:
        st.header("✈️ Trip Console")
        with st.expander("🔑 Use your own API keys (optional)", expanded=not has_shared_keys):
            if has_shared_keys:
                st.caption("Shared demo keys are active. Add your own keys only if you want unlimited trips.")
            else:
                st.caption("No server keys configured. Add your Cohere & SerpAPI keys to begin.")
            user_cohere = st.text_input("Cohere API Key", type="password", key="byok_cohere")
            user_serp = st.text_input("SerpAPI Key", type="password", key="byok_serp")

        using_own_keys = bool(user_cohere.strip() and user_serp.strip())
        cohere_api_key = user_cohere.strip() if using_own_keys else shared_cohere
        serp_api_key = user_serp.strip() if using_own_keys else shared_serp

        if using_own_keys:
            st.success("Using your own keys (no session cap).")
        elif has_shared_keys:
            trips_left = max(0, SESSION_MAX_TRIPS - st.session_state.session_trips_used)
            followups_left = max(0, SESSION_MAX_FOLLOWUPS - st.session_state.session_followups_used)
            st.progress(trips_left / SESSION_MAX_TRIPS)
            st.caption(
                f"**{trips_left}/{SESSION_MAX_TRIPS}** new trips left · "
                f"**{followups_left}/{SESSION_MAX_FOLLOWUPS}** follow-ups left  \n"
                "_Cached trips and follow-ups use no web searches._"
            )

        if len(st.session_state.saved_trips) >= 2:
            st.divider()
            st.subheader("Recent Trips")
            trip_ids = list(st.session_state.saved_trips)
            active_trip_id = st.session_state.active_trip_id
            current_index = trip_ids.index(active_trip_id) if active_trip_id in trip_ids else len(trip_ids) - 1
            selected_id = st.radio(
                "Switch trip",
                options=trip_ids,
                index=current_index,
                format_func=lambda trip_id: st.session_state.saved_trips[trip_id].get("label", trip_id),
                label_visibility="collapsed",
            )
            if selected_id != active_trip_id:
                st.session_state.active_trip_id = selected_id
                st.rerun()

        serp_quota = fetch_serpapi_quota(serp_api_key) if serp_api_key else None
        cohere_status = cohere_tracker.get_status()
        cached_destinations, cached_plans = trip_cache.stats()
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
                        if cohere_status["rpm_reset_sec"]
                        else "ready"
                    )
                    st.caption(
                        f"**AI Model (Cohere Trial)**  \n"
                        f"Per minute: **{cohere_status['rpm_remaining']} / {cohere_status['rpm_limit']}** left ({reset_note})  \n"
                        f"Monthly (app-tracked): **{cohere_status['month_remaining']} / {cohere_status['month_limit']}** left "
                        f"(resets {cohere_status['month_reset_date']})"
                    )
                st.caption(f"**Server Cache:** {cached_destinations} places · {cached_plans} plans")

    return cohere_api_key, serp_api_key, using_own_keys, serp_quota


def make_plan_key(trip: dict) -> tuple:
    return (
        normalize_text(trip["destination"]),
        int(trip["num_days"]),
        int(trip["num_people"]),
        trip["motive"],
        trip["pace"],
        trip["budget"],
        normalize_text(trip.get("note", "")),
    )


def run_followup(
    active_trip: dict,
    followup_prompt: str,
    display_user_msg: str,
    cohere_api_key: str,
    serp_api_key: str,
    using_own_keys: bool,
    cohere_tracker: CohereUsageTracker,
) -> None:
    if not using_own_keys and st.session_state.session_followups_used >= SESSION_MAX_FOLLOWUPS:
        st.warning(
            f"You've reached the {SESSION_MAX_FOLLOWUPS} follow-up limit for this session. "
            "Add your own API keys in the sidebar for more follow-ups."
        )
        return

    allowed, limit_message = (
        (True, "") if using_own_keys else cohere_tracker.can_run(ESTIMATED_PLANNER_CALLS)
    )
    if not allowed:
        st.warning(limit_message)
        return

    _, _, concierge = build_agents(cohere_api_key, serp_api_key)
    recent_messages = active_trip["messages"][-4:]
    history_text = "\n".join(
        f"{message['role'].capitalize()}: {message['content']}" for message in recent_messages
    )
    route_context = json.dumps(active_trip.get("route_stops") or {}, ensure_ascii=False)
    concierge_prompt = dedent(
        f"""\
        Trip Context:
        - Destination: {active_trip['destination']} ({active_trip['num_days']} days, {active_trip['num_people']} people)
        - Motive: {active_trip['motive']} | Pace: {active_trip['pace']} | Budget: {active_trip['budget']}
        - Personal Note: {active_trip.get('note', '') or "None"}

        Current Itinerary:
        {active_trip['itinerary']}

        Current ordered route stops (JSON). Use this as the baseline and return the full revised
        route stop list if you change the itinerary:
        {route_context}

        Cached Research Notes:
        {active_trip.get('research_summary', '')}

        Recent Chat:
        {history_text or "None"}

        User Follow-up:
        {followup_prompt}
        """
    )

    try:
        with st.spinner("Updating your plan and recalculating the route..."):
            reply_output: RunOutput = concierge.run(concierge_prompt, stream=False)
            reply_error = get_run_error(reply_output)
            if reply_error:
                show_friendly_api_error(reply_error)
                return

            chat_note, updated_plan, updated_routes, next_question, next_options = parse_concierge_reply(
                str(reply_output.content or "")
            )
            active_trip["messages"].append({"role": "user", "content": display_user_msg})
            active_trip["messages"].append({"role": "assistant", "content": chat_note})

            if updated_plan:
                active_trip["itinerary"] = updated_plan
                st.session_state.just_updated_toast = True
                route_stops, route_data, routes_refreshed = refresh_trip_routes(
                    updated_routes,
                    active_trip["destination"],
                    active_trip.get("route_stops"),
                    active_trip.get("route_data"),
                )
                active_trip["route_stops"] = route_stops
                active_trip["route_data"] = route_data
                if routes_refreshed:
                    active_trip["route_warning"] = None
                    active_trip["cache_badge"] = (
                        "✏️ Customized via follow-up (map, route & calendar synced)"
                    )
                else:
                    active_trip["route_warning"] = (
                        "The updated plan did not include usable route stops. "
                        "Showing the previous map and links; they may not match the revised itinerary."
                    )
                    active_trip["cache_badge"] = "✏️ Itinerary updated · previous route retained"
                    active_trip["messages"][-1]["content"] += (
                        "\n\n⚠️ Updated route stops were missing or empty. The previous map and "
                        "links are retained, but may not match the revised itinerary."
                    )
                get_trip_cache().set_plan(
                    make_plan_key(active_trip),
                    {
                        "itinerary": active_trip["itinerary"],
                        "route_stops": active_trip["route_stops"],
                        "route_data": active_trip["route_data"],
                        "route_warning": active_trip["route_warning"],
                        "ai_question": next_question,
                        "ai_options": next_options or DEFAULT_FOLLOWUP_OPTIONS,
                    },
                )

            active_trip["ai_question"] = next_question
            active_trip["ai_options"] = next_options or DEFAULT_FOLLOWUP_OPTIONS
            if not using_own_keys:
                st.session_state.session_followups_used += 1
                cohere_tracker.record_calls(ESTIMATED_PLANNER_CALLS)
        st.rerun()
    except Exception as exc:
        show_friendly_api_error(str(exc))


def run_app() -> None:
    st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="centered")
    init_session_state()
    if st.session_state.pop("just_updated_toast", False):
        st.toast("Itinerary, route map, and calendar updated above!", icon="✅")

    cohere_api_key, serp_api_key, using_own_keys, serp_quota = render_sidebar()
    cohere_tracker = get_cohere_tracker()
    trip_cache = get_trip_cache()

    st.title("✈️ AI Travel Planner")
    st.caption("Real road routes, interactive maps, Google Maps links, and group-aware itineraries.")
    if not (cohere_api_key and serp_api_key):
        st.info("Add Cohere and SerpAPI keys in the sidebar or configure Streamlit Secrets to start.")
        st.stop()

    has_active_trip = bool(
        st.session_state.active_trip_id
        and st.session_state.active_trip_id in st.session_state.saved_trips
    )
    form_label = "✏️ Plan a new trip" if has_active_trip else "🗺️ Plan your trip"
    with st.expander(form_label, expanded=not has_active_trip):
        destination = st.text_input("Destination", placeholder="e.g., Hassan, Karnataka or Goa")
        days_col, people_col = st.columns(2)
        with days_col:
            num_days = st.number_input("Days", min_value=1, max_value=30, value=2)
        with people_col:
            num_people = st.number_input("People", min_value=1, max_value=20, value=4)

        motive_col, pace_col, budget_col = st.columns([2, 1, 1])
        with motive_col:
            motive = st.selectbox("The real motive", MOTIVE_OPTIONS, index=0)
        with pace_col:
            pace = st.selectbox("Pace", PACE_OPTIONS, index=1)
        with budget_col:
            budget = st.selectbox("Budget", BUDGET_OPTIONS, index=1)
        personal_note = st.text_input(
            "Anything I should notice? (optional)",
            placeholder="e.g., cricket match on Day 1 till 12, self-drive car, vegetarian friends...",
        )
        plan_clicked = st.button("Plan My Trip", type="primary", use_container_width=True)

    if plan_clicked:
        clean_destination = destination.strip()
        if not clean_destination:
            st.warning("Enter a destination first.")
        else:
            destination_key = normalize_text(clean_destination)
            note_key = normalize_text(personal_note)
            plan_key = (
                destination_key,
                int(num_days),
                int(num_people),
                motive,
                pace,
                budget,
                note_key,
            )
            trip_id = "|".join(
                (
                    destination_key,
                    str(int(num_days)),
                    str(int(num_people)),
                    motive,
                    pace,
                    budget,
                    note_key,
                )
            )
            cached_plan = trip_cache.get_plan(plan_key)
            cached_research = trip_cache.get_research(destination_key)

            if cached_plan:
                if trip_id not in st.session_state.saved_trips:
                    st.session_state.saved_trips[trip_id] = {
                        "id": trip_id,
                        "label": f"{clean_destination} ({num_days}d · {num_people}p)",
                        "destination": clean_destination,
                        "num_days": int(num_days),
                        "num_people": int(num_people),
                        "motive": motive,
                        "pace": pace,
                        "budget": budget,
                        "note": personal_note.strip(),
                        "research_summary": (cached_research or "")[:MAX_RESEARCH_CONTEXT_CHARS],
                        "itinerary": cached_plan["itinerary"],
                        "route_stops": cached_plan.get("route_stops"),
                        "route_data": cached_plan.get("route_data"),
                        "route_warning": cached_plan.get("route_warning"),
                        "ai_question": cached_plan.get("ai_question", ""),
                        "ai_options": cached_plan.get("ai_options", DEFAULT_FOLLOWUP_OPTIONS),
                        "messages": [],
                        "cache_badge": "⚡ Instant plan loaded from cache (0 searches · 0 AI calls used)",
                    }
                st.session_state.active_trip_id = trip_id
                st.rerun()

            needs_research = cached_research is None
            estimated_calls = (
                ESTIMATED_RESEARCH_CALLS + ESTIMATED_PLANNER_CALLS
                if needs_research
                else ESTIMATED_PLANNER_CALLS
            )
            if not using_own_keys and st.session_state.session_trips_used >= SESSION_MAX_TRIPS:
                st.error(
                    f"You've used all {SESSION_MAX_TRIPS} new trips for this session. "
                    "Refine your current plan or add your own keys in the sidebar."
                )
            elif needs_research and serp_quota and "error" not in serp_quota and int(
                serp_quota.get("total_searches_left", serp_quota.get("plan_searches_left", 0))
            ) < ESTIMATED_SEARCHES_PER_TRIP:
                renewal_date = serp_quota.get("plan_renewal_date", "the next billing cycle")
                st.error(
                    f"SerpAPI monthly search quota is exhausted (resets on {renewal_date}). "
                    "Add your own SerpAPI key to research new places."
                )
            else:
                allowed, limit_message = (
                    (True, "") if using_own_keys else cohere_tracker.can_run(estimated_calls)
                )
                if not allowed:
                    st.warning(limit_message)
                else:
                    try:
                        researcher, planner, _ = build_agents(cohere_api_key, serp_api_key)
                        research_text = cached_research
                        if needs_research:
                            with st.spinner(f"Researching {clean_destination}..."):
                                research_prompt = dedent(
                                    f"""\
                                    Destination input: {clean_destination}
                                    Group size: {num_people} people
                                    Traveler clues: {personal_note.strip() or "None"}

                                    Resolve the exact City, State/Region, Country, then use at most
                                    three searches for real sights, food, and stays in that location.
                                    """
                                )
                                research_output: RunOutput = researcher.run(
                                    research_prompt, stream=False
                                )
                            research_error = get_run_error(research_output)
                            if research_error:
                                show_friendly_api_error(research_error)
                                st.stop()
                            research_text = str(research_output.content or "").strip()
                            trip_cache.set_research(destination_key, research_text)
                            fetch_serpapi_quota.clear()

                        with st.spinner("Building your itinerary..."):
                            planner_prompt = dedent(
                                f"""\
                                Destination: {clean_destination}
                                Duration: {num_days} days
                                Group size: {num_people}
                                Motive: {motive}
                                Pace: {pace}
                                Budget: {budget}
                                Traveler note: {personal_note.strip() or "None"}

                                Verified research:
                                {(research_text or "")[:MAX_RESEARCH_CONTEXT_CHARS]}

                                Build a practical itinerary, per-person budget split, Honest Catch,
                                ordered <ROUTE_STOPS> JSON, and one smart follow-up question.
                                """
                            )
                            plan_output: RunOutput = planner.run(planner_prompt, stream=False)
                        plan_error = get_run_error(plan_output)
                        if plan_error:
                            show_friendly_api_error(plan_error)
                            st.stop()

                        itinerary, route_stops, ai_question, ai_options = parse_planner_output(
                            str(plan_output.content or "")
                        )
                        with st.spinner("Mapping stops and checking road routes..."):
                            route_data = build_trip_route_data(route_stops, clean_destination)
                        final_options = ai_options or DEFAULT_FOLLOWUP_OPTIONS
                        cache_payload = {
                            "itinerary": itinerary,
                            "route_stops": route_stops,
                            "route_data": route_data,
                            "route_warning": None,
                            "ai_question": ai_question,
                            "ai_options": final_options,
                        }
                        trip_cache.set_plan(plan_key, cache_payload)
                        st.session_state.saved_trips[trip_id] = {
                            "id": trip_id,
                            "label": f"{clean_destination} ({num_days}d · {num_people}p)",
                            "destination": clean_destination,
                            "num_days": int(num_days),
                            "num_people": int(num_people),
                            "motive": motive,
                            "pace": pace,
                            "budget": budget,
                            "note": personal_note.strip(),
                            "research_summary": (research_text or "")[:MAX_RESEARCH_CONTEXT_CHARS],
                            "itinerary": itinerary,
                            "route_stops": route_stops,
                            "route_data": route_data,
                            "route_warning": None,
                            "ai_question": ai_question,
                            "ai_options": final_options,
                            "messages": [],
                            "cache_badge": (
                                "♻️ Reused cached destination research (0 web searches used)"
                                if not needs_research
                                else ""
                            ),
                        }
                        st.session_state.active_trip_id = trip_id
                        if not using_own_keys:
                            st.session_state.session_trips_used += 1
                            cohere_tracker.record_calls(estimated_calls)
                        st.rerun()
                    except Exception as exc:
                        show_friendly_api_error(str(exc))

    active_trip = st.session_state.saved_trips.get(st.session_state.active_trip_id)
    if active_trip:
        header_col, download_col = st.columns([3, 1.3])
        with header_col:
            people_label = "Solo" if active_trip["num_people"] == 1 else f"{active_trip['num_people']} people"
            st.subheader(
                f"{active_trip['destination']} · {active_trip['num_days']} Days ({people_label})"
            )
            meta_line = (
                f"{active_trip['motive']} · {active_trip['pace']} pace · {active_trip['budget']}"
            )
            if active_trip.get("cache_badge"):
                meta_line += f"  \n{active_trip['cache_badge']}"
            st.caption(meta_line)
        with download_col:
            calendar_data = generate_ics_content(
                active_trip["itinerary"], destination=active_trip["destination"]
            )
            safe_name = (
                re.sub(
                    r"[^a-z0-9]+",
                    "_",
                    normalize_text(active_trip["destination"]),
                ).strip("_")
                or "travel"
            )
            st.download_button(
                label="📅 Download .ics",
                data=calendar_data,
                file_name=f"{safe_name}_itinerary.ics",
                mime="text/calendar",
                use_container_width=True,
            )

        render_route_section(active_trip.get("route_data"))
        if active_trip.get("route_warning"):
            st.warning(active_trip["route_warning"])
        st.divider()
        st.markdown(active_trip["itinerary"])
        st.divider()
        st.markdown("#### 💬 Quick Follow-Up")
        st.caption("Follow-ups use cached research and no new web searches.")
        ai_question = active_trip.get("ai_question", "")
        ai_options = active_trip.get("ai_options") or DEFAULT_FOLLOWUP_OPTIONS
        if ai_question:
            st.info(f"**One quick question:** {ai_question}")

        option_columns = st.columns(len(ai_options))
        selected_option = None
        for index, option in enumerate(ai_options):
            with option_columns[index]:
                if st.button(
                    option,
                    key=f"ai_opt_{active_trip['id']}_{index}",
                    use_container_width=True,
                ):
                    selected_option = option

        for message in active_trip["messages"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        with st.form(key=f"followup_form_{active_trip['id']}", clear_on_submit=True):
            input_col, button_col = st.columns([4.5, 1])
            with input_col:
                typed_prompt = st.text_input(
                    "Ask a follow-up",
                    placeholder="Drop a far stop, adjust the budget split, or ask about timing...",
                    label_visibility="collapsed",
                )
            with button_col:
                send_clicked = st.form_submit_button("Send", use_container_width=True)

        if selected_option:
            prompt = (
                f"In response to your question ('{ai_question}'), my answer is: {selected_option}. "
                "If changing the plan, update the itinerary and its complete <ROUTE_STOPS> JSON."
                if ai_question
                else selected_option
            )
            run_followup(
                active_trip,
                prompt,
                selected_option,
                cohere_api_key,
                serp_api_key,
                using_own_keys,
                cohere_tracker,
            )
        elif send_clicked and typed_prompt.strip():
            clean_prompt = typed_prompt.strip()
            run_followup(
                active_trip,
                clean_prompt,
                clean_prompt,
                cohere_api_key,
                serp_api_key,
                using_own_keys,
                cohere_tracker,
            )


run_app()
