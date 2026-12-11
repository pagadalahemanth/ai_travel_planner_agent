from textwrap import dedent
import json
import re
from typing import Optional

from agno.agent import Agent
from agno.models.cohere import Cohere
from agno.run.agent import RunOutput
from agno.tools.serpapi import SerpApiTools
import streamlit as st

from planner_core.config import DEFAULT_FOLLOWUP_OPTIONS


def build_agents(cohere_api_key: str, serp_api_key: str) -> tuple[Agent, Agent, Agent]:
    model = Cohere(id="command-a-03-2025", api_key=cohere_api_key)
    researcher = Agent(
        name="Researcher",
        role="Disambiguates and researches the requested travel destination.",
        model=model,
        description=dedent(
            """\
            Resolve one exact real-world City, State/Region, Country from the destination
            and traveler clues before searching.
            """
        ),
        instructions=[
            "Resolve the exact real-world City, State/Region, Country; never search an ambiguous name alone.",
            "Make at most 3 total search_google calls, each including the resolved location: sights/areas, local food, and stays/prices.",
            "Discard results for other cities or countries.",
            "Return `Resolved Location: <City, State/Region, Country>` followed by a concise factual brief of real places, food, stays, and typical local costs.",
        ],
        tools=[SerpApiTools(api_key=serp_api_key)],
        add_datetime_to_context=True,
    )
    planner = Agent(
        name="Planner",
        role="Creates realistic group-aware itineraries with cost splits and route stops.",
        model=model,
        description=dedent(
            """\
            Create practical itineraries grounded in the provided research, with local
            geography, reasonable scheduling, and a per-person cost estimate.
            """
        ),
        instructions=[
            "Use only researched places in or within practical day-trip distance of the resolved location.",
            "Begin with a compact **The Cold Read:** of at most 2 bullets.",
            "Format each day as `### Day N: <Area Theme>` and cluster stops by practical geography.",
            "Respect fixed commitments and put each activity in the correct time slot.",
            "End every day with a **Plan B (Rain / Crowds / Low Energy):** swap.",
            "After the days, include `### Stay & Rough Split`, a per-person budget estimate, and a blunt **Honest Catch:**.",
            "After the itinerary, include one `<ROUTE_STOPS>` JSON block shaped as {\"resolved_location\":\"City, State/Region, Country\",\"days\":[{\"day\":1,\"stops\":[\"Exact place name\",\"Next place\"]}]}. List only actual itinerary destinations in visit order; do not include invented coordinates.",
            "At the very end include one `<FOLLOWUP_QUESTION>` and three short `<FOLLOWUP_OPTIONS>`.",
        ],
        add_datetime_to_context=True,
    )
    concierge = Agent(
        name="Concierge",
        role="Answers follow-ups and updates plans using existing research, without web searches.",
        model=model,
        description="A practical travel planner continuing the current trip conversation.",
        instructions=[
            "Keep direct answers concise. If the traveler only asks a question, answer it without rewriting the itinerary.",
            "When the traveler requests a plan change, first give two short bullets stating what changed. Then provide the full revised itinerary inside `<UPDATED_ITINERARY>...</UPDATED_ITINERARY>`.",
            "For a revised itinerary, include a complete `<ROUTE_STOPS>` JSON block after the itinerary, using the same schema as the Planner and matching all revised daily stops in visit order.",
            "Keep route places within the researched destination. Never invent coordinates.",
            "Optionally provide one new follow-up question with three short options.",
        ],
        add_datetime_to_context=True,
    )
    return researcher, planner, concierge


def get_run_error(run_output: Optional[RunOutput]) -> Optional[str]:
    if run_output is None:
        return "Agent returned no output."
    status = str(getattr(run_output, "status", "")).lower()
    content = str(getattr(run_output, "content", "") or "")
    if "error" in status:
        return content or "Agent run failed."
    lowered = content.lower()
    if any(marker in lowered for marker in ("status_code: 401", "incorrect api key", "status_code: 429", "too many requests")):
        return content
    return None


def show_friendly_api_error(error_text: str) -> None:
    lowered = error_text.lower()
    if "401" in lowered or "incorrect api key" in lowered or "invalid api token" in lowered:
        st.error("Invalid Cohere API key (401). Check your secrets or enter a valid key in the sidebar.")
    elif "429" in lowered or "rate limit" in lowered or "too many requests" in lowered:
        st.error("API rate limit reached. Wait before retrying, or enter your own keys in the sidebar.")
    else:
        st.error(f"Something went wrong: {error_text}")


def extract_ai_followup(text: str) -> tuple[str, str, list[str]]:
    question_match = re.search(
        r"<FOLLOWUP_QUESTION>(.*?)</FOLLOWUP_QUESTION>", text, flags=re.DOTALL | re.IGNORECASE
    )
    options_match = re.search(
        r"<FOLLOWUP_OPTIONS>(.*?)</FOLLOWUP_OPTIONS>", text, flags=re.DOTALL | re.IGNORECASE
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

    options: list[str] = []
    if options_match:
        for line in options_match.group(1).splitlines():
            option = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
            if option:
                options.append(option)
    return clean_text, question_match.group(1).strip() if question_match else "", options[:3]


def _extract_route_stops(text: str) -> tuple[str, Optional[dict]]:
    match = re.search(r"<ROUTE_STOPS>(.*?)</ROUTE_STOPS>", text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(
        r"<ROUTE_STOPS>.*?</ROUTE_STOPS>", "", text, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    if not match:
        return clean_text, None

    try:
        payload = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return clean_text, None
    if not isinstance(payload, dict) or not isinstance(payload.get("days"), list):
        return clean_text, None

    days = []
    for index, day in enumerate(payload["days"], start=1):
        if not isinstance(day, dict) or not isinstance(day.get("stops"), list):
            continue
        stops = [stop.strip() for stop in day["stops"] if isinstance(stop, str) and stop.strip()]
        if stops:
            try:
                day_num = int(day.get("day", index))
            except (TypeError, ValueError):
                day_num = index
            if day_num > 0:
                days.append({"day": day_num, "stops": stops})
    resolved_location = payload.get("resolved_location")
    if not days or not isinstance(resolved_location, str) or not resolved_location.strip():
        return clean_text, None
    return clean_text, {"resolved_location": resolved_location.strip(), "days": days}


def parse_planner_output(text: str) -> tuple[str, Optional[dict], str, list[str]]:
    clean_text, question, options = extract_ai_followup(text)
    clean_text, route_stops = _extract_route_stops(clean_text)
    return clean_text, route_stops, question, options


def parse_concierge_reply(
    raw_reply: str,
) -> tuple[str, Optional[str], Optional[dict], str, list[str]]:
    without_followup, next_question, next_options = extract_ai_followup(raw_reply)
    without_routes, updated_routes = _extract_route_stops(without_followup)
    match = re.search(
        r"<UPDATED_ITINERARY>(.*?)</UPDATED_ITINERARY>",
        without_routes,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return without_routes.strip(), None, None, next_question, next_options

    updated_plan = match.group(1).strip()
    chat_note = (without_routes[: match.start()] + without_routes[match.end() :]).strip()
    chat_note = re.sub(r":\s*$", ".", chat_note)
    if not chat_note:
        chat_note = "Updated your itinerary."
    chat_note += "\n\n✅ **Your itinerary, route check, and calendar are updated above.**"
    return chat_note, updated_plan, updated_routes, next_question, next_options
