from datetime import datetime, timedelta
import re
from typing import Optional

from icalendar import Calendar, Event


def generate_ics_content(
    plan_text: str,
    destination: str = "Travel",
    start_date: Optional[datetime] = None,
) -> bytes:
    """Create an all-day iCalendar event for each itinerary day."""
    calendar = Calendar()
    calendar.add("prodid", "-//AI Travel Planner//github.com//")
    calendar.add("version", "2.0")
    start_date = start_date or datetime.today()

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
        calendar.add_component(event)
    else:
        for day_num, day_content in days:
            event_date = start_date + timedelta(days=int(day_num) - 1)
            event = Event()
            event.add("summary", f"{destination} — Day {day_num}")
            event.add("description", day_content.strip())
            event.add("dtstart", event_date.date())
            event.add("dtend", event_date.date())
            event.add("dtstamp", datetime.now())
            calendar.add_component(event)

    return calendar.to_ical()
