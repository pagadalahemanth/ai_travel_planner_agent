import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

import pandas as pd
import streamlit as st

from planner_core.config import HEAVY_DRIVE_KM_THRESHOLD, HEAVY_DRIVE_MIN_THRESHOLD


USER_AGENT = "AI-Travel-Planner/1.0"
MAX_ANCHOR_RADIUS_KM = 180.0
MAX_GEOCODE_STOPS = 15
NOMINATIM_MIN_INTERVAL_SEC = 1.0

DAY_PALETTE = [
    {"rgb": [37, 99, 235], "hex": "#2563EB", "dot": "🔵"},
    {"rgb": [234, 88, 12], "hex": "#EA580C", "dot": "🟠"},
    {"rgb": [16, 185, 129], "hex": "#10B981", "dot": "🟢"},
    {"rgb": [147, 51, 234], "hex": "#9333EA", "dot": "🟣"},
    {"rgb": [225, 29, 72], "hex": "#E11D48", "dot": "🔴"},
]

_NOMINATIM_LOCK = threading.Lock()
_LAST_NOMINATIM_REQUEST = 0.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers."""
    radius_km = 6371.0
    lat1_rad, lat2_rad = math.radians(lat1), math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * radius_km * math.asin(math.sqrt(value))


def format_duration(minutes: int) -> str:
    hours, remainder = divmod(max(0, int(minutes)), 60)
    if hours and remainder:
        return f"{hours}h {remainder}m"
    if hours:
        return f"{hours}h"
    return f"{remainder}m"


def build_google_maps_route_url(stops: list[str], region_hint: str) -> str:
    """Build a Google Maps driving route for the ordered stops."""
    if not stops:
        return ""

    region_parts = [part.strip() for part in region_hint.split(",") if part.strip()]
    region_suffix = ", ".join(region_parts[-2:]) if len(region_parts) >= 2 else region_hint

    def qualify(name: str) -> str:
        if not region_parts or region_parts[0].lower() in name.lower():
            return name
        return f"{name}, {region_suffix}"

    qualified = [qualify(stop) for stop in stops[:10]]
    if len(qualified) == 1:
        return "https://www.google.com/maps/search/?" + urllib.parse.urlencode(
            {"api": "1", "query": qualified[0]}
        )

    params = {
        "api": "1",
        "origin": qualified[0],
        "destination": qualified[-1],
        "travelmode": "driving",
    }
    if len(qualified) > 2:
        params["waypoints"] = "|".join(qualified[1:-1])
    return "https://www.google.com/maps/dir/?" + urllib.parse.urlencode(params)


@st.cache_data(ttl=60 * 60 * 24 * 7, show_spinner=False)
def _nominatim_lookup(query: str) -> Optional[tuple[float, float]]:
    """Geocode with public Nominatim, with cached results and a one-request/second limit."""
    global _LAST_NOMINATIM_REQUEST

    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1}
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with _NOMINATIM_LOCK:
        wait_seconds = NOMINATIM_MIN_INTERVAL_SEC - (time.monotonic() - _LAST_NOMINATIM_REQUEST)
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        _LAST_NOMINATIM_REQUEST = time.monotonic()
        with urllib.request.urlopen(request, timeout=8) as response:
            results = json.loads(response.read().decode("utf-8"))
    if not results:
        return None
    return float(results[0]["lat"]), float(results[0]["lon"])


def _geocode_stop(
    stop_name: str,
    resolved_location: str,
    anchor: Optional[tuple[float, float]],
) -> tuple[Optional[tuple[float, float]], Optional[str]]:
    location_parts = [part.strip() for part in resolved_location.split(",") if part.strip()]
    state_country = ", ".join(location_parts[-2:]) if len(location_parts) >= 2 else resolved_location
    country = location_parts[-1] if location_parts else ""

    if "," in stop_name:
        candidates = [f"{stop_name}, {state_country}"] if state_country else [stop_name]
        if country and country != state_country:
            candidates.append(f"{stop_name}, {country}")
    else:
        candidates = [f"{stop_name}, {resolved_location}"] if resolved_location else [stop_name]
        if state_country and state_country != resolved_location:
            candidates.append(f"{stop_name}, {state_country}")

    last_error = None
    for query in candidates:
        try:
            coords = _nominatim_lookup(query)
        except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
            last_error = str(exc)
            continue
        if coords and (
            anchor is None
            or haversine_km(anchor[0], anchor[1], coords[0], coords[1]) <= MAX_ANCHOR_RADIUS_KM
        ):
            return coords, None
    return None, last_error


@st.cache_data(ttl=60 * 60 * 24 * 7, show_spinner=False)
def _osrm_driving_metrics(
    coord_tuple: tuple[tuple[float, float], ...],
) -> tuple[float, int, list[list[float]]]:
    """Get road distance, duration, and routed GeoJSON coordinates from public OSRM."""
    if len(coord_tuple) < 2:
        raise ValueError("OSRM requires at least two route coordinates.")
    coord_string = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in coord_tuple)
    url = f"https://router.project-osrm.org/route/v1/driving/{coord_string}?overview=full&geometries=geojson&steps=false"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))
    routes = data.get("routes", [])
    if data.get("code") != "Ok" or not routes:
        raise ValueError(f"OSRM did not return a route ({data.get('code', 'unknown error')}).")
    route = routes[0]
    geometry = route.get("geometry", {}).get("coordinates", [])
    if not geometry:
        raise ValueError("OSRM returned a route without geometry.")
    return (
        round(float(route["distance"]) / 1000, 1),
        max(1, int(round(float(route["duration"]) / 60))),
        [[float(lon), float(lat)] for lon, lat in geometry],
    )


def _fallback_driving_metrics(coords: list[tuple[float, float]]) -> tuple[float, int]:
    straight_distance = sum(
        haversine_km(*coords[index], *coords[index + 1])
        for index in range(len(coords) - 1)
    )
    estimated_road_km = round(straight_distance * 1.3, 1)
    estimated_minutes = max(5, int(round(estimated_road_km / 40 * 60)))
    return estimated_road_km, estimated_minutes


def build_trip_route_data(route_stops_payload: Optional[dict], fallback_destination: str) -> dict:
    """Geocode ordered itinerary stops and estimate or route each day's drive."""
    if not route_stops_payload or not route_stops_payload.get("days"):
        return {
            "resolved_location": fallback_destination,
            "days": [],
            "mapped_points": [],
            "notices": ["The itinerary did not include usable route-stop data."],
        }

    resolved_location = str(
        route_stops_payload.get("resolved_location") or fallback_destination
    ).strip()
    notices: list[str] = []
    try:
        anchor = _nominatim_lookup(resolved_location)
    except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
        anchor = None
        notices.append(f"OpenStreetMap geocoding is temporarily unavailable: {exc}")

    days_out: list[dict] = []
    mapped_points: list[dict] = []
    geocoded_stops = 0

    for index, day_entry in enumerate(route_stops_payload.get("days", []), start=1):
        day_num = int(day_entry.get("day", index))
        raw_stops = [
            str(stop).strip()
            for stop in day_entry.get("stops", [])
            if isinstance(stop, str) and stop.strip()
        ]
        if not raw_stops:
            continue

        palette = DAY_PALETTE[(day_num - 1) % len(DAY_PALETTE)]
        maps_url = build_google_maps_route_url(raw_stops, resolved_location)
        day_coords: list[tuple[float, float]] = []
        stop_records = []

        for order, stop_name in enumerate(raw_stops, start=1):
            coords = None
            if geocoded_stops < MAX_GEOCODE_STOPS:
                coords, geocode_error = _geocode_stop(stop_name, resolved_location, anchor)
                geocoded_stops += 1
                if geocode_error:
                    notices.append(f"Could not geocode '{stop_name}': {geocode_error}")
            stop_record = {
                "day": day_num,
                "order": order,
                "name": stop_name,
                "lat": coords[0] if coords else None,
                "lon": coords[1] if coords else None,
                "color": palette["rgb"],
                "hex": palette["hex"],
            }
            stop_records.append(stop_record)
            if coords:
                day_coords.append(coords)
                mapped_points.append(stop_record)

        distance_km: Optional[float] = None
        duration_min: Optional[int] = None
        is_estimated = False
        path: list[list[float]] = []
        if len(day_coords) == len(raw_stops) and len(day_coords) >= 2:
            try:
                distance_km, duration_min, path = _osrm_driving_metrics(tuple(day_coords))
            except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
                distance_km, duration_min = _fallback_driving_metrics(day_coords)
                is_estimated = True
                notices.append(
                    f"OSRM route unavailable for Day {day_num}; showing a rough estimate instead ({exc})."
                )

        warning = None
        if distance_km is not None and duration_min is not None:
            if distance_km >= HEAVY_DRIVE_KM_THRESHOLD or duration_min >= HEAVY_DRIVE_MIN_THRESHOLD:
                warning = (
                    f"Heavy driving day (~{distance_km:.0f} km · {format_duration(duration_min)} on road) — "
                    "consider dropping a far stop."
                )

        days_out.append(
            {
                "day": day_num,
                "dot": palette["dot"],
                "rgb": palette["rgb"],
                "hex": palette["hex"],
                "stops": stop_records,
                "path": path,
                "mapped_count": len(day_coords),
                "total_count": len(raw_stops),
                "distance_km": distance_km,
                "duration_min": duration_min,
                "is_estimated": is_estimated,
                "warning": warning,
                "maps_url": maps_url,
            }
        )

    if geocoded_stops >= MAX_GEOCODE_STOPS:
        notices.append(
            f"Map pins are limited to the first {MAX_GEOCODE_STOPS} stops to respect free geocoding service limits."
        )
    return {
        "resolved_location": resolved_location,
        "days": days_out,
        "mapped_points": mapped_points,
        "notices": list(dict.fromkeys(notices)),
    }


def render_route_section(route_data: Optional[dict]) -> None:
    if not route_data:
        st.caption("Road routes are unavailable because no valid route stops were returned.")
        return
    if not route_data.get("days"):
        st.caption("Road routes are unavailable because no valid route stops were returned.")
        for notice in route_data.get("notices", []):
            st.caption(notice)
        return

    st.markdown("#### 🗺️ Route Check & 1-Click Navigation")
    for day in route_data["days"]:
        info_col, button_col = st.columns([3.2, 1.4])
        with info_col:
            stop_chain = " → ".join(stop["name"] for stop in day["stops"])
            if day["distance_km"] is not None and day["duration_min"] is not None:
                prefix = "~" if day["is_estimated"] else ""
                metrics = (
                    f"**{prefix}{day['distance_km']:.0f} km** · "
                    f"**{prefix}{format_duration(day['duration_min'])} driving** "
                    f"({day['mapped_count']}/{day['total_count']} stops pinned)"
                )
            else:
                metrics = f"Driving distance unavailable ({day['mapped_count']}/{day['total_count']} stops pinned)"
            st.markdown(
                f"{day['dot']} **Day {day['day']}** — {metrics}  \n{stop_chain}"
            )
            if day["total_count"] > 10:
                st.caption("The Google Maps link includes only the first 10 stops.")
            if day["warning"]:
                st.warning(day["warning"], icon="⚠️")
        with button_col:
            if day["maps_url"]:
                st.link_button(
                    f"🗺️ Day {day['day']} in Maps",
                    url=day["maps_url"],
                    use_container_width=True,
                )

    for notice in route_data.get("notices", []):
        st.caption(notice)

    points = route_data.get("mapped_points", [])
    if not points:
        st.info("Map pins are unavailable for these stop names. Google Maps route links may still work.")
        return

    points_frame = pd.DataFrame(points)
    average_lat = float(points_frame["lat"].mean())
    average_lon = float(points_frame["lon"].mean())
    spread = max(
        float(points_frame["lat"].max() - points_frame["lat"].min()),
        float(points_frame["lon"].max() - points_frame["lon"].min()),
    )
    zoom = 8.2 if spread > 1 else 9.5 if spread > 0.4 else 11 if spread > 0.12 else 12.5

    try:
        import pydeck as pdk
    except ImportError as exc:
        st.warning(f"Interactive map unavailable ({exc}); showing stop pins instead.")
        st.map(points_frame, latitude="lat", longitude="lon", color="hex")
        return

    path_rows = [
        {"day": day["day"], "path": day["path"], "color": day["rgb"]}
        for day in route_data["days"]
        if len(day["path"]) >= 2
    ]
    layers = []
    if path_rows:
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=path_rows,
                get_path="path",
                get_color="color",
                width_scale=20,
                width_min_pixels=3,
                opacity=0.8,
            )
        )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=points_frame,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius=450,
            radius_min_pixels=7,
            radius_max_pixels=14,
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255],
            line_width_min_pixels=2,
        )
    )
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=average_lat,
            longitude=average_lon,
            zoom=zoom,
            pitch=0,
        ),
        tooltip={"text": "Day {day} · Stop {order}\n{name}"},
    )
    st.pydeck_chart(deck, use_container_width=True)
