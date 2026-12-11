import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from planner_core.agents import parse_concierge_reply, parse_planner_output
from planner_core.routing import build_google_maps_route_url, build_trip_route_data


class PlannerOutputTests(unittest.TestCase):
    def test_planner_output_extracts_route_stops_and_follow_up(self) -> None:
        raw = """\
### Day 1: Hassan
Visit Chennakeshava Temple, then Belur Lake.
<ROUTE_STOPS>{"resolved_location":"Hassan, Karnataka, India","days":[{"day":1,"stops":["Chennakeshava Temple","Belur Lake"]}]}</ROUTE_STOPS>
<FOLLOWUP_QUESTION>Prefer an early start?</FOLLOWUP_QUESTION>
<FOLLOWUP_OPTIONS>
Early start
Slow morning
</FOLLOWUP_OPTIONS>
"""

        itinerary, routes, question, options = parse_planner_output(raw)

        self.assertIn("### Day 1", itinerary)
        self.assertNotIn("<ROUTE_STOPS>", itinerary)
        self.assertEqual(routes["days"][0]["stops"], ["Chennakeshava Temple", "Belur Lake"])
        self.assertEqual(question, "Prefer an early start?")
        self.assertEqual(options, ["Early start", "Slow morning"])

    def test_concierge_update_carries_new_route_stops_and_confirmation(self) -> None:
        raw = """\
Changes:
- Shortened the drive.
<UPDATED_ITINERARY>### Day 1: Hassan
Visit Belur Lake.</UPDATED_ITINERARY>
<ROUTE_STOPS>{"resolved_location":"Hassan, Karnataka, India","days":[{"day":1,"stops":["Belur Lake"]}]}</ROUTE_STOPS>
"""

        note, itinerary, routes, question, options = parse_concierge_reply(raw)

        self.assertIn("Shortened the drive", note)
        self.assertIn("calendar are updated", note)
        self.assertIn("### Day 1", itinerary)
        self.assertEqual(routes["days"][0]["stops"], ["Belur Lake"])
        self.assertEqual(question, "")
        self.assertEqual(options, [])

    def test_invalid_route_json_does_not_break_itinerary_parsing(self) -> None:
        itinerary, routes, _, _ = parse_planner_output(
            "### Day 1: Hassan\nPlan text.\n<ROUTE_STOPS>{not json}</ROUTE_STOPS>"
        )

        self.assertIn("Plan text", itinerary)
        self.assertIsNone(routes)


class RoutingTests(unittest.TestCase):
    def test_google_maps_url_encodes_ordered_stops_and_region(self) -> None:
        url = build_google_maps_route_url(
            ["Chennakeshava Temple", "Belur Lake", "Halebidu"],
            "Hassan, Karnataka, India",
        )
        query = parse_qs(urlparse(url).query)

        self.assertEqual(query["origin"], ["Chennakeshava Temple, Karnataka, India"])
        self.assertEqual(query["destination"], ["Halebidu, Karnataka, India"])
        self.assertEqual(
            query["waypoints"], ["Belur Lake, Karnataka, India"]
        )
        self.assertEqual(query["travelmode"], ["driving"])

    @patch("planner_core.routing._osrm_driving_metrics")
    @patch("planner_core.routing._nominatim_lookup")
    def test_route_data_uses_osrm_metrics_when_all_stops_are_geocoded(
        self, nominatim_lookup, osrm_metrics
    ) -> None:
        coordinates = {
            "Hassan, Karnataka, India": (13.0, 76.0),
            "Temple, Hassan, Karnataka, India": (13.1, 76.1),
            "Lake, Hassan, Karnataka, India": (13.2, 76.2),
        }
        nominatim_lookup.side_effect = lambda query: coordinates.get(query)
        osrm_metrics.return_value = (24.5, 42, [[76.1, 13.1], [76.2, 13.2]])
        payload = {
            "resolved_location": "Hassan, Karnataka, India",
            "days": [{"day": 1, "stops": ["Temple", "Lake"]}],
        }

        route_data = build_trip_route_data(payload, "Hassan")

        self.assertEqual(route_data["days"][0]["distance_km"], 24.5)
        self.assertEqual(route_data["days"][0]["duration_min"], 42)
        self.assertFalse(route_data["days"][0]["is_estimated"])
        self.assertEqual(len(route_data["days"][0]["path"]), 2)

    @patch("planner_core.routing._nominatim_lookup")
    def test_route_data_does_not_report_distance_for_partially_geocoded_day(
        self, nominatim_lookup
    ) -> None:
        nominatim_lookup.side_effect = lambda query: (
            (13.0, 76.0) if query == "Hassan, Karnataka, India" else None
        )
        payload = {
            "resolved_location": "Hassan, Karnataka, India",
            "days": [{"day": 1, "stops": ["Missing Place", "Another Missing Place"]}],
        }

        route_data = build_trip_route_data(payload, "Hassan")

        self.assertIsNone(route_data["days"][0]["distance_km"])
        self.assertEqual(route_data["days"][0]["mapped_count"], 0)


if __name__ == "__main__":
    unittest.main()
