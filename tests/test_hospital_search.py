import unittest
from unittest.mock import patch

import requests

from pages import hospital_search


class MockResponse:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self.payload = payload or {"elements": []}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class HospitalSearchTests(unittest.TestCase):
    @patch("pages.hospital_search.time.sleep")
    @patch("pages.hospital_search.requests.post")
    def test_retries_temporary_error_then_returns_real_osm_fields(
        self, post, sleep
    ):
        post.side_effect = [
            MockResponse(503),
            MockResponse(200, {
                "elements": [
                    {
                        "type": "node",
                        "lat": 12.97,
                        "lon": 77.59,
                        "tags": {
                            "amenity": "hospital",
                            "name": "Example Medical Centre",
                            "addr:street": "Main Road",
                            "addr:city": "Example City",
                        },
                    },
                    {
                        "type": "node",
                        "lat": 120,
                        "lon": 77.59,
                        "tags": {"name": "Invalid location"},
                    },
                ]
            }),
        ]

        hospitals = hospital_search.find_hospitals(12.9, 77.5, 5000)

        self.assertEqual(len(hospitals), 1)
        self.assertEqual(hospitals[0]["Name"], "Example Medical Centre")
        self.assertEqual(hospitals[0]["Address"], "Main Road, Example City")
        self.assertEqual((hospitals[0]["Latitude"], hospitals[0]["Longitude"]),
                         (12.97, 77.59))
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 20))
        self.assertIn("around:5000,12.9,77.5", post.call_args.kwargs["data"]["data"])
        self.assertIn("User-Agent", post.call_args.kwargs["headers"])
        sleep.assert_called_once_with(1)

    @patch("pages.hospital_search.time.sleep")
    @patch("pages.hospital_search.requests.post")
    def test_backoff_grows_exponentially_for_repeated_server_errors(
        self, post, sleep
    ):
        post.side_effect = [
            MockResponse(503),
            MockResponse(503),
            MockResponse(200, {"elements": []}),
        ]

        self.assertEqual(hospital_search.find_hospitals(12.9, 77.5, 5000), [])

        self.assertEqual(post.call_count, 3)
        self.assertEqual([call.args[0] for call in post.call_args_list],
                         [hospital_search.OVERPASS_ENDPOINTS[0]] * 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])

    @patch("pages.hospital_search.requests.post")
    def test_respects_long_retry_after_and_uses_sequential_fallback(self, post):
        post.side_effect = [
            MockResponse(429, headers={"Retry-After": "30"}),
            MockResponse(200, {"elements": []}),
        ]

        hospitals = hospital_search.find_hospitals(12.9, 77.5, 5000)

        self.assertEqual(hospitals, [])
        self.assertEqual(post.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in post.call_args_list],
            list(hospital_search.OVERPASS_ENDPOINTS),
        )

    @patch("pages.hospital_search.time.sleep")
    @patch("pages.hospital_search.requests.post")
    def test_waits_for_short_retry_after_before_retrying_same_endpoint(
        self, post, sleep
    ):
        post.side_effect = [
            MockResponse(429, headers={"Retry-After": "3"}),
            MockResponse(200, {"elements": []}),
        ]

        self.assertEqual(hospital_search.find_hospitals(12.9, 77.5, 5000), [])

        self.assertEqual(post.call_count, 2)
        self.assertEqual(
            [call.args[0] for call in post.call_args_list],
            [hospital_search.OVERPASS_ENDPOINTS[0]] * 2,
        )
        sleep.assert_called_once_with(3.0)

    @patch("pages.hospital_search.time.sleep")
    @patch("pages.hospital_search.requests.post")
    def test_fails_after_bounded_retries_on_each_endpoint(self, post, sleep):
        post.return_value = MockResponse(429)

        with self.assertRaises(hospital_search.HospitalSearchUnavailable) as error:
            hospital_search.find_hospitals(12.9, 77.5, 5000)

        self.assertEqual(post.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 1])
        self.assertIn("HTTP 429", str(error.exception))
        self.assertIn(hospital_search.OVERPASS_ENDPOINTS[0], str(error.exception))
        self.assertIn(hospital_search.OVERPASS_ENDPOINTS[1], str(error.exception))

    def test_rejects_invalid_incident_coordinates_without_request(self):
        with patch("pages.hospital_search.requests.post") as post:
            with self.assertRaises(ValueError):
                hospital_search.find_hospitals(float("nan"), 77.5, 5000)
        post.assert_not_called()

    def test_rejects_invalid_radius_without_request(self):
        with patch("pages.hospital_search.requests.post") as post:
            with self.assertRaises(ValueError):
                hospital_search.find_hospitals(12.9, 77.5, 0)
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
