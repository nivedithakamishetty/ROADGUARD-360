import math
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from pages.shared import valid_coordinates


OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
REQUEST_TIMEOUT = (5, 20)
MAX_RETRY_DELAY_SECONDS = 8
MAX_ATTEMPTS_PER_ENDPOINT = 3
MAX_ATTEMPTS_AFTER_RATE_LIMIT = 2
USER_AGENT = "ROADGUARD360/1.0 (OpenStreetMap hospital search)"


class HospitalSearchUnavailable(Exception):
    """Raised when all configured Overpass services fail."""


def _retry_after_seconds(value):
    if not value:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _distance_km(latitude, longitude, hospital):
    earth_radius_km = 6371.0
    latitude1 = math.radians(latitude)
    latitude2 = math.radians(hospital["Latitude"])
    latitude_delta = latitude2 - latitude1
    longitude_delta = math.radians(hospital["Longitude"] - longitude)
    haversine = (
        math.sin(latitude_delta / 2) ** 2
        + math.cos(latitude1) * math.cos(latitude2)
        * math.sin(longitude_delta / 2) ** 2
    )
    return 2 * earth_radius_km * math.asin(min(1.0, math.sqrt(haversine)))


def _parse_hospitals(elements, latitude, longitude):
    hospitals = []
    for element in elements:
        if not isinstance(element, dict):
            continue

        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            tags = {}

        if element.get("type") == "node":
            hospital_latitude = element.get("lat")
            hospital_longitude = element.get("lon")
        else:
            center = element.get("center", {})
            if not isinstance(center, dict):
                continue
            hospital_latitude = center.get("lat")
            hospital_longitude = center.get("lon")

        if not valid_coordinates(hospital_latitude, hospital_longitude):
            continue

        address_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:place"),
            tags.get("addr:suburb"),
            tags.get("addr:city"),
            tags.get("addr:state"),
            tags.get("addr:postcode"),
            tags.get("addr:country"),
        ]
        address = ", ".join(
            str(part).strip() for part in address_parts if part
        ) or tags.get("addr:full", "")

        hospitals.append({
            "Name": tags.get("name") or tags.get("name:en") or "",
            "Address": address,
            "Latitude": float(hospital_latitude),
            "Longitude": float(hospital_longitude),
        })

    hospitals.sort(key=lambda hospital: _distance_km(latitude, longitude, hospital))
    return hospitals


def find_hospitals(latitude, longitude, radius_meters):
    """Search Overpass endpoints sequentially with bounded retries."""
    if not valid_coordinates(latitude, longitude):
        raise ValueError("A valid incident latitude and longitude are required.")

    latitude = float(latitude)
    longitude = float(longitude)
    try:
        radius_meters = int(radius_meters)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("The hospital search radius must be a positive number.") from error
    if radius_meters <= 0:
        raise ValueError("The hospital search radius must be a positive number.")

    query = f"""
    [out:json][timeout:20];
    (
      node[amenity=hospital](around:{radius_meters},{latitude},{longitude});
      way[amenity=hospital](around:{radius_meters},{latitude},{longitude});
      relation[amenity=hospital](around:{radius_meters},{latitude},{longitude});
    );
    out center tags;
    """

    failures = []
    for endpoint in OVERPASS_ENDPOINTS:
        endpoint_error = None
        for attempt in range(MAX_ATTEMPTS_PER_ENDPOINT):
            try:
                response = requests.post(
                    endpoint,
                    data={"data": query},
                    timeout=REQUEST_TIMEOUT,
                    headers={"User-Agent": USER_AGENT},
                )
            except requests.RequestException as error:
                endpoint_error = f"{type(error).__name__}: {error}"
                if attempt < MAX_ATTEMPTS_PER_ENDPOINT - 1:
                    time.sleep(2 ** attempt)
                    continue
                break

            status_code = response.status_code
            if status_code == 429 or 500 <= status_code <= 599:
                endpoint_error = f"HTTP {status_code}"
                max_attempts = (
                    MAX_ATTEMPTS_AFTER_RATE_LIMIT
                    if status_code == 429
                    else MAX_ATTEMPTS_PER_ENDPOINT
                )
                if attempt < max_attempts - 1:
                    delay = _retry_after_seconds(
                        response.headers.get("Retry-After")
                    )
                    if delay is None:
                        delay = 2 ** attempt
                    if delay <= MAX_RETRY_DELAY_SECONDS:
                        time.sleep(delay)
                        continue
                    # Do not retry this endpoint before Retry-After; try the fallback instead.
                break

            try:
                response.raise_for_status()
                data = response.json()
                elements = data["elements"]
                if not isinstance(elements, list):
                    raise ValueError("Overpass response has an invalid elements list.")
                return _parse_hospitals(elements, float(latitude), float(longitude))
            except requests.RequestException as error:
                endpoint_error = f"HTTP {status_code}: {error}"
                break
            except (KeyError, TypeError, ValueError) as error:
                endpoint_error = f"invalid response: {error}"
                break

        if endpoint_error:
            failures.append(f"{endpoint}: {endpoint_error}")

    raise HospitalSearchUnavailable(
        "No Overpass endpoint returned hospital data. " + "; ".join(failures)
    )
