import requests
import pandas as pd
import streamlit as st

from pages.hospital_search import (
    HospitalSearchUnavailable,
    find_hospitals as request_hospitals,
)
from pages.shared import get_database_connection, get_incidents, valid_coordinates


@st.cache_data(ttl=600, show_spinner=False)
def find_hospitals(latitude, longitude, radius_meters):
    return request_hospitals(latitude, longitude, radius_meters)


@st.cache_data(ttl=600)
def get_route(start_latitude, start_longitude, end_latitude, end_longitude):
    if not valid_coordinates(start_latitude, start_longitude) or not valid_coordinates(
        end_latitude, end_longitude
    ):
        return None, None, None, "Route unavailable: valid coordinates are required."

    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{start_longitude},{start_latitude};{end_longitude},{end_latitude}"
        "?overview=full&geometries=geojson"
    )

    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        data = response.json()
        if data.get("code") != "Ok" or not data.get("routes"):
            return None, None, None, "OSRM returned no route."

        route = data["routes"][0]
        distance = float(route["distance"])
        duration = float(route["duration"])
        route_points = [
            {"lat": point[1], "lon": point[0]}
            for point in route["geometry"]["coordinates"]
        ]
        return distance, duration, route_points, None
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        return None, None, None, "Route service unavailable: " + str(error)


st.title("Hospital Finder & Emergency Map")
st.caption("Free OpenStreetMap and OSRM prototype response assistance")

incidents = get_incidents()
if incidents.empty:
    st.info("Create a simulated incident first to find nearby hospitals.")
else:
    incident_ids = incidents["Incident ID"].tolist()
    default_id = st.session_state.get("latest_incident_id")
    if default_id not in incident_ids:
        default_id = incident_ids[0]

    incident_id = st.selectbox(
        "Incident",
        incident_ids,
        index=incident_ids.index(default_id),
    )
    incident = incidents[incidents["Incident ID"] == incident_id].iloc[0]

    if not valid_coordinates(incident["Latitude"], incident["Longitude"]):
        st.warning("This incident has no valid coordinates.")
        st.stop()

    latitude = float(incident["Latitude"])
    longitude = float(incident["Longitude"])

    columns = st.columns(4)
    columns[0].metric("Incident ID", incident_id)
    columns[1].metric("Severity", incident["Severity"])
    columns[2].metric("Status", incident["Status"])
    columns[3].metric("Location", f"{latitude:.4f}, {longitude:.4f}")

    radius = st.select_slider("Hospital search radius", [3000, 5000, 10000, 20000], value=5000,
                              format_func=lambda meters: f"{meters // 1000} km")

    with st.spinner("Searching OpenStreetMap for nearby hospitals..."):
        try:
            hospitals = find_hospitals(latitude, longitude, radius)
        except HospitalSearchUnavailable as error:
            st.error(
                "Hospital search is temporarily unavailable. The public Overpass "
                "services may be rate-limited or unreachable."
            )
            st.caption(str(error))
            if st.button("Retry hospital search", key="retry_hospital_search"):
                st.caption("The retry was attempted. If service is still unavailable, try again later.")
            st.stop()

    if not hospitals:
        st.warning("No hospitals were found within the selected radius.")
    else:
        labels = [
            f'{item["Name"] or "Name not provided by OpenStreetMap"} - '
            f'{item["Address"] or "Address not available"} '
            f'({item["Latitude"]:.5f}, {item["Longitude"]:.5f})'
            for item in hospitals
        ]
        selected_label = st.selectbox("Select a hospital", labels)
        hospital = hospitals[labels.index(selected_label)]

        with st.spinner("Requesting an estimated route..."):
            distance, duration, route_points, route_error = get_route(
                latitude, longitude,
                hospital["Latitude"], hospital["Longitude"]
            )

        map_rows = [{"lat": latitude, "lon": longitude, "Type": "Incident"}]
        map_rows.extend({"lat": item["Latitude"], "lon": item["Longitude"], "Type": "Hospital"}
                        for item in hospitals)
        map_data = pd.DataFrame(map_rows)

        st.subheader("Emergency Response Map")
        st.map(map_data, latitude="lat", longitude="lon", zoom=12)

        detail_columns = st.columns(2)
        detail_columns[0].write(
            f"**Hospital:** {hospital['Name'] or 'Name not provided by OpenStreetMap'}"
        )
        detail_columns[1].write(
            f"**Address:** {hospital['Address'] or 'Address not available'}"
        )
        st.write(f"Coordinates: **{hospital['Latitude']:.5f}, {hospital['Longitude']:.5f}**")

        route_columns = st.columns(2)
        if distance is not None:
            route_columns[0].metric("Estimated Distance", f"{distance / 1000:.2f} km")
            route_columns[1].metric("Estimated Travel Time", f"{duration / 60:.1f} min")
        else:
            route_columns[0].info("Distance unavailable")
            route_columns[1].info("Travel time unavailable")
            if route_error:
                st.warning(route_error)

        st.caption("Estimated route only. No live ambulance navigation or dispatch is provided.")

        if st.button("Mark Hospital as Selected for Simulated Response", type="primary"):
            connection = get_database_connection()
            connection.execute("""
                UPDATE incidents
                SET selected_hospital = ?, route_distance_meters = ?,
                    route_duration_seconds = ?, status = 'Responding'
                WHERE incident_id = ?
            """, (hospital["Name"] or None, distance, duration, incident_id))
            connection.commit()
            connection.close()
            hospital_name = hospital["Name"] or "Selected hospital (name not listed in OpenStreetMap)"
            st.success(f"{hospital_name} selected for a simulated response.")
            st.rerun()
