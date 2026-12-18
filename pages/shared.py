import math
import os
import sqlite3
import uuid
from datetime import datetime

import pandas as pd

DATABASE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "roadguard360.db")


def valid_coordinates(latitude, longitude):
    """Return whether a coordinate pair contains valid numeric latitude/longitude."""
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError, OverflowError):
        return False

    return (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    )


def get_database_connection():
    """Open the existing database and keep the incident schema current."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            incident_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            incident_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            status TEXT NOT NULL,
            demo_data INTEGER NOT NULL,
            selected_hospital TEXT,
            route_distance_meters REAL,
            route_duration_seconds REAL
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS sos_alerts (
            alert_id TEXT PRIMARY KEY,
            incident_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (incident_id) REFERENCES incidents (incident_id)
        )
    """)
    connection.commit()

    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(incidents)").fetchall()
    }

    optional_columns = {
        "selected_hospital": "TEXT",
        "route_distance_meters": "REAL",
        "route_duration_seconds": "REAL",
    }

    for column_name, column_type in optional_columns.items():
        if column_name not in columns:
            connection.execute(
                f"ALTER TABLE incidents ADD COLUMN {column_name} {column_type}"
            )

    connection.commit()
    return connection


def create_sos_alert(incident_id):
    """Persist a simulation-only SOS alert linked to an existing demo incident."""
    connection = get_database_connection()
    try:
        incident = connection.execute(
            """
            SELECT demo_data, latitude, longitude
            FROM incidents
            WHERE incident_id = ?
            """,
            (incident_id,),
        ).fetchone()
        if (
            incident is None
            or incident[0] != 1
            or not valid_coordinates(incident[1], incident[2])
        ):
            raise ValueError(
                "SOS alerts require a saved simulation with valid coordinates."
            )

        alert = {
            "Alert ID": "SOS-" + uuid.uuid4().hex.upper(),
            "Incident ID": incident_id,
            "Created At": datetime.now().astimezone().isoformat(timespec="microseconds"),
        }
        connection.execute(
            """
            INSERT INTO sos_alerts (alert_id, incident_id, created_at)
            VALUES (?, ?, ?)
            """,
            (alert["Alert ID"], alert["Incident ID"], alert["Created At"]),
        )
        connection.commit()
        return alert
    finally:
        connection.close()


def get_latest_sos_alert():
    """Return the latest saved simulation alert together with its incident details."""
    connection = get_database_connection()
    try:
        row = connection.execute("""
            SELECT s.alert_id, s.incident_id, s.created_at, i.timestamp,
                   i.latitude, i.longitude, i.severity
            FROM sos_alerts AS s
            JOIN incidents AS i ON i.incident_id = s.incident_id
            WHERE i.demo_data = 1
            ORDER BY s.created_at DESC
            LIMIT 1
        """).fetchone()
    finally:
        connection.close()

    if row is None:
        return None

    return {
        "Alert ID": row[0],
        "Incident ID": row[1],
        "Created At": row[2],
        "Timestamp": row[3],
        "Latitude": row[4],
        "Longitude": row[5],
        "Severity": row[6],
    }


def get_incidents():
    """Return incident records from the existing SQLite database."""
    connection = get_database_connection()
    rows = connection.execute("""
        SELECT incident_id, timestamp, incident_type, severity,
               latitude, longitude, status, demo_data,
               selected_hospital, route_distance_meters, route_duration_seconds
        FROM incidents
        ORDER BY timestamp DESC
    """).fetchall()
    connection.close()

    if not rows:
        return pd.DataFrame(columns=[
            "Incident ID", "Timestamp", "Incident Type", "Severity",
            "Latitude", "Longitude", "Status", "Demo Data",
            "Selected Hospital", "Route Distance (m)", "Route Duration (s)"
        ])

    return pd.DataFrame(rows, columns=[
        "Incident ID", "Timestamp", "Incident Type", "Severity",
        "Latitude", "Longitude", "Status", "Demo Data",
        "Selected Hospital", "Route Distance (m)", "Route Duration (s)"
    ])
