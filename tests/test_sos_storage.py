import os
import tempfile
import unittest
from unittest.mock import patch

from pages import shared


class SosStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = os.path.join(self.temporary_directory.name, "test.db")
        self.database_patch = patch.object(shared, "DATABASE_PATH", self.database_path)
        self.database_patch.start()
        self.addCleanup(self.database_patch.stop)
        self.addCleanup(self.temporary_directory.cleanup)

    def _add_incident(self, incident_id, latitude):
        connection = shared.get_database_connection()
        connection.execute(
            """
            INSERT INTO incidents (
                incident_id, timestamp, incident_type, severity,
                latitude, longitude, status, demo_data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                incident_id,
                "2026-12-18T12:00:00+05:30",
                "Simulated crash",
                "High",
                latitude,
                77.5,
                "Pending",
                1,
            ),
        )
        connection.commit()
        connection.close()

    def test_sos_alert_is_saved_against_the_selected_incident(self):
        self._add_incident("RG360-ONE", 12.9)
        self._add_incident("RG360-TWO", 13.0)

        alert = shared.create_sos_alert("RG360-TWO")
        latest = shared.get_latest_sos_alert()

        self.assertEqual(latest["Alert ID"], alert["Alert ID"])
        self.assertEqual(latest["Incident ID"], "RG360-TWO")
        self.assertEqual(latest["Latitude"], 13.0)
        self.assertEqual(latest["Severity"], "High")

    def test_sos_alert_cannot_be_saved_for_a_missing_incident(self):
        with self.assertRaises(ValueError):
            shared.create_sos_alert("NOT-A-SAVED-INCIDENT")

    def test_sos_alert_requires_valid_saved_coordinates(self):
        self._add_incident("RG360-NO-LOCATION", None)

        with self.assertRaises(ValueError):
            shared.create_sos_alert("RG360-NO-LOCATION")


if __name__ == "__main__":
    unittest.main()
