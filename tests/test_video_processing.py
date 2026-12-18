import unittest
from unittest.mock import patch

from pages.video_processing import (
    DEFAULT_FRAME_STRIDE,
    INFERENCE_IMAGE_SIZE,
    MAX_INFERENCE_WIDTH,
    estimate_remaining_seconds,
    format_duration,
    resized_dimensions,
    should_process_frame,
    tracking_dependency_available,
)


class VideoProcessingTests(unittest.TestCase):
    def test_downscales_landscape_video_to_480_width_and_preserves_ratio(self):
        output_width, output_height = resized_dimensions(1920, 1080)

        self.assertEqual((output_width, output_height), (480, 270))
        self.assertEqual(MAX_INFERENCE_WIDTH, 480)
        self.assertEqual(INFERENCE_IMAGE_SIZE, 480)

    def test_keeps_narrow_video_within_width_limit(self):
        output_width, output_height = resized_dimensions(480, 640)

        self.assertLessEqual(output_width, 640)
        self.assertLessEqual(output_height, 640)
        self.assertEqual(output_width % 2, 0)
        self.assertEqual(output_height % 2, 0)

    def test_samples_first_and_every_fifth_frame_by_default(self):
        sampled = [
            frame_number
            for frame_number in range(1, 12)
            if should_process_frame(frame_number, DEFAULT_FRAME_STRIDE)
        ]

        self.assertEqual(sampled, [1, 6, 11])

    def test_estimates_remaining_time_and_formats_it(self):
        self.assertEqual(estimate_remaining_seconds(10, 5, 15), 20)
        self.assertEqual(estimate_remaining_seconds(10, 0, 15), None)
        self.assertEqual(format_duration(74), "1m 14s")

    def test_rejects_invalid_dimensions_and_stride(self):
        with self.assertRaises(ValueError):
            resized_dimensions(0, 1080)
        with self.assertRaises(ValueError):
            should_process_frame(1, 0)

    def test_tracker_preflight_avoids_retries_when_dependency_is_missing(self):
        with patch("pages.video_processing.importlib.util.find_spec", return_value=None):
            self.assertFalse(tracking_dependency_available())

        with patch("pages.video_processing.importlib.util.find_spec", return_value=object()):
            self.assertTrue(tracking_dependency_available())


if __name__ == "__main__":
    unittest.main()
