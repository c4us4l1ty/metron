import unittest

from metron_pipeline.pipeline import segment_track_at_apexes, vertical_direction_changes


class VerticalDirectionTests(unittest.TestCase):
    def test_counts_reversals_but_ignores_jitter(self):
        class Point:
            def __init__(self, y):
                self.y_px = y

        rising_then_falling = [Point(y) for y in [0, 10, 20, 30, 40, 30, 20, 10, 0, -10, -20]]
        self.assertGreaterEqual(vertical_direction_changes(rising_then_falling), 1)
        jitter = [Point(y) for y in [0, 10, 9.9, 10.1, 20, 19.9, 20.1, 30, 29.9]]
        self.assertEqual(vertical_direction_changes(jitter), 0)
        self.assertEqual(vertical_direction_changes([Point(1.0), Point(2.0)]), 0)


class ArcSegmentationTests(unittest.TestCase):
    def test_arc_segmentation_finds_one_bounce_per_arc(self):
        class Point:
            def __init__(self, index, y):
                self.frame_index = index
                self.timestamp_s = index / 20.0
                self.x_px = 80.0
                self.y_px = y
                self.match_score = 0.7
                self.score_metric = "bright_blob_fill_fraction"
                self.score_provider = "opencv_bright_blob"

        import math

        points = [
            Point(index, 60.0 - 40.0 * math.cos(2.0 * math.pi * index / 40.0))
            for index in range(80)
        ]
        segments = segment_track_at_apexes(points)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][0].frame_index, 0)
        self.assertEqual(segments[-1][-1].frame_index, 79)


if __name__ == "__main__":
    unittest.main()
