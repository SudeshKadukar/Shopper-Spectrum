import unittest

import pandas as pd

from cluster import sample_customers, segment_customers


class SegmentationTests(unittest.TestCase):
    def test_segments_cover_every_row(self):
        data = sample_customers()
        result, centers = segment_customers(data, 3)
        self.assertEqual(len(result), len(data))
        self.assertEqual(len(centers), 3)
        self.assertTrue(result["segment"].between(1, 3).all())
        self.assertNotIn("segment", data.columns)

    def test_rejects_missing_features(self):
        with self.assertRaises(ValueError):
            segment_customers(pd.DataFrame({"income": [10, 20]}), 2)

    def test_rejects_nonfinite_values(self):
        with self.assertRaises(ValueError):
            segment_customers(pd.DataFrame({"income": [10, float("nan")], "score": [20, 30]}), 2)

    def test_rejects_too_many_clusters(self):
        with self.assertRaises(ValueError):
            segment_customers(sample_customers(), 100)


if __name__ == "__main__":
    unittest.main()
