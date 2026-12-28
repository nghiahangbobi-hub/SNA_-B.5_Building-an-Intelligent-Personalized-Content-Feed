"""Negative controls for the published table verifier."""
import unittest
from tools import verify_final as v


class CheckFinal(unittest.TestCase):
    def setUp(self):
        self.data = v.rows(v.ROOT / "final/Main/by_seed.csv")
        self.models = ["G5", "C01", "C02", "L01"]

    def test_final(self):
        self.assertEqual([round(x, 6) for x in v.verify()], [0.423073, 0.423934, 0.418986])

    def test_missing_seed(self):
        with self.assertRaises(ValueError):
            v.seed_rows(self.data[:-1], self.models, 3)

    def test_duplicate_seed(self):
        with self.assertRaises(ValueError):
            v.seed_rows(self.data + self.data[:1], self.models, 3)

    def test_wrong_owner(self):
        self.data[0]["owner"] = "other"
        with self.assertRaises(ValueError):
            v.seed_rows(self.data, self.models, 3)

    def test_nan(self):
        self.data[0]["ndcg@10"] = "nan"
        with self.assertRaises(ValueError):
            v.seed_rows(self.data, self.models, 3)

    def test_sign_flip(self):
        self.assertEqual(v.sign_flip([-1, -2, -3]), 0.25)
        self.assertEqual(v.sign_flip([0] * 3), 1)
