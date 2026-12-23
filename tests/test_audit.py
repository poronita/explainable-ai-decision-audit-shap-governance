import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import FEATURES, band, build_records, evaluate, make_districts, shapley, train


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_districts(300, seed=1)
        cls.model = train(cls.data)

    def test_same_seed_same_data(self):
        self.assertTrue(make_districts(20).equals(make_districts(20)))

    def test_no_input_is_constant(self):
        self.assertTrue((self.data[list(FEATURES)].nunique() > 10).all())

    def test_model_beats_guessing_the_mean(self):
        test = make_districts(100, seed=9)
        guess = np.abs(test.stress - self.data.stress.mean()).mean()
        self.assertLess(evaluate(self.model, test)["mae"], guess)

    def test_contributions_add_up_to_the_prediction(self):
        X = self.data[list(FEATURES)].to_numpy()
        base, phi = shapley(self.model, X[0], X[:40])
        self.assertAlmostEqual(base + phi.sum(), self.model.predict(X[:1])[0], places=6)

    def test_every_record_can_be_audited(self):
        records = build_records(self.model, self.data, make_districts(4, seed=5), n_background=20)
        for r in records:
            self.assertEqual(len(r["top_reasons"]), 3)
            self.assertEqual(len(r["input_hash"]), 12)

    def test_bands(self):
        self.assertEqual([band(s) for s in (10, 30, 50, 70)],
                         ["Stable", "Watch", "Stressed", "Critical"])


if __name__ == "__main__":
    unittest.main()
