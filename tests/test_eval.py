import unittest

from eval.dataset import QUERIES, corpus
from eval.metrics import ndcg_at, paired_interval, recall_at, reciprocal_rank


class EvalTests(unittest.TestCase):
    def test_metrics_match_hand_calculations(self):
        grades = {"a": 2, "b": 2, "c": 1}
        ranked = ["x", "a", "c", "y", "z", "b"]
        self.assertEqual(recall_at(ranked, grades, 5), 0.5)
        self.assertEqual(recall_at(ranked, grades, 10), 1.0)
        self.assertEqual(reciprocal_rank(ranked, grades), 0.5)
        self.assertEqual(reciprocal_rank(["x"], grades), 0.0)
        self.assertAlmostEqual(ndcg_at(["a", "b", "c"], grades, 10), 1.0)
        # DCG for a grade 2 at rank 2 is 3 / log2(3); the ideal is 3.
        self.assertAlmostEqual(ndcg_at(["x", "a"], {"a": 2}, 10), 0.63093, places=5)
        self.assertEqual(paired_interval([1, 1], [0, 0], rounds=100), (1, 1))

    def test_dataset_is_reproducible_and_judgments_resolve(self):
        mail = corpus()
        self.assertEqual(mail, corpus())
        self.assertEqual(len({query[0] for query in QUERIES}), len(QUERIES))
        for _, _, _, grades in QUERIES:
            self.assertTrue(set(grades) <= set(mail))
            self.assertIn(2, grades.values())
        self.assertTrue(all(".example" in sender for sender, _, _ in mail.values()))


if __name__ == "__main__":
    unittest.main()
