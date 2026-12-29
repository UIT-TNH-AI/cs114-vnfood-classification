import unittest

from app.decision import MIN_SCORE, SINGLE_SCORE, decide, vote_for


def result(*predictions):
    return decide({i: {"top5": [(name, score), ("Khác", runner_up)]}
                   for i, (name, score, runner_up) in enumerate(predictions)}).dish


class DecisionTests(unittest.TestCase):
    def test_single(self):
        self.assertEqual(result(("Phở", .75, .05)), "Phở")
        self.assertIsNone(result(("Phở", .74, .05)))

    def test_consensus(self):
        self.assertEqual(result(("Phở", .60, .35), ("Phở", .81, .05), ("Bánh mì", .95, .02)), "Phở")

    def test_one_strong_vote_is_not_enough(self):
        self.assertIsNone(result(("Bánh canh", .442, .332), ("Bánh tráng nướng", .913, .007),
                                 ("Bánh tráng nướng", .465, .116)))

    def test_ambiguous_scores_do_not_count(self):
        self.assertIsNone(result(*[("Phở", .60, .36)] * 3))
        self.assertIsNone(result(*[("Phở", .59, .12)] * 3))

    def test_disagreement(self):
        self.assertIsNone(result(("Phở", .9, .02), ("Hủ tiếu", .9, .05), ("Mì Quảng", .9, .01)))

    def test_failed_run_is_not_unknown(self):
        with self.assertRaises(ValueError):
            decide({})

    def test_vote_for(self):
        self.assertEqual(vote_for({"top5": [("Bánh mì", .90), ("Phở", .02)]}, MIN_SCORE), "Bánh mì")
        self.assertIsNone(vote_for({"top5": [("Bánh canh", .44), ("Bánh tráng nướng", .33)]}, MIN_SCORE))
        self.assertIsNone(vote_for({"top5": [("Phở", .74), ("Hủ tiếu", .05)]}, SINGLE_SCORE))
