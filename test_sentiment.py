import unittest

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class ContrastTests(unittest.TestCase):
    def test_weighted_score_matches_later_score(self):
        scores = SentimentIntensityAnalyzer._but_check(
            ['breathtaking', 'but', 'alright'], [2.0, 0.0, 1.0]
        )
        self.assertEqual(scores, [1.0, 0.0, 1.5])

    def test_equal_scores_on_both_sides(self):
        scores = SentimentIntensityAnalyzer._but_check(
            ['good', 'BUT', 'good'], [2.0, 0.0, 2.0]
        )
        self.assertEqual(scores, [1.0, 0.0, 3.0])
