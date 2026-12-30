import unittest

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class SpecialCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = SentimentIntensityAnalyzer()

    def compound(self, text):
        return self.analyzer.polarity_scores(text)["compound"]

    def test_special_case_at_start_of_text(self):
        # Regression test for https://github.com/cjhutto/vaderSentiment/issues/144
        self.assertLess(self.compound("kiss of death"), -0.5)
        self.assertEqual(
            self.compound("kiss of death"),
            self.compound("it was his kiss of death"),
        )

    def test_special_cases_without_preceding_words(self):
        self.assertGreater(self.compound("bad ass"), 0.5)
        self.assertGreater(self.compound("the bomb"), 0.5)
        self.assertLess(self.compound("broken heart"), -0.5)
        self.assertLess(self.compound("yeah right"), 0)
        self.assertEqual(self.compound("bus stop"), 0.0)

    def test_special_case_with_lexicon_word_in_middle(self):
        self.assertGreater(self.compound("to die for"), 0.5)
        self.assertGreater(self.compound("it is to die for"), 0.5)

    def test_dampener_bigram_at_start_of_text(self):
        self.assertEqual(
            self.compound("sort of good"),
            self.compound("it is sort of good"),
        )
        self.assertLess(self.compound("sort of good"), self.compound("good"))


if __name__ == "__main__":
    unittest.main()
