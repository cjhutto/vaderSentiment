from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def test_multi_codepoint_emoji_uses_full_lexicon_description():
    analyzer = SentimentIntensityAnalyzer()
    for emoji in ("❤️", "👩‍❤️‍👩"):
        assert analyzer.polarity_scores(emoji) == analyzer.polarity_scores(
            analyzer.emojis[emoji]
        )
