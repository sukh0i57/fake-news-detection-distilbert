import unittest

from unittest.mock import patch

from src.controller import (
    analyse_article,
    analyse_article_final
)

from src.config import (
    MAX_LENGTH,
    MAX_CHARACTERS,
    MAX_HEADLINE_CHARACTERS,
    DISCLAIMER
)


class TestController(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.valid_headline = "New Education Policy"

        cls.valid_article = (
            "The government announced a new education "
            "policy following discussions with several "
            "education experts on Monday."
        )

        cls.long_article = (
            "The government announced a new policy. "
            * 500
        )

        cls.valid_result = analyse_article(
            cls.valid_headline,
            cls.valid_article
        )


    # ======================================
    # VALID INPUT TESTS
    # ======================================

    def test_valid_article(self):

        summary, probabilities, statistics, warnings = (
            self.valid_result
        )

        self.assertIn(
            "Model prediction:",
            summary
        )

        self.assertIsInstance(
            probabilities,
            dict
        )

        self.assertEqual(
            set(probabilities.keys()),
            {"REAL", "FAKE"}
        )

        self.assertAlmostEqual(
            sum(probabilities.values()),
            1.0,
            delta=1e-6
        )

        self.assertEqual(
            statistics["Word count"],
            18
        )

        self.assertIn(
            DISCLAIMER,
            warnings
        )


    def test_optional_headline(self):

        summary, probabilities, statistics, warnings = (
            analyse_article(
                "",
                self.valid_article
            )
        )

        self.assertIn(
            "Model prediction:",
            summary
        )

        self.assertIsNotNone(
            probabilities
        )

        self.assertEqual(
            statistics["Word count"],
            15
        )


    # ======================================
    # INVALID INPUT TESTS
    # ======================================

    def test_empty_article(self):

        result = analyse_article(
            self.valid_headline,
            ""
        )

        self.assertEqual(
            result,
            (
                "## Input rejected",
                None,
                {},
                "News article cannot be empty."
            )
        )


    def test_short_article(self):

        summary, probabilities, statistics, warnings = (
            analyse_article(
                "",
                "Breaking news"
            )
        )

        self.assertEqual(
            summary,
            "## Input rejected"
        )

        self.assertIsNone(probabilities)

        self.assertEqual(statistics, {})

        self.assertIn(
            "Please provide at least",
            warnings
        )


    def test_headline_bypass_prevention(self):

        long_headline = (
            "The government announced a major new "
            "national education policy following "
            "several important discussions"
        )

        with patch(
            "src.controller.predict_news_safe"
        ) as mock_predict:

            result = analyse_article(
                long_headline,
                "Breaking news"
            )

            self.assertEqual(
                result[0],
                "## Input rejected"
            )

            self.assertIsNone(result[1])

            mock_predict.assert_not_called()


    def test_oversized_headline(self):

        result = analyse_article(
            "A" * (MAX_HEADLINE_CHARACTERS + 1),
            self.valid_article
        )

        self.assertEqual(
            result[0],
            "## Input rejected"
        )

        self.assertIsNone(result[1])

        self.assertIn(
            "Headline cannot exceed",
            result[3]
        )


    def test_invalid_headline(self):

        result = analyse_article(
            "123456789",
            self.valid_article
        )

        self.assertEqual(
            result[0],
            "## Input rejected"
        )

        self.assertIn(
            "Headline must contain alphabetic text.",
            result[3]
        )


    def test_invalid_headline_type(self):

        result = analyse_article(
            None,
            self.valid_article
        )

        self.assertEqual(
            result[0],
            "## Input rejected"
        )

        self.assertIn(
            "Headline must be text.",
            result[3]
        )

    def test_combined_size_limit_and_exact_boundary(self):

        headline = "Valid headline"
        separator_size = 1
        article_size = MAX_CHARACTERS - len(headline) - separator_size
        prefix = "news " * 9
        article = prefix + "a" * (article_size - len(prefix))

        fake_result = {
            "prediction": "REAL",
            "confidence": 0.9,
            "real_probability": 0.9,
            "fake_probability": 0.1,
            "word_count": 10,
            "original_token_count": 10,
            "processed_token_count": 10,
            "truncated": False,
            "warnings": []
        }
        with patch("src.controller.predict_news_safe", return_value=fake_result) as call:
            accepted = analyse_article(headline, article)
            self.assertIsNotNone(accepted[1])
            self.assertEqual(len(call.call_args.args[0]), MAX_CHARACTERS)

        rejected = analyse_article(headline, article + "a")
        self.assertEqual(rejected[0], "## Input rejected")
        self.assertIn("together exceed", rejected[3])

    def test_worst_case_accepted_input(self):

        article = "news " * 9 + "a" * (MAX_CHARACTERS - 45)
        with patch("src.controller.predict_news_safe", side_effect=RuntimeError("internal")):
            result = analyse_article("", article)
        self.assertEqual(result[0], "## Analysis unavailable")
        self.assertNotIn("internal", result[3])

    def test_controlled_inference_failure(self):

        with patch("src.controller.predict_news_safe", side_effect=RuntimeError("secret detail")):
            result = analyse_article(self.valid_headline, self.valid_article)
        self.assertEqual(result[0], "## Analysis unavailable")
        self.assertIsNone(result[1])
        self.assertEqual(result[2], {})
        self.assertNotIn("secret detail", result[3])


    # ======================================
    # PREPROCESSING INTEGRATION
    # ======================================

    def test_html_warning_preservation(self):

        html_article = (
            f"<p>{self.valid_article}</p>"
        )

        summary, probabilities, statistics, warnings = (
            analyse_article(
                self.valid_headline,
                html_article
            )
        )

        self.assertIsNotNone(probabilities)

        self.assertIn(
            "HTML markup was removed.",
            warnings
        )

        self.assertEqual(
            warnings.count(
                "HTML markup was removed."
            ),
            1
        )


    # ======================================
    # LONG ARTICLE HANDLING
    # ======================================

    def test_long_article(self):

        summary, probabilities, statistics, warnings = (
            analyse_article(
                "",
                self.long_article
            )
        )

        self.assertIsNotNone(probabilities)

        self.assertTrue(
            statistics["Truncated"]
        )

        self.assertEqual(
            statistics["Processed tokens"],
            MAX_LENGTH
        )

        self.assertGreater(
            statistics["Original tokens"],
            MAX_LENGTH
        )

        self.assertIn(
            "Only the first portion was analysed.",
            warnings
        )


    # ======================================
    # LOW CONFIDENCE WARNING
    # ======================================

    def test_low_confidence_warning(self):

        summary, probabilities, statistics, warnings = (
            self.valid_result
        )

        self.assertIsNotNone(probabilities)

        self.assertLess(
            max(probabilities.values()),
            0.70
        )

        self.assertIn(
            "Low model confidence.",
            warnings
        )


    # ======================================
    # FRONTEND OUTPUT FORMATTING
    # ======================================

    def test_frontend_output_formatting(self):

        result = analyse_article_final(
            self.valid_headline,
            self.valid_article
        )

        self.assertEqual(len(result), 4)

        summary, probabilities, statistics, warnings = (
            result
        )

        self.assertIsInstance(summary, str)

        self.assertIsInstance(probabilities, dict)

        self.assertIsInstance(statistics, str)

        self.assertIsInstance(warnings, str)

        self.assertIn(
            "### Article Statistics",
            statistics
        )

        self.assertIn(
            "| Maximum token limit |",
            statistics
        )

        self.assertIn(
            "### Important information",
            warnings
        )

        # Also verify rejected input formatting
        rejected = analyse_article_final(
            "",
            ""
        )

        self.assertIsNone(rejected[1])

        self.assertIn(
            "No article statistics available.",
            rejected[2]
        )

        self.assertIn(
            "### Input validation",
            rejected[3]
        )


if __name__ == "__main__":

    unittest.main()