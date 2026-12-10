import unittest

from src.predict import (
    predict_news,
    predict_news_safe
)

from src.config import (
    MAX_LENGTH,
    LABEL_MAPPING,
    DISCLAIMER
)


class TestPrediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.valid_article = (
            "The government announced a new education "
            "policy following discussions with several "
            "education experts on Monday."
        )

        cls.long_article = (
            "The government announced a new policy. "
            * 500
        )

        # Generate reusable prediction results
        cls.result = predict_news(
            cls.valid_article
        )

        cls.safe_result = predict_news_safe(
            cls.valid_article
        )

        cls.long_result = predict_news_safe(
            cls.long_article
        )


    # ======================================
    # CLASSIFICATION TESTS
    # ======================================

    def test_prediction_label(self):

        self.assertIn(
            self.result["prediction"],
            ["REAL", "FAKE"]
        )


    def test_predicted_class(self):

        self.assertIn(
            self.result["predicted_class"],
            [0, 1]
        )


    def test_label_mapping(self):

        predicted_class = self.result[
            "predicted_class"
        ]

        expected_label = LABEL_MAPPING[
            predicted_class
        ]

        self.assertEqual(
            self.result["prediction"],
            expected_label
        )


    # ======================================
    # PROBABILITY TESTS
    # ======================================

    def test_probability_sum(self):

        probability_sum = (
            self.result["real_probability"]
            + self.result["fake_probability"]
        )

        self.assertAlmostEqual(
            probability_sum,
            1.0,
            delta=1e-6
        )


    def test_probability_range(self):

        for key in [
            "real_probability",
            "fake_probability",
            "confidence"
        ]:

            with self.subTest(probability=key):

                self.assertGreaterEqual(
                    self.result[key],
                    0.0
                )

                self.assertLessEqual(
                    self.result[key],
                    1.0
                )


    def test_confidence_matches_maximum(self):

        expected_confidence = max(
            self.result["real_probability"],
            self.result["fake_probability"]
        )

        self.assertEqual(
            self.result["confidence"],
            expected_confidence
        )


    # ======================================
    # TOKENIZATION TESTS
    # ======================================

    def test_short_article_no_truncation(self):

        self.assertFalse(
            self.result["truncated"]
        )

        self.assertEqual(
            self.result["original_token_count"],
            self.result["processed_token_count"]
        )

        self.assertLessEqual(
            self.result["processed_token_count"],
            MAX_LENGTH
        )


    def test_long_article_truncation(self):

        self.assertTrue(
            self.long_result["truncated"]
        )

        self.assertGreater(
            self.long_result["original_token_count"],
            MAX_LENGTH
        )

        self.assertEqual(
            self.long_result["processed_token_count"],
            MAX_LENGTH
        )

        self.assertTrue(
            any(
                "exceeded" in warning
                for warning in self.long_result["warnings"]
            )
        )


    # ======================================
    # PREDICTION CONSISTENCY
    # ======================================

    def test_prediction_consistency(self):

        second_result = predict_news(
            self.valid_article
        )

        self.assertEqual(
            self.result["prediction"],
            second_result["prediction"]
        )

        self.assertAlmostEqual(
            self.result["confidence"],
            second_result["confidence"],
            delta=1e-6
        )


    # ======================================
    # OUTPUT VALIDATION
    # ======================================

    def test_output_structure(self):

        required_keys = {
            "prediction",
            "predicted_class",
            "confidence",
            "real_probability",
            "fake_probability",
            "original_token_count",
            "processed_token_count",
            "truncated"
        }

        self.assertEqual(
            set(self.result.keys()),
            required_keys
        )

        safe_required_keys = required_keys | {
            "word_count",
            "ascii_ratio",
            "warnings"
        }

        self.assertEqual(
            set(self.safe_result.keys()),
            safe_required_keys
        )


    def test_reliability_warning(self):

        self.assertIn(
            DISCLAIMER,
            self.safe_result["warnings"]
        )


    def test_invalid_input_propagation(self):

        with self.assertRaises(ValueError):

            predict_news_safe("Breaking news")


if __name__ == "__main__":

    unittest.main()