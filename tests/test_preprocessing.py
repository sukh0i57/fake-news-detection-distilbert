import unittest

from src.preprocessing import (
    validate_news_input,
    validate_headline
)

from src.config import (
    MIN_WORDS,
    MAX_CHARACTERS,
    MAX_HEADLINE_CHARACTERS
)


class TestPreprocessing(unittest.TestCase):

    def setUp(self):

        self.valid_article = (
            "The government announced a new education "
            "policy following discussions with several "
            "education experts on Monday."
        )

    # ======================================
    # ARTICLE VALIDATION TESTS
    # ======================================

    def test_empty_input(self):

        with self.assertRaises(ValueError):
            validate_news_input("")

    def test_whitespace_input(self):

        with self.assertRaises(ValueError):
            validate_news_input("    \n\t   ")

    def test_none_input(self):

        with self.assertRaises(TypeError):
            validate_news_input(None)

    def test_integer_input(self):

        with self.assertRaises(TypeError):
            validate_news_input(12345)

    def test_list_input(self):

        with self.assertRaises(TypeError):
            validate_news_input(["News", "Article"])

    def test_short_article(self):

        with self.assertRaises(ValueError):
            validate_news_input("Breaking news")

    def test_numeric_input(self):

        with self.assertRaises(ValueError):
            validate_news_input("1234567890")

    def test_special_characters(self):

        with self.assertRaises(ValueError):
            validate_news_input("@#$%^&*!!!")

    def test_emoji_input(self):

        with self.assertRaises(ValueError):
            validate_news_input("😀😀😀😀")

    def test_non_ascii_article(self):

        with self.assertRaises(ValueError):
            validate_news_input(
                "यह एक समाचार लेख है और इसमें "
                "सरकार की नई शिक्षा नीति की जानकारी है।"
            )

    def test_oversized_article(self):

        with self.assertRaises(ValueError):
            validate_news_input(
                "A" * (MAX_CHARACTERS + 1)
            )

    def test_valid_article(self):

        result = validate_news_input(
            self.valid_article
        )

        self.assertEqual(
            result["cleaned_text"],
            self.valid_article
        )

        self.assertEqual(result["word_count"], 15)

        self.assertEqual(result["ascii_ratio"], 1.0)

        self.assertEqual(result["warnings"], [])

    def test_html_removal(self):

        html_article = (
            f"<p>{self.valid_article}</p>"
        )

        result = validate_news_input(html_article)

        self.assertEqual(
            result["cleaned_text"],
            self.valid_article
        )

        self.assertIn(
            "HTML markup was removed.",
            result["warnings"]
        )

    def test_excluded_html_content_is_removed(self):

        for tag in ("script", "style", "template", "noscript"):
            with self.subTest(tag=tag):
                article = (
                    f"<p>{self.valid_article}</p>"
                    f"<{tag}>hidden malicious words here</{tag}>"
                )
                result = validate_news_input(article)
                self.assertEqual(result["cleaned_text"], self.valid_article)
                self.assertNotIn("hidden", result["cleaned_text"])

    def test_nested_and_malformed_excluded_html(self):

        nested = (
            f"<p>{self.valid_article}</p>"
            "<template>hidden<script>deeper</script>still hidden</template>"
        )
        result = validate_news_input(nested)
        self.assertEqual(result["cleaned_text"], self.valid_article)

        malformed = (
            f"<p>{self.valid_article}</p>"
            "<script>unterminated hidden content"
        )
        result = validate_news_input(malformed)
        self.assertEqual(result["cleaned_text"], self.valid_article)

    def test_exact_maximum_article_size_is_accepted(self):

        prefix = "news " * (MIN_WORDS - 1)
        article = prefix + "a" * (MAX_CHARACTERS - len(prefix))
        result = validate_news_input(article)
        self.assertEqual(len(result["cleaned_text"]), MAX_CHARACTERS)

    def test_whitespace_normalization(self):

        article = self.valid_article.replace(
            " ", "   \n\t "
        )

        result = validate_news_input(article)

        self.assertEqual(
            result["cleaned_text"],
            self.valid_article
        )

    def test_minimum_word_boundary(self):

        article = " ".join(
            ["news"] * MIN_WORDS
        )

        result = validate_news_input(article)

        self.assertEqual(
            result["word_count"],
            MIN_WORDS
        )

    # ======================================
    # HEADLINE VALIDATION TESTS
    # ======================================

    def test_valid_headline(self):

        result = validate_headline(
            "  New Education Policy  "
        )

        self.assertEqual(
            result,
            "New Education Policy"
        )

    def test_optional_headline(self):

        self.assertEqual(
            validate_headline(""),
            ""
        )

    def test_numeric_headline(self):

        with self.assertRaises(ValueError):
            validate_headline("123456789")

    def test_oversized_headline(self):

        with self.assertRaises(ValueError):
            validate_headline(
                "A" * (MAX_HEADLINE_CHARACTERS + 1)
            )

    def test_invalid_headline_type(self):

        with self.assertRaises(TypeError):
            validate_headline(None)


if __name__ == "__main__":

    unittest.main()