import re
import html

from html.parser import HTMLParser

from src.config import (
    MIN_WORDS,
    MAX_CHARACTERS,
    MAX_HEADLINE_CHARACTERS,
    MIN_ASCII_RATIO
)


# ==========================================
# HTML TEXT EXTRACTION
# ==========================================

class HTMLTextExtractor(HTMLParser):

    EXCLUDED_ELEMENTS = {"script", "style", "template", "noscript"}

    def __init__(self):

        super().__init__()

        self.parts = []
        self._excluded_elements = []

    def handle_starttag(self, tag, attrs):

        tag = tag.lower()
        if tag in self.EXCLUDED_ELEMENTS:
            self._excluded_elements.append(tag)

    def handle_endtag(self, tag):

        tag = tag.lower()
        if (
            self._excluded_elements
            and tag == self._excluded_elements[-1]
        ):
            self._excluded_elements.pop()

    def handle_data(self, data):

        if not self._excluded_elements:
            self.parts.append(data)


# ==========================================
# ARTICLE VALIDATION
# ==========================================

def validate_news_input(text):

    # Validate input type
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Validate maximum input size
    if len(text) > MAX_CHARACTERS:
        raise ValueError(
            "Article exceeds the maximum size."
        )

    # Remove surrounding whitespace
    text = text.strip()

    if not text:
        raise ValueError(
            "News article cannot be empty."
        )

    warnings = []

    # Decode HTML entities
    text = html.unescape(text)

    # Extract text from HTML markup
    if re.search(r"<[a-zA-Z/!][^>]*>", text):

        parser = HTMLTextExtractor()

        parser.feed(text)

        parser.close()

        text = " ".join(parser.parts)

        warnings.append(
            "HTML markup was removed."
        )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Extract alphabetic characters
    alphabetic_chars = [
        char for char in text
        if char.isalpha()
    ]

    if not alphabetic_chars:
        raise ValueError(
            "Input does not contain meaningful alphabetic text."
        )

    # Calculate ASCII character ratio
    ascii_letters = sum(
        char.isascii()
        for char in alphabetic_chars
    )

    ascii_ratio = (
        ascii_letters / len(alphabetic_chars)
    )

    # Basic English-language screening
    if ascii_ratio < MIN_ASCII_RATIO:
        raise ValueError(
            "Please provide an English-language news article."
        )

    # Calculate word count
    words = re.findall(r"[A-Za-z]+", text)

    word_count = len(words)

    if word_count < MIN_WORDS:
        raise ValueError(
            f"Please provide at least {MIN_WORDS} words."
        )

    # Return validated information
    return {
        "cleaned_text": text,
        "word_count": word_count,
        "ascii_ratio": ascii_ratio,
        "warnings": warnings
    }


# ==========================================
# HEADLINE VALIDATION
# ==========================================

def validate_headline(headline):

    if not isinstance(headline, str):
        raise TypeError(
            "Headline must be text."
        )

    headline = headline.strip()

    if len(headline) > MAX_HEADLINE_CHARACTERS:
        raise ValueError(
            f"Headline cannot exceed "
            f"{MAX_HEADLINE_CHARACTERS} characters."
        )

    if headline and not any(
        char.isalpha() for char in headline
    ):
        raise ValueError(
            "Headline must contain alphabetic text."
        )

    return headline