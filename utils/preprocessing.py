"""
Preprocessing Module for Social Media Claims.

This module provides utility functions for text cleaning and normalization,
suitable for feeding into vectorizers and sentiment/misinformation classifiers.
"""

import re
import string

def clean_text(text: str) -> str:
    """
    Cleans raw input text by stripping URLs, HTML, special characters, and normalizing whitespace.

    Args:
        text (str): Raw string containing user claim or post content.

    Returns:
        str: Fully cleaned, lowercased, and normalized string.
    """
    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    cleaned = text.lower()

    # Remove HTML tags using regular expression
    cleaned = re.sub(r'<[^>]*>', '', cleaned)

    # Remove URLs (HTTP, HTTPS, FTP, WWW)
    cleaned = re.sub(r'https?://\S+|www\.\S+', '', cleaned)

    # Remove email addresses
    cleaned = re.sub(r'\S+@\S+', '', cleaned)

    # Replace punctuation characters with spaces to avoid joining words
    # keeping only basic letters and numbers
    punctuation_pattern = re.compile('[' + re.escape(string.punctuation) + ']')
    cleaned = punctuation_pattern.sub(' ', cleaned)

    # Normalize whitespace (replace multiple spaces/newlines with a single space)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    return cleaned

if __name__ == "__main__":
    # Test cases
    sample_text = "BREAKING: Check this out at http://example.com/fake-news! Lemon water cures <html>cancer</html>!! #truth"
    print("Original:", sample_text)
    print("Cleaned :", clean_text(sample_text))
