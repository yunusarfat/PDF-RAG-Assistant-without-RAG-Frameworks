# src/cleaner.py

import re


def clean_text(text):
    """
    Clean extracted PDF text.
    """

    # Replace line breaks with spaces
    text = text.replace("\n", " ")

    # Replace multiple spaces with one space
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text