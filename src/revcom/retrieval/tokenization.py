
"""Token preprocessing compatible with the official RevCom script."""

import string

# Official implementation excludes double quotes from punctuation splitting.
PUNCTUATIONS = string.punctuation.replace('"', '')


def process_patch(text: object) -> str:
    """Insert spaces around punctuation, matching processDatasetUpdated."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    translation = str.maketrans({
        character: f" {character} "
        for character in PUNCTUATIONS
    })
    return text.translate(translation)


def process_path(text: object) -> str:
    """Split file paths on forward slashes, as in get_file_token."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    return " ".join(text.split("/"))


def tokenize(text: object) -> list[str]:
    """Split a preprocessed field on spaces, matching the reference code."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    return text.split(" ")
