import re
import unicodedata

from ftfy import fix_text

RESIDUAL_MOJIBAKE_REPLACEMENTS = {
    # Incomplete UTF-8 mojibake representing a quotation mark.
    # Common examples:
    #
    #   "Hello!â€  -> "Hello!"
    #   â€Hello    -> "Hello
    #
    "â€": '"',
}

TYPOGRAPHY_TRANSLATION = str.maketrans(
    {
        # Apostrophes and single quotation marks
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",

        # Double quotation marks
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',

        # Dashes and minus symbols
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",

        # Ellipsis
        "\u2026": "...",

        # Non-breaking space
        "\u00a0": " ",

        # Angle quotation marks
        "\u00ab": '"',
        "\u00bb": '"',

        # Invisible zero-width space
        "\u200b": None,
    }
)

CONTROL_CHARACTER_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)

HORIZONTAL_WHITESPACE_PATTERN = re.compile(
    r"[ \t]+"
)

EXCESSIVE_NEWLINES_PATTERN = re.compile(
    r"\n{3,}"
)

DAGGER_BEFORE_LETTER_PATTERN = re.compile(
    r"\u2020(?=[^\W\d_])",
    flags=re.UNICODE,
)

def clean_training_text(text: str) -> str:
    """
    Repair mojibake and normalize text for a small language model.

    Paragraph breaks are preserved, while unnecessary typography and
    invisible control characters are removed.
    """

    if not isinstance(text, str):
        raise TypeError(
            "Training text must be a string."
        )

    # Repair strings such as:
    #
    #   couldnâ€™t -> couldn’t
    #   cafÃ©     -> café
    #
    repaired = fix_text(text)

    for broken_text, replacement in (
        RESIDUAL_MOJIBAKE_REPLACEMENTS.items()
    ):
        repaired = repaired.replace(
            broken_text,
            replacement,
        )

    # The source corpus frequently uses U+2020 DAGGER where a
    # closing quotation mark should be.
    #
    # When followed immediately by a letter, also restore the
    # missing space after the quotation mark.
    repaired = DAGGER_BEFORE_LETTER_PATTERN.sub(
        '" ',
        repaired,
    )

    repaired = repaired.replace(
        "\u2020",
        '"',
    )

    repaired = unicodedata.normalize(
        "NFC",
        repaired,
    )

    # Simplify punctuation so the tiny tokenizer does not have to learn
    # several visually equivalent forms.
    repaired = repaired.translate(
        TYPOGRAPHY_TRANSLATION
    )

    repaired = repaired.replace(
        "\r\n",
        "\n",
    )

    repaired = repaired.replace(
        "\r",
        "\n",
    )

    repaired = CONTROL_CHARACTER_PATTERN.sub(
        "",
        repaired,
    )

    cleaned_lines = []

    for line in repaired.split("\n"):
        cleaned_line = (
            HORIZONTAL_WHITESPACE_PATTERN
            .sub(" ", line)
            .strip()
        )

        cleaned_lines.append(cleaned_line)

    repaired = "\n".join(
        cleaned_lines
    )

    repaired = EXCESSIVE_NEWLINES_PATTERN.sub(
        "\n\n",
        repaired,
    )

    return repaired.strip()