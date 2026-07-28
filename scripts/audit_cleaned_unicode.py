import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "tinystories_v1"
)

INPUT_PATHS = (
    DATA_DIRECTORY / "train.jsonl",
    DATA_DIRECTORY / "validation.jsonl",
)

MAX_EXAMPLES_PER_CHARACTER = 3
CONTEXT_RADIUS = 70


def character_description(
    character: str,
) -> str:
    code_point = f"U+{ord(character):04X}"

    unicode_name = unicodedata.name(
        character,
        "<unnamed>",
    )

    category = unicodedata.category(
        character
    )

    return (
        f"{code_point} | "
        f"{category} | "
        f"{unicode_name}"
    )


def visible_context(
    text: str,
    *,
    position: int,
) -> str:
    start = max(
        0,
        position - CONTEXT_RADIUS,
    )

    end = min(
        len(text),
        position + CONTEXT_RADIUS + 1,
    )

    return (
        text[start:end]
        .replace("\n", "\\n")
    )


def requires_review(
    character: str,
) -> bool:
    """
    Letters and numbers are usually legitimate.

    Non-ASCII punctuation, symbols, separators and control
    characters should be inspected manually before training.
    """

    category = unicodedata.category(
        character
    )

    return category[0] in {
        "P",  # punctuation
        "S",  # symbols
        "Z",  # separators
        "C",  # control, formatting or invalid characters
    }


def main() -> None:
    character_counts: Counter[str] = Counter()

    document_counts: Counter[str] = Counter()

    examples: dict[
        str,
        list[tuple[str, int, str]],
    ] = defaultdict(list)

    total_documents = 0
    total_characters = 0
    non_ascii_characters = 0

    for path in INPUT_PATHS:
        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset file does not exist: {path}"
            )

        with path.open(
            mode="r",
            encoding="utf-8",
        ) as input_file:
            for line_number, line in enumerate(
                input_file,
                start=1,
            ):
                record = json.loads(line)

                text = record.get("text")

                if not isinstance(text, str):
                    raise ValueError(
                        f"Invalid text field on line "
                        f"{line_number} of {path}."
                    )

                total_documents += 1
                total_characters += len(text)

                seen_in_document: set[str] = set()

                for position, character in enumerate(
                    text
                ):
                    if ord(character) < 128:
                        continue

                    non_ascii_characters += 1
                    character_counts[character] += 1
                    seen_in_document.add(character)

                    if (
                        len(examples[character])
                        < MAX_EXAMPLES_PER_CHARACTER
                    ):
                        examples[character].append(
                            (
                                path.name,
                                line_number,
                                visible_context(
                                    text,
                                    position=position,
                                ),
                            )
                        )

                for character in seen_in_document:
                    document_counts[character] += 1

    print("===== Cleaned Unicode audit =====")
    print(f"Documents:             {total_documents:,}")
    print(f"Characters:            {total_characters:,}")
    print(
        f"Non-ASCII occurrences: "
        f"{non_ascii_characters:,}"
    )
    print(
        f"Unique non-ASCII chars:"
        f" {len(character_counts):,}"
    )
    print()

    if not character_counts:
        print(
            "The corpus contains only ASCII characters."
        )
        return

    print("===== All non-ASCII characters =====")
    print()

    for character, count in (
        character_counts.most_common()
    ):
        print(
            f"{character!r:<8} "
            f"count={count:>6,} | "
            f"documents={document_counts[character]:>5,} | "
            f"{character_description(character)}"
        )

    review_characters = [
        character
        for character in character_counts
        if requires_review(character)
    ]

    review_characters.sort(
        key=lambda character: (
            -character_counts[character],
            ord(character),
        )
    )

    print()
    print("===== Characters requiring review =====")
    print()

    if not review_characters:
        print(
            "No non-ASCII punctuation, symbols, separators "
            "or control characters remain."
        )
        return

    for character in review_characters:
        print(
            f"{character!r} | "
            f"count={character_counts[character]:,} | "
            f"{character_description(character)}"
        )

        for (
            filename,
            line_number,
            context,
        ) in examples[character]:
            print(
                f"  {filename}, line {line_number}: "
                f"{context!r}"
            )

        print()


if __name__ == "__main__":
    main()