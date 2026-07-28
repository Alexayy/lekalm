import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tinystories"
)

INPUT_PATHS = [
    DATA_DIRECTORY / "train.jsonl",
    DATA_DIRECTORY / "validation.jsonl",
]

SUSPICIOUS_PATTERNS = {
    "â€™": "broken apostrophe",
    "â€œ": "broken opening quotation mark",
    "â€�": "broken closing quotation mark",
    "â€“": "broken en dash",
    "â€”": "broken em dash",
    "â€¦": "broken ellipsis",
    "Ã": "possible broken UTF-8 character",
    "Â": "possible stray encoding marker",
    "�": "Unicode replacement character",
}

MAX_SAMPLES_PER_PATTERN = 3
CONTEXT_RADIUS = 90


def extract_context(
    text: str,
    *,
    position: int,
    pattern: str,
) -> str:
    start = max(
        0,
        position - CONTEXT_RADIUS,
    )

    stop = min(
        len(text),
        position + len(pattern) + CONTEXT_RADIUS,
    )

    context = text[start:stop]

    return context.replace(
        "\n",
        "\\n",
    )


def audit_file(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file does not exist: {path}"
        )

    occurrence_counts: Counter[str] = Counter()

    samples: dict[
        str,
        list[tuple[int, str]],
    ] = defaultdict(list)

    document_count = 0
    affected_document_count = 0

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
                    f"Invalid text on line {line_number} "
                    f"of {path}."
                )

            document_count += 1
            document_is_affected = False

            for pattern in SUSPICIOUS_PATTERNS:
                count = text.count(pattern)

                if count == 0:
                    continue

                occurrence_counts[pattern] += count
                document_is_affected = True

                if (
                    len(samples[pattern])
                    < MAX_SAMPLES_PER_PATTERN
                ):
                    position = text.find(pattern)

                    samples[pattern].append(
                        (
                            line_number,
                            extract_context(
                                text,
                                position=position,
                                pattern=pattern,
                            ),
                        )
                    )

            if document_is_affected:
                affected_document_count += 1

    total_occurrences = sum(
        occurrence_counts.values()
    )

    affected_percentage = (
        affected_document_count
        / document_count
        * 100
    )

    print(f"===== Encoding audit: {path.name} =====")
    print(f"Documents:           {document_count:,}")
    print(
        f"Affected documents:  "
        f"{affected_document_count:,} "
        f"({affected_percentage:.2f}%)"
    )
    print(
        f"Suspicious matches:  "
        f"{total_occurrences:,}"
    )
    print()

    if total_occurrences == 0:
        print("No suspicious encoding patterns found.")
        print()

        return 0

    print("Pattern counts:")

    for pattern, description in (
        SUSPICIOUS_PATTERNS.items()
    ):
        count = occurrence_counts[pattern]

        if count == 0:
            continue

        print(
            f"  {pattern!r:<10} "
            f"{count:>6,}  "
            f"{description}"
        )

    print()
    print("Examples:")

    for pattern, pattern_samples in samples.items():
        print()
        print(
            f"{pattern!r}: "
            f"{SUSPICIOUS_PATTERNS[pattern]}"
        )

        for line_number, context in pattern_samples:
            print(
                f"  Line {line_number}: "
                f"{context!r}"
            )

    print()

    return total_occurrences


def main() -> None:
    print("===== TinyStories encoding audit =====")
    print()

    total_occurrences = 0

    for path in INPUT_PATHS:
        total_occurrences += audit_file(path)

    print("===== Audit result =====")
    print(
        f"Total suspicious matches: "
        f"{total_occurrences:,}"
    )

    if total_occurrences == 0:
        print(
            "The selected mojibake patterns were "
            "not found in the raw corpus."
        )
    else:
        print(
            "The raw corpus contains text that should "
            "be cleaned before training LekaLM v1."
        )


if __name__ == "__main__":
    main()