import json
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

SUSPICIOUS_STARTS = {
    "â",
    "Ã",
    "Â",
    "�",
}

MAX_EXAMPLES_PER_FRAGMENT = 3
CONTEXT_RADIUS = 80


def fragment_at(
    text: str,
    position: int,
) -> str:
    character = text[position]

    if character == "â":
        return text[position:position + 3]

    if character in {"Ã", "Â"}:
        return text[position:position + 2]

    return character


def describe_codepoints(text: str) -> str:
    return " ".join(
        f"{character!r}=U+{ord(character):04X}"
        for character in text
    )


def visible_context(
    text: str,
    position: int,
) -> str:
    start = max(
        0,
        position - CONTEXT_RADIUS,
    )

    end = min(
        len(text),
        position + CONTEXT_RADIUS,
    )

    return (
        text[start:end]
        .replace("\n", "\\n")
    )


def inspect_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"File does not exist: {path}"
        )

    fragment_counts: Counter[str] = Counter()

    examples: dict[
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
                    f"Invalid text on line {line_number}."
                )

            document_count += 1
            document_is_affected = False

            for position, character in enumerate(text):
                if character not in SUSPICIOUS_STARTS:
                    continue

                document_is_affected = True

                fragment = fragment_at(
                    text,
                    position,
                )

                fragment_counts[fragment] += 1

                if (
                    len(examples[fragment])
                    < MAX_EXAMPLES_PER_FRAGMENT
                ):
                    examples[fragment].append(
                        (
                            line_number,
                            visible_context(
                                text,
                                position,
                            ),
                        )
                    )

            if document_is_affected:
                affected_document_count += 1

    print(f"===== {path.name} =====")
    print(f"Documents:          {document_count:,}")
    print(
        f"Affected documents: "
        f"{affected_document_count:,}"
    )
    print(
        f"Suspicious starts:  "
        f"{sum(fragment_counts.values()):,}"
    )
    print()

    if not fragment_counts:
        print("Nothing suspicious found.")
        print()
        return

    print("Most common fragments:")
    print()

    for fragment, count in fragment_counts.most_common(30):
        print(
            f"{fragment!r:<12} "
            f"{count:>6,}  "
            f"{describe_codepoints(fragment)}"
        )

        for line_number, context in examples[fragment]:
            print(
                f"    Line {line_number}: "
                f"{context!r}"
            )

        print()


def main() -> None:
    print(
        "===== Remaining encoding inspection ====="
    )
    print()

    for path in INPUT_PATHS:
        inspect_file(path)


if __name__ == "__main__":
    main()