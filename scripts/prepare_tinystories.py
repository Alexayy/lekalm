import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tinystories"
)

TRAIN_PATH = OUTPUT_DIRECTORY / "train.jsonl"
VALIDATION_PATH = OUTPUT_DIRECTORY / "validation.jsonl"

DATASET_NAME = "roneneldan/TinyStories"

TRAIN_STORIES = 10_000
VALIDATION_STORIES = 1_000

SHUFFLE_BUFFER_SIZE = 10_000
RANDOM_SEED = 1337


def extract_text(row: dict[str, Any]) -> str | None:
    """Extract and clean one story from a dataset row."""

    text = row.get("text")

    if not isinstance(text, str):
        return None

    text = text.strip()

    if not text:
        return None

    return text


def write_subset(
    *,
    split: str,
    output_path: Path,
    story_limit: int,
    seed: int,
) -> None:
    """
    Stream one TinyStories split and save a limited local JSONL subset.

    Each output line contains one complete story:

        {"text": "Once upon a time..."}
    """

    if story_limit <= 0:
        raise ValueError(
            "story_limit must be greater than zero."
        )

    print(f"Opening remote split: {split}")

    dataset = load_dataset(
        DATASET_NAME,
        split=split,
        streaming=True,
    )

    dataset = dataset.shuffle(
        seed=seed,
        buffer_size=SHUFFLE_BUFFER_SIZE,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    story_count = 0
    total_characters = 0
    shortest_story = None
    longest_story = 0
    first_story = None

    with output_path.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        for row in dataset:
            text = extract_text(row)

            if text is None:
                continue

            record = {
                "text": text,
            }

            json.dump(
                record,
                output_file,
                ensure_ascii=False,
            )

            output_file.write("\n")

            character_count = len(text)

            story_count += 1
            total_characters += character_count

            if shortest_story is None:
                shortest_story = character_count
            else:
                shortest_story = min(
                    shortest_story,
                    character_count,
                )

            longest_story = max(
                longest_story,
                character_count,
            )

            if first_story is None:
                first_story = text

            if story_count % 1_000 == 0:
                print(
                    f"{split}: "
                    f"{story_count:,}/{story_limit:,} stories"
                )

            if story_count >= story_limit:
                break

    if story_count != story_limit:
        raise RuntimeError(
            f"Expected {story_limit:,} stories from {split}, "
            f"but only wrote {story_count:,}."
        )

    average_characters = (
        total_characters / story_count
    )

    file_size_mb = (
        output_path.stat().st_size
        / (1024**2)
    )

    print()
    print(f"===== Saved {split} subset =====")
    print(f"Path:                {output_path}")
    print(f"Stories:             {story_count:,}")
    print(f"File size:           {file_size_mb:.2f} MB")
    print(f"Average characters:  {average_characters:.2f}")
    print(f"Shortest story:      {shortest_story}")
    print(f"Longest story:       {longest_story}")

    if first_story is not None:
        preview = first_story[:500]

        print()
        print("First story preview:")
        print(repr(preview))

    print()


def validate_jsonl(
    *,
    path: Path,
    expected_documents: int,
) -> None:
    """Read the produced file and verify its basic structure."""

    document_count = 0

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

            if not isinstance(text, str) or not text:
                raise ValueError(
                    f"Invalid document on line {line_number} "
                    f"of {path}."
                )

            document_count += 1

    if document_count != expected_documents:
        raise RuntimeError(
            f"Expected {expected_documents:,} documents in "
            f"{path}, found {document_count:,}."
        )

    print(
        f"Validated {document_count:,} documents: "
        f"{path}"
    )


def main() -> None:
    print("===== TinyStories subset preparation =====")
    print(f"Dataset:           {DATASET_NAME}")
    print(f"Training stories:  {TRAIN_STORIES:,}")
    print(f"Validation stories:{VALIDATION_STORIES:>7,}")
    print()

    write_subset(
        split="train",
        output_path=TRAIN_PATH,
        story_limit=TRAIN_STORIES,
        seed=RANDOM_SEED,
    )

    write_subset(
        split="validation",
        output_path=VALIDATION_PATH,
        story_limit=VALIDATION_STORIES,
        seed=RANDOM_SEED + 1,
    )

    print("===== Validating local files =====")

    validate_jsonl(
        path=TRAIN_PATH,
        expected_documents=TRAIN_STORIES,
    )

    validate_jsonl(
        path=VALIDATION_PATH,
        expected_documents=VALIDATION_STORIES,
    )

    print()
    print("TinyStories pilot corpus is ready.")


if __name__ == "__main__":
    main()