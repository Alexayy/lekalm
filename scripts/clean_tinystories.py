import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from lekalm.text_cleaning import clean_training_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tinystories"
)

DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "tinystories_v1"
)

DATASET_FILENAMES = (
    "train.jsonl",
    "validation.jsonl",
)

MOJIBAKE_HINTS = (
    "â",
    "Ã",
    "Â",
    "�",
)

MAX_EXAMPLES = 5


@dataclass
class CleaningStatistics:
    document_count: int = 0
    changed_document_count: int = 0
    empty_document_count: int = 0

    suspicious_before_count: int = 0
    suspicious_after_count: int = 0

    characters_before: int = 0
    characters_after: int = 0


def contains_suspicious_text(
    text: str,
) -> bool:
    return any(
        hint in text
        for hint in MOJIBAKE_HINTS
    )


def shortened_example(
    text: str,
    *,
    maximum_length: int = 240,
) -> str:
    visible_text = text.replace(
        "\n",
        "\\n",
    )

    if len(visible_text) <= maximum_length:
        return visible_text

    return (
        visible_text[:maximum_length]
        + "..."
    )


def clean_jsonl_file(
    *,
    input_path: Path,
    output_path: Path,
    overwrite: bool,
) -> CleaningStatistics:
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {input_path}"
        )

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Use --overwrite to replace it."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_name(
        f"{output_path.name}.tmp"
    )

    statistics = CleaningStatistics()

    changed_examples: list[
        tuple[int, str, str]
    ] = []

    with (
        input_path.open(
            mode="r",
            encoding="utf-8",
        ) as input_file,
        temporary_path.open(
            mode="w",
            encoding="utf-8",
        ) as output_file,
    ):
        for line_number, line in enumerate(
            input_file,
            start=1,
        ):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {input_path}."
                ) from error

            original_text = record.get("text")

            if not isinstance(original_text, str):
                raise ValueError(
                    f"Missing or invalid text field on line "
                    f"{line_number} of {input_path}."
                )

            cleaned_text = clean_training_text(
                original_text
            )

            statistics.document_count += 1

            statistics.characters_before += len(
                original_text
            )

            statistics.characters_after += len(
                cleaned_text
            )

            if contains_suspicious_text(
                original_text
            ):
                statistics.suspicious_before_count += 1

            if contains_suspicious_text(
                cleaned_text
            ):
                statistics.suspicious_after_count += 1

            if cleaned_text != original_text:
                statistics.changed_document_count += 1

                if len(changed_examples) < MAX_EXAMPLES:
                    changed_examples.append(
                        (
                            line_number,
                            shortened_example(
                                original_text
                            ),
                            shortened_example(
                                cleaned_text
                            ),
                        )
                    )

            if not cleaned_text:
                statistics.empty_document_count += 1

                raise ValueError(
                    f"Cleaning produced an empty document on "
                    f"line {line_number} of {input_path}."
                )

            record["text"] = cleaned_text

            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )

            output_file.write("\n")

    temporary_path.replace(
        output_path
    )

    print(
        f"===== Cleaned {input_path.name} ====="
    )

    print(
        f"Documents:                    "
        f"{statistics.document_count:,}"
    )

    print(
        f"Changed documents:            "
        f"{statistics.changed_document_count:,}"
    )

    print(
        f"Suspicious documents before:  "
        f"{statistics.suspicious_before_count:,}"
    )

    print(
        f"Suspicious documents after:   "
        f"{statistics.suspicious_after_count:,}"
    )

    print(
        f"Characters before:            "
        f"{statistics.characters_before:,}"
    )

    print(
        f"Characters after:             "
        f"{statistics.characters_after:,}"
    )

    print(
        f"Output:                       "
        f"{output_path}"
    )

    if changed_examples:
        print()
        print("Examples:")

        for (
            line_number,
            before,
            after,
        ) in changed_examples:
            print()
            print(
                f"Line {line_number}:"
            )

            print(
                f"  Before: {before!r}"
            )

            print(
                f"  After:  {after!r}"
            )

    print()

    return statistics


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Repair and normalize the TinyStories JSONL corpus."
        )
    )

    parser.add_argument(
        "--input-directory",
        type=Path,
        default=DEFAULT_INPUT_DIRECTORY,
    )

    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing cleaned files.",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    input_directory = (
        arguments.input_directory.resolve()
    )

    output_directory = (
        arguments.output_directory.resolve()
    )

    if input_directory == output_directory:
        raise ValueError(
            "Input and output directories must be different."
        )

    print("===== TinyStories cleaning =====")
    print(
        f"Input directory:  "
        f"{input_directory}"
    )

    print(
        f"Output directory: "
        f"{output_directory}"
    )

    print()

    total_documents = 0
    total_changed_documents = 0
    total_suspicious_after = 0

    for filename in DATASET_FILENAMES:
        statistics = clean_jsonl_file(
            input_path=(
                input_directory
                / filename
            ),
            output_path=(
                output_directory
                / filename
            ),
            overwrite=arguments.overwrite,
        )

        total_documents += (
            statistics.document_count
        )

        total_changed_documents += (
            statistics.changed_document_count
        )

        total_suspicious_after += (
            statistics.suspicious_after_count
        )

    print("===== Cleaning result =====")

    print(
        f"Total documents:               "
        f"{total_documents:,}"
    )

    print(
        f"Total changed documents:       "
        f"{total_changed_documents:,}"
    )

    print(
        f"Suspicious documents remaining:"
        f" {total_suspicious_after:,}"
    )

    if total_suspicious_after == 0:
        print(
            "No selected mojibake indicators remain."
        )
    else:
        print(
            "Some suspicious text remains and should "
            "be inspected before retraining."
        )


if __name__ == "__main__":
    main()