import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer

from lekalm.data import BinaryNextTokenDataset
from lekalm.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "tinystories_v1"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tinystories_v1"
)

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "lekalm_v1_tokenizer.json"
)

TRAIN_INPUT_PATH = INPUT_DIRECTORY / "train.jsonl"
VALIDATION_INPUT_PATH = INPUT_DIRECTORY / "validation.jsonl"

TRAIN_OUTPUT_PATH = OUTPUT_DIRECTORY / "train.bin"
VALIDATION_OUTPUT_PATH = OUTPUT_DIRECTORY / "validation.bin"
METADATA_PATH = OUTPUT_DIRECTORY / "metadata.json"

STORAGE_DTYPE = np.dtype("<u2")
SEQUENCE_LENGTH = 256


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tokenize the cleaned TinyStories corpus "
            "with the LekaLM v1 tokenizer."
        )
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing processed v1 files.",
    )

    return parser.parse_args()


def iter_texts(path: Path) -> Iterator[str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {path}"
        )

    with path.open(
        mode="r",
        encoding="utf-8",
    ) as input_file:
        for line_number, line in enumerate(
            input_file,
            start=1,
        ):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}."
                ) from error

            text = record.get("text")

            if not isinstance(text, str):
                raise ValueError(
                    f"Invalid text on line {line_number} "
                    f"of {path}."
                )

            if not text:
                raise ValueError(
                    f"Empty text on line {line_number} "
                    f"of {path}."
                )

            yield text


def require_token_id(
    tokenizer: Tokenizer,
    token: str,
) -> int:
    token_id = tokenizer.token_to_id(token)

    if token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {token!r}."
        )

    return token_id


def tokenize_split(
    *,
    tokenizer: Tokenizer,
    input_path: Path,
    output_path: Path,
    overwrite: bool,
) -> dict[str, int | float | str]:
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

    if temporary_path.exists():
        temporary_path.unlink()

    bos_token_id = require_token_id(
        tokenizer,
        BOS_TOKEN,
    )

    eos_token_id = require_token_id(
        tokenizer,
        EOS_TOKEN,
    )

    unknown_token_id = require_token_id(
        tokenizer,
        UNK_TOKEN,
    )

    document_count = 0
    token_count = 0
    unknown_token_count = 0

    minimum_document_tokens: int | None = None
    maximum_document_tokens = 0

    minimum_token_id: int | None = None
    maximum_token_id = 0

    with temporary_path.open("wb") as output_file:
        for text in iter_texts(input_path):
            encoded_ids = tokenizer.encode(
                text,
                add_special_tokens=False,
            ).ids

            document_token_ids = [
                bos_token_id,
                *encoded_ids,
                eos_token_id,
            ]

            current_minimum_id = min(
                document_token_ids
            )

            current_maximum_id = max(
                document_token_ids
            )

            if current_maximum_id > 65_535:
                raise ValueError(
                    "A token ID does not fit in uint16: "
                    f"{current_maximum_id}"
                )

            unknown_token_count += sum(
                token_id == unknown_token_id
                for token_id in document_token_ids
            )

            document_length = len(
                document_token_ids
            )

            document_count += 1
            token_count += document_length

            if minimum_document_tokens is None:
                minimum_document_tokens = (
                    document_length
                )
            else:
                minimum_document_tokens = min(
                    minimum_document_tokens,
                    document_length,
                )

            maximum_document_tokens = max(
                maximum_document_tokens,
                document_length,
            )

            if minimum_token_id is None:
                minimum_token_id = (
                    current_minimum_id
                )
            else:
                minimum_token_id = min(
                    minimum_token_id,
                    current_minimum_id,
                )

            maximum_token_id = max(
                maximum_token_id,
                current_maximum_id,
            )

            token_array = np.asarray(
                document_token_ids,
                dtype=STORAGE_DTYPE,
            )

            token_array.tofile(
                output_file
            )

    if document_count == 0:
        temporary_path.unlink(
            missing_ok=True
        )

        raise RuntimeError(
            f"No documents were read from {input_path}."
        )

    if unknown_token_count != 0:
        temporary_path.unlink(
            missing_ok=True
        )

        raise RuntimeError(
            f"Tokenizer produced "
            f"{unknown_token_count} unknown tokens."
        )

    temporary_path.replace(
        output_path
    )

    file_size_bytes = output_path.stat().st_size

    expected_file_size = (
        token_count
        * STORAGE_DTYPE.itemsize
    )

    if file_size_bytes != expected_file_size:
        raise RuntimeError(
            "Binary file size is incorrect. "
            f"Expected={expected_file_size}, "
            f"actual={file_size_bytes}."
        )

    average_tokens = (
        token_count
        / document_count
    )

    statistics = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "documents": document_count,
        "tokens": token_count,
        "average_tokens_per_document": (
            average_tokens
        ),
        "minimum_document_tokens": (
            minimum_document_tokens or 0
        ),
        "maximum_document_tokens": (
            maximum_document_tokens
        ),
        "minimum_token_id": (
            minimum_token_id or 0
        ),
        "maximum_token_id": maximum_token_id,
        "unknown_tokens": unknown_token_count,
        "file_size_bytes": file_size_bytes,
    }

    print(f"===== {input_path.name} =====")
    print(
        f"Documents:                  "
        f"{document_count:,}"
    )
    print(
        f"Tokens including BOS/EOS:   "
        f"{token_count:,}"
    )
    print(
        f"Average tokens/document:    "
        f"{average_tokens:.2f}"
    )
    print(
        f"Minimum document tokens:    "
        f"{minimum_document_tokens:,}"
    )
    print(
        f"Maximum document tokens:    "
        f"{maximum_document_tokens:,}"
    )
    print(
        f"Token ID range:             "
        f"{minimum_token_id} to {maximum_token_id}"
    )
    print(
        f"Unknown tokens:             "
        f"{unknown_token_count}"
    )
    print(
        f"Binary file size:           "
        f"{file_size_bytes / (1024**2):.2f} MB"
    )
    print(
        f"Output:                     "
        f"{output_path}"
    )
    print()

    return statistics


def save_metadata(
    *,
    tokenizer: Tokenizer,
    train_statistics: dict,
    validation_statistics: dict,
) -> None:
    metadata = {
        "format_version": 1,
        "dataset_version": "tinystories_v1",
        "tokenizer_path": str(
            TOKENIZER_PATH
        ),
        "vocabulary_size": (
            tokenizer.get_vocab_size()
        ),
        "dtype": STORAGE_DTYPE.str,
        "sequence_length": SEQUENCE_LENGTH,
        "bos_token_id": require_token_id(
            tokenizer,
            BOS_TOKEN,
        ),
        "eos_token_id": require_token_id(
            tokenizer,
            EOS_TOKEN,
        ),
        "splits": {
            "train": train_statistics,
            "validation": (
                validation_statistics
            ),
        },
    }

    temporary_path = METADATA_PATH.with_name(
        f"{METADATA_PATH.name}.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(
        METADATA_PATH
    )


def verify_binary_datasets() -> None:
    train_dataset = BinaryNextTokenDataset(
        TRAIN_OUTPUT_PATH,
        sequence_length=SEQUENCE_LENGTH,
        stride=SEQUENCE_LENGTH,
        dtype=STORAGE_DTYPE.str,
    )

    validation_dataset = (
        BinaryNextTokenDataset(
            VALIDATION_OUTPUT_PATH,
            sequence_length=(
                SEQUENCE_LENGTH
            ),
            stride=SEQUENCE_LENGTH,
            dtype=STORAGE_DTYPE.str,
        )
    )

    train_input, train_targets = (
        train_dataset[0]
    )

    if not (
        train_input[1:]
        == train_targets[:-1]
    ).all().item():
        raise RuntimeError(
            "Train input and targets are not shifted correctly."
        )

    validation_input, validation_targets = (
        validation_dataset[0]
    )

    if not (
        validation_input[1:]
        == validation_targets[:-1]
    ).all().item():
        raise RuntimeError(
            "Validation input and targets are not "
            "shifted correctly."
        )

    print("===== Binary dataset check =====")
    print(
        f"Training examples:       "
        f"{len(train_dataset):,}"
    )
    print(
        f"Validation examples:     "
        f"{len(validation_dataset):,}"
    )
    print(
        f"Input sequence length:   "
        f"{len(train_input)}"
    )
    print(
        f"Targets shifted by one:  "
        f"True"
    )
    print()


def main() -> None:
    arguments = parse_arguments()

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            f"Tokenizer does not exist: "
            f"{TOKENIZER_PATH}"
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    vocabulary_size = (
        tokenizer.get_vocab_size()
    )

    if vocabulary_size != 4096:
        raise ValueError(
            "Unexpected tokenizer vocabulary size. "
            f"Expected=4096, actual={vocabulary_size}."
        )

    print(
        "===== Tokenizing TinyStories v1 ====="
    )
    print(
        f"Tokenizer:       {TOKENIZER_PATH}"
    )
    print(
        f"Vocabulary size: {vocabulary_size:,}"
    )
    print(
        f"Storage dtype:   {STORAGE_DTYPE.str}"
    )
    print()

    train_statistics = tokenize_split(
        tokenizer=tokenizer,
        input_path=TRAIN_INPUT_PATH,
        output_path=TRAIN_OUTPUT_PATH,
        overwrite=arguments.overwrite,
    )

    validation_statistics = tokenize_split(
        tokenizer=tokenizer,
        input_path=VALIDATION_INPUT_PATH,
        output_path=VALIDATION_OUTPUT_PATH,
        overwrite=arguments.overwrite,
    )

    save_metadata(
        tokenizer=tokenizer,
        train_statistics=train_statistics,
        validation_statistics=(
            validation_statistics
        ),
    )

    verify_binary_datasets()

    print("===== Result =====")
    print(
        f"Metadata: {METADATA_PATH}"
    )
    print(
        "TinyStories v1 is ready for training."
    )


if __name__ == "__main__":
    main()