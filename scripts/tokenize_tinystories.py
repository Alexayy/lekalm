import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from lekalm.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    load_tokenizer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tinystories"
)

PROCESSED_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tinystories"
)

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "lekalm_v0_tokenizer.json"
)

TRAIN_INPUT_PATH = RAW_DIRECTORY / "train.jsonl"
VALIDATION_INPUT_PATH = RAW_DIRECTORY / "validation.jsonl"

TRAIN_OUTPUT_PATH = PROCESSED_DIRECTORY / "train.bin"
VALIDATION_OUTPUT_PATH = PROCESSED_DIRECTORY / "validation.bin"

METADATA_PATH = PROCESSED_DIRECTORY / "metadata.json"

EXPECTED_TRAIN_DOCUMENTS = 10_000
EXPECTED_VALIDATION_DOCUMENTS = 1_000

# Little-endian unsigned 16-bit integer.
TOKEN_DTYPE = np.dtype("<u2")

# Periodically flush tokens instead of holding the entire dataset in RAM.
FLUSH_TOKEN_LIMIT = 1_000_000


def iterate_jsonl_texts(path: Path) -> Iterator[str]:
    """Yield the text field from every valid JSONL record."""

    if not path.is_file():
        raise FileNotFoundError(
            f"JSONL file does not exist: {path}"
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
                record: Any = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}."
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object on line "
                    f"{line_number} of {path}."
                )

            text = record.get("text")

            if not isinstance(text, str):
                raise ValueError(
                    f"Missing text field on line "
                    f"{line_number} of {path}."
                )

            text = text.strip()

            if text:
                yield text


def require_token_id(
    tokenizer: Tokenizer,
    token: str,
) -> int:
    """Return a special-token ID or fail clearly."""

    token_id = tokenizer.token_to_id(token)

    if token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {token}."
        )

    return token_id


def write_token_buffer(
    output_file,
    token_buffer: list[int],
) -> None:
    """Write buffered token IDs to the binary file."""

    if not token_buffer:
        return

    token_array = np.asarray(
        token_buffer,
        dtype=TOKEN_DTYPE,
    )

    token_array.tofile(output_file)
    token_buffer.clear()


def tokenize_split(
    *,
    tokenizer: Tokenizer,
    input_path: Path,
    output_path: Path,
    expected_documents: int,
) -> dict[str, int | float | str]:
    """
    Encode one JSONL split into a continuous uint16 token stream.
    """

    vocabulary_size = tokenizer.get_vocab_size()

    maximum_supported_vocabulary = (
        np.iinfo(np.uint16).max + 1
    )

    if vocabulary_size > maximum_supported_vocabulary:
        raise ValueError(
            "The tokenizer vocabulary is too large for uint16. "
            f"Maximum supported size: "
            f"{maximum_supported_vocabulary:,}. "
            f"Received: {vocabulary_size:,}."
        )

    bos_token_id = require_token_id(
        tokenizer,
        BOS_TOKEN,
    )

    eos_token_id = require_token_id(
        tokenizer,
        EOS_TOKEN,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    document_count = 0
    total_tokens = 0
    shortest_document_tokens: int | None = None
    longest_document_tokens = 0

    first_document_token_count: int | None = None

    token_buffer: list[int] = []

    print(f"Tokenizing: {input_path}")

    with output_path.open("wb") as output_file:
        for text in iterate_jsonl_texts(input_path):
            encoding = tokenizer.encode(
                text,
                add_special_tokens=False,
            )

            document_tokens = [
                bos_token_id,
                *encoding.ids,
                eos_token_id,
            ]

            document_token_count = len(document_tokens)

            if first_document_token_count is None:
                first_document_token_count = (
                    document_token_count
                )

            minimum_token_id = min(document_tokens)
            maximum_token_id = max(document_tokens)

            if minimum_token_id < 0:
                raise ValueError(
                    "Tokenizer produced a negative token ID."
                )

            if maximum_token_id >= vocabulary_size:
                raise ValueError(
                    "Tokenizer produced an ID outside its "
                    f"vocabulary: {maximum_token_id}."
                )

            token_buffer.extend(document_tokens)

            document_count += 1
            total_tokens += document_token_count

            if shortest_document_tokens is None:
                shortest_document_tokens = (
                    document_token_count
                )
            else:
                shortest_document_tokens = min(
                    shortest_document_tokens,
                    document_token_count,
                )

            longest_document_tokens = max(
                longest_document_tokens,
                document_token_count,
            )

            if len(token_buffer) >= FLUSH_TOKEN_LIMIT:
                write_token_buffer(
                    output_file,
                    token_buffer,
                )

            if document_count % 1_000 == 0:
                print(
                    f"  {document_count:,}/"
                    f"{expected_documents:,} documents | "
                    f"{total_tokens:,} tokens"
                )

        write_token_buffer(
            output_file,
            token_buffer,
        )

    if document_count != expected_documents:
        raise RuntimeError(
            f"Expected {expected_documents:,} documents, "
            f"but encoded {document_count:,}."
        )

    if first_document_token_count is None:
        raise RuntimeError(
            f"No documents were encoded from {input_path}."
        )

    expected_file_size = (
        total_tokens * TOKEN_DTYPE.itemsize
    )

    actual_file_size = output_path.stat().st_size

    if actual_file_size != expected_file_size:
        raise RuntimeError(
            "Binary file size does not match the token count. "
            f"Expected {expected_file_size:,} bytes, "
            f"received {actual_file_size:,} bytes."
        )

    stored_tokens = np.memmap(
        output_path,
        dtype=TOKEN_DTYPE,
        mode="r",
    )

    if stored_tokens.size != total_tokens:
        raise RuntimeError(
            "Stored token count does not match the "
            "recorded token count."
        )

    stored_minimum_id = int(stored_tokens.min())
    stored_maximum_id = int(stored_tokens.max())

    first_document_ids = (
        stored_tokens[:first_document_token_count]
        .astype(np.int64)
        .tolist()
    )

    first_document_preview = tokenizer.decode(
        first_document_ids,
        skip_special_tokens=False,
    )

    average_document_tokens = (
        total_tokens / document_count
    )

    file_size_mb = actual_file_size / (1024**2)

    print()
    print(f"===== Saved {input_path.stem} tokens =====")
    print(f"Output:                  {output_path}")
    print(f"Documents:               {document_count:,}")
    print(f"Tokens:                  {total_tokens:,}")
    print(
        f"Average tokens/document: "
        f"{average_document_tokens:.2f}"
    )
    print(
        f"Shortest document:       "
        f"{shortest_document_tokens:,} tokens"
    )
    print(
        f"Longest document:        "
        f"{longest_document_tokens:,} tokens"
    )
    print(f"Minimum token ID:        {stored_minimum_id}")
    print(f"Maximum token ID:        {stored_maximum_id}")
    print(f"Binary file size:        {file_size_mb:.2f} MB")

    print()
    print("First document preview:")
    print(repr(first_document_preview[:500]))
    print()

    return {
        "source_file": str(input_path),
        "binary_file": str(output_path),
        "documents": document_count,
        "tokens": total_tokens,
        "average_tokens_per_document": (
            average_document_tokens
        ),
        "shortest_document_tokens": (
            shortest_document_tokens
        ),
        "longest_document_tokens": (
            longest_document_tokens
        ),
        "minimum_token_id": stored_minimum_id,
        "maximum_token_id": stored_maximum_id,
        "file_size_bytes": actual_file_size,
    }


def main() -> None:
    tokenizer = load_tokenizer(TOKENIZER_PATH)

    vocabulary_size = tokenizer.get_vocab_size()

    print("===== TinyStories tokenization =====")
    print(f"Tokenizer:       {TOKENIZER_PATH}")
    print(f"Vocabulary:      {vocabulary_size:,}")
    print(f"Storage type:    {TOKEN_DTYPE}")
    print(
        f"Bytes per token: {TOKEN_DTYPE.itemsize}"
    )
    print()

    train_metadata = tokenize_split(
        tokenizer=tokenizer,
        input_path=TRAIN_INPUT_PATH,
        output_path=TRAIN_OUTPUT_PATH,
        expected_documents=EXPECTED_TRAIN_DOCUMENTS,
    )

    validation_metadata = tokenize_split(
        tokenizer=tokenizer,
        input_path=VALIDATION_INPUT_PATH,
        output_path=VALIDATION_OUTPUT_PATH,
        expected_documents=(
            EXPECTED_VALIDATION_DOCUMENTS
        ),
    )

    metadata = {
        "format_version": 1,
        "tokenizer_path": str(TOKENIZER_PATH),
        "vocabulary_size": vocabulary_size,
        "dtype": TOKEN_DTYPE.str,
        "bytes_per_token": TOKEN_DTYPE.itemsize,
        "special_tokens": {
            BOS_TOKEN: require_token_id(
                tokenizer,
                BOS_TOKEN,
            ),
            EOS_TOKEN: require_token_id(
                tokenizer,
                EOS_TOKEN,
            ),
        },
        "splits": {
            "train": train_metadata,
            "validation": validation_metadata,
        },
    }

    METADATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with METADATA_PATH.open(
        mode="w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            ensure_ascii=False,
            indent=2,
        )

        metadata_file.write("\n")

    print("===== Dataset metadata =====")
    print(f"Saved to: {METADATA_PATH}")
    print()
    print("TinyStories binary dataset is ready.")


if __name__ == "__main__":
    main()