import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from lekalm.tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    USER_TOKEN,
    load_tokenizer,
    train_byte_level_bpe_tokenizer_from_iterator,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tinystories"
    / "train.jsonl"
)

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tinystories"
    / "validation.jsonl"
)

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "lekalm_v0_tokenizer.json"
)

VOCAB_SIZE = 4096
MIN_FREQUENCY = 2


def iterate_jsonl_texts(
    path: Path,
) -> Iterator[str]:
    """Yield the text field from each valid JSONL record."""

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


def read_first_document(path: Path) -> str:
    """Read one document for tokenizer validation."""

    for text in iterate_jsonl_texts(path):
        return text

    raise ValueError(
        f"No usable documents found in {path}."
    )


def main() -> None:
    print("===== LekaLM v0 tokenizer training =====")
    print(f"Training corpus:   {TRAIN_PATH}")
    print(f"Requested vocab:   {VOCAB_SIZE:,}")
    print(f"Minimum frequency: {MIN_FREQUENCY}")
    print()

    tokenizer = (
        train_byte_level_bpe_tokenizer_from_iterator(
            texts=iterate_jsonl_texts(TRAIN_PATH),
            output_path=TOKENIZER_PATH,
            vocab_size=VOCAB_SIZE,
            min_frequency=MIN_FREQUENCY,
        )
    )

    actual_vocab_size = tokenizer.get_vocab_size()

    print()
    print("===== Training result =====")
    print(f"Saved to:          {TOKENIZER_PATH}")
    print(f"Requested vocab:   {VOCAB_SIZE:,}")
    print(f"Actual vocabulary: {actual_vocab_size:,}")

    if actual_vocab_size != VOCAB_SIZE:
        raise RuntimeError(
            "The tokenizer did not reach the requested "
            "vocabulary size. "
            f"Requested {VOCAB_SIZE:,}, "
            f"received {actual_vocab_size:,}."
        )

    print()
    print("===== Special tokens =====")

    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)

        print(
            f"{token:<18} "
            f"ID={token_id}"
        )

        if token_id is None:
            raise RuntimeError(
                f"Special token is missing: {token}"
            )

    validation_story = read_first_document(
        VALIDATION_PATH
    )

    validation_encoding = tokenizer.encode(
        validation_story,
        add_special_tokens=False,
    )

    decoded_story = tokenizer.decode(
        validation_encoding.ids,
        skip_special_tokens=False,
    )

    unknown_token_id = tokenizer.token_to_id(
        UNK_TOKEN
    )

    if unknown_token_id is None:
        raise RuntimeError(
            f"Tokenizer does not contain {UNK_TOKEN}."
        )

    unknown_token_count = (
        validation_encoding.ids.count(
            unknown_token_id
        )
    )

    print()
    print("===== Validation story round trip =====")
    print(
        f"Characters:        "
        f"{len(validation_story):,}"
    )
    print(
        f"Tokens:            "
        f"{len(validation_encoding.ids):,}"
    )
    print(
        f"Characters/token:  "
        f"{len(validation_story) / len(validation_encoding.ids):.2f}"
    )
    print(
        f"Unknown tokens:    "
        f"{unknown_token_count}"
    )

    print()
    print("Original preview:")
    print(repr(validation_story[:500]))

    print()
    print("Decoded preview:")
    print(repr(decoded_story[:500]))

    if decoded_story != validation_story:
        raise RuntimeError(
            "Decoded validation text does not match "
            "the original text."
        )

    if unknown_token_count != 0:
        raise RuntimeError(
            "Byte-level tokenizer unexpectedly produced "
            f"{unknown_token_count} unknown tokens."
        )

    chat_text = (
        f"{BOS_TOKEN}"
        f"{USER_TOKEN}\n"
        "Tell me a short story about a little dog.\n"
        f"{ASSISTANT_TOKEN}\n"
        "Once there was a little dog.\n"
        f"{EOS_TOKEN}"
    )

    chat_encoding = tokenizer.encode(
        chat_text,
        add_special_tokens=False,
    )

    print()
    print("===== Chat-token check =====")
    print(f"Text: {chat_text!r}")
    print(f"IDs:  {chat_encoding.ids}")

    for required_token in (
        BOS_TOKEN,
        USER_TOKEN,
        ASSISTANT_TOKEN,
        EOS_TOKEN,
    ):
        required_token_id = tokenizer.token_to_id(
            required_token
        )

        if required_token_id not in chat_encoding.ids:
            raise RuntimeError(
                f"Encoded chat is missing "
                f"{required_token}."
            )

    reloaded_tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    reloaded_encoding = reloaded_tokenizer.encode(
        validation_story,
        add_special_tokens=False,
    )

    if reloaded_encoding.ids != validation_encoding.ids:
        raise RuntimeError(
            "Reloaded tokenizer produced different IDs."
        )

    print()
    print("All tokenizer checks passed.")
    print(
        "LekaLM v0 tokenizer is ready."
    )


if __name__ == "__main__":
    main()