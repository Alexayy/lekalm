import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from lekalm.tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "cleaned"
    / "tinystories_v1"
)

TRAIN_PATH = DATA_DIRECTORY / "train.jsonl"
VALIDATION_PATH = DATA_DIRECTORY / "validation.jsonl"

TOKENIZER_DIRECTORY = (
    PROJECT_ROOT
    / "tokenizer"
)

V0_TOKENIZER_PATH = (
    TOKENIZER_DIRECTORY
    / "lekalm_v0_tokenizer.json"
)

V1_TOKENIZER_PATH = (
    TOKENIZER_DIRECTORY
    / "lekalm_v1_tokenizer.json"
)

VOCABULARY_SIZE = 4096

SPECIAL_TOKENS = (
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
)

CONTEXT_LENGTH = 256


@dataclass
class TokenizerStatistics:
    document_count: int = 0
    character_count: int = 0
    token_count: int = 0
    unknown_token_count: int = 0
    round_trip_failures: int = 0

    minimum_tokens: int = 0
    maximum_tokens: int = 0
    median_tokens: float = 0.0
    percentile_95_tokens: int = 0

    documents_over_context: int = 0

    @property
    def characters_per_token(self) -> float:
        if self.token_count == 0:
            return 0.0

        return (
            self.character_count
            / self.token_count
        )

    @property
    def documents_over_context_percentage(
        self,
    ) -> float:
        if self.document_count == 0:
            return 0.0

        return (
            self.documents_over_context
            / self.document_count
            * 100.0
        )


def iter_texts(
    path: Path,
) -> Iterator[str]:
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
                    f"Invalid text field on line "
                    f"{line_number} of {path}."
                )

            if not text:
                raise ValueError(
                    f"Empty text on line {line_number} "
                    f"of {path}."
                )

            yield text


def count_documents(
    path: Path,
) -> int:
    return sum(
        1
        for _ in iter_texts(path)
    )


def verify_special_tokens(
    tokenizer: Tokenizer,
    *,
    tokenizer_name: str,
) -> None:
    for expected_id, token in enumerate(
        SPECIAL_TOKENS
    ):
        actual_id = tokenizer.token_to_id(
            token
        )

        if actual_id != expected_id:
            raise ValueError(
                f"{tokenizer_name} has unexpected ID "
                f"for {token!r}. "
                f"Expected {expected_id}, received "
                f"{actual_id}."
            )


def train_v1_tokenizer() -> Tokenizer:
    training_document_count = (
        count_documents(TRAIN_PATH)
    )

    tokenizer = Tokenizer(
        BPE(
            unk_token=UNK_TOKEN,
        )
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False,
        use_regex=True,
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCABULARY_SIZE,
        min_frequency=2,
        show_progress=True,
        special_tokens=list(
            SPECIAL_TOKENS
        ),
        initial_alphabet=ByteLevel.alphabet(),
    )

    print("===== Training LekaLM v1 tokenizer =====")
    print(f"Training file:      {TRAIN_PATH}")
    print(
        f"Training documents: "
        f"{training_document_count:,}"
    )
    print(
        f"Requested vocab:    "
        f"{VOCABULARY_SIZE:,}"
    )
    print()

    tokenizer.train_from_iterator(
        iter_texts(TRAIN_PATH),
        trainer=trainer,
        length=training_document_count,
    )

    actual_vocabulary_size = (
        tokenizer.get_vocab_size()
    )

    if actual_vocabulary_size != VOCABULARY_SIZE:
        raise RuntimeError(
            "Tokenizer did not reach the requested "
            "vocabulary size. "
            f"Requested={VOCABULARY_SIZE}, "
            f"actual={actual_vocabulary_size}."
        )

    verify_special_tokens(
        tokenizer,
        tokenizer_name="LekaLM v1 tokenizer",
    )

    TOKENIZER_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = (
        V1_TOKENIZER_PATH.with_name(
            f"{V1_TOKENIZER_PATH.name}.tmp"
        )
    )

    tokenizer.save(
        str(temporary_path)
    )

    temporary_path.replace(
        V1_TOKENIZER_PATH
    )

    print()
    print(
        f"Saved tokenizer:    "
        f"{V1_TOKENIZER_PATH}"
    )

    return tokenizer


def percentile_95(
    sorted_values: list[int],
) -> int:
    if not sorted_values:
        return 0

    index = math.ceil(
        0.95 * len(sorted_values)
    ) - 1

    return sorted_values[
        max(0, index)
    ]


def median(
    sorted_values: list[int],
) -> float:
    if not sorted_values:
        return 0.0

    middle = len(sorted_values) // 2

    if len(sorted_values) % 2 == 1:
        return float(
            sorted_values[middle]
        )

    return (
        sorted_values[middle - 1]
        + sorted_values[middle]
    ) / 2.0


def evaluate_tokenizer(
    *,
    tokenizer: Tokenizer,
    path: Path,
) -> TokenizerStatistics:
    unknown_token_id = tokenizer.token_to_id(
        UNK_TOKEN
    )

    if unknown_token_id is None:
        raise ValueError(
            "Tokenizer does not contain the unknown token."
        )

    token_lengths: list[int] = []

    statistics = TokenizerStatistics()

    first_round_trip_failure: tuple[
        str,
        str,
    ] | None = None

    for text in iter_texts(path):
        encoding = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        token_ids = encoding.ids
        token_count = len(token_ids)

        decoded_text = tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
        )

        statistics.document_count += 1
        statistics.character_count += len(text)
        statistics.token_count += token_count

        statistics.unknown_token_count += sum(
            token_id == unknown_token_id
            for token_id in token_ids
        )

        if token_count > CONTEXT_LENGTH:
            statistics.documents_over_context += 1

        if decoded_text != text:
            statistics.round_trip_failures += 1

            if first_round_trip_failure is None:
                first_round_trip_failure = (
                    text,
                    decoded_text,
                )

        token_lengths.append(
            token_count
        )

    token_lengths.sort()

    if token_lengths:
        statistics.minimum_tokens = (
            token_lengths[0]
        )

        statistics.maximum_tokens = (
            token_lengths[-1]
        )

        statistics.median_tokens = median(
            token_lengths
        )

        statistics.percentile_95_tokens = (
            percentile_95(token_lengths)
        )

    if first_round_trip_failure is not None:
        original, decoded = (
            first_round_trip_failure
        )

        print()
        print("First round-trip failure:")
        print(f"Original: {original!r}")
        print(f"Decoded:  {decoded!r}")

    return statistics


def print_statistics(
    *,
    tokenizer_name: str,
    split_name: str,
    statistics: TokenizerStatistics,
) -> None:
    print(
        f"===== {tokenizer_name}: "
        f"{split_name} ====="
    )

    print(
        f"Documents:                 "
        f"{statistics.document_count:,}"
    )

    print(
        f"Characters:                "
        f"{statistics.character_count:,}"
    )

    print(
        f"Tokens:                    "
        f"{statistics.token_count:,}"
    )

    print(
        f"Characters per token:      "
        f"{statistics.characters_per_token:.4f}"
    )

    print(
        f"Minimum tokens/document:   "
        f"{statistics.minimum_tokens:,}"
    )

    print(
        f"Median tokens/document:    "
        f"{statistics.median_tokens:.1f}"
    )

    print(
        f"95th percentile:           "
        f"{statistics.percentile_95_tokens:,}"
    )

    print(
        f"Maximum tokens/document:   "
        f"{statistics.maximum_tokens:,}"
    )

    print(
        f"Documents over 256 tokens: "
        f"{statistics.documents_over_context:,} "
        f"({statistics.documents_over_context_percentage:.2f}%)"
    )

    print(
        f"Unknown tokens:            "
        f"{statistics.unknown_token_count:,}"
    )

    print(
        f"Round-trip failures:       "
        f"{statistics.round_trip_failures:,}"
    )

    print()


def print_comparison(
    *,
    split_name: str,
    v0: TokenizerStatistics,
    v1: TokenizerStatistics,
) -> None:
    token_difference = (
        v1.token_count
        - v0.token_count
    )

    token_difference_percentage = (
        token_difference
        / v0.token_count
        * 100.0
    )

    efficiency_difference = (
        v1.characters_per_token
        - v0.characters_per_token
    )

    print(
        f"===== Comparison: "
        f"{split_name} ====="
    )

    print(
        f"v0 tokens:                 "
        f"{v0.token_count:,}"
    )

    print(
        f"v1 tokens:                 "
        f"{v1.token_count:,}"
    )

    print(
        f"Token difference:          "
        f"{token_difference:+,} "
        f"({token_difference_percentage:+.3f}%)"
    )

    print(
        f"Chars/token difference:    "
        f"{efficiency_difference:+.4f}"
    )

    print(
        f"v0 documents over context: "
        f"{v0.documents_over_context:,}"
    )

    print(
        f"v1 documents over context: "
        f"{v1.documents_over_context:,}"
    )

    print()


def print_special_token_ids(
    *,
    tokenizer_name: str,
    tokenizer: Tokenizer,
) -> None:
    print(
        f"===== {tokenizer_name} "
        f"special token IDs ====="
    )

    for token in SPECIAL_TOKENS:
        print(
            f"{token!r:<20} "
            f"{tokenizer.token_to_id(token)}"
        )

    print()


def test_known_strings(
    *,
    v0_tokenizer: Tokenizer,
    v1_tokenizer: Tokenizer,
) -> None:
    test_strings = (
        'She said, "I can\'t visit the café."',
        '"¡Mira mi muñeca, es bonita y suave!"',
        "The dragon was afraid because it saw a bird.",
        "Once upon a time, there was a little dog named Max.",
    )

    print("===== Known-string comparison =====")
    print()

    for text in test_strings:
        v0_encoding = v0_tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        v1_encoding = v1_tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        v0_decoded = v0_tokenizer.decode(
            v0_encoding.ids,
            skip_special_tokens=False,
        )

        v1_decoded = v1_tokenizer.decode(
            v1_encoding.ids,
            skip_special_tokens=False,
        )

        print(f"Text:      {text!r}")
        print(
            f"v0 tokens: {len(v0_encoding.ids)}"
        )
        print(
            f"v1 tokens: {len(v1_encoding.ids)}"
        )
        print(
            f"v0 exact:  {v0_decoded == text}"
        )
        print(
            f"v1 exact:  {v1_decoded == text}"
        )
        print()


def main() -> None:
    if not V0_TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            f"v0 tokenizer does not exist: "
            f"{V0_TOKENIZER_PATH}"
        )

    v0_tokenizer = Tokenizer.from_file(
        str(V0_TOKENIZER_PATH)
    )

    verify_special_tokens(
        v0_tokenizer,
        tokenizer_name="LekaLM v0 tokenizer",
    )

    v1_tokenizer = train_v1_tokenizer()

    print()
    print_special_token_ids(
        tokenizer_name="LekaLM v0",
        tokenizer=v0_tokenizer,
    )

    print_special_token_ids(
        tokenizer_name="LekaLM v1",
        tokenizer=v1_tokenizer,
    )

    results: dict[
        str,
        tuple[
            TokenizerStatistics,
            TokenizerStatistics,
        ],
    ] = {}

    for split_name, path in (
        ("train", TRAIN_PATH),
        ("validation", VALIDATION_PATH),
    ):
        print(
            f"Evaluating {split_name} split..."
        )

        v0_statistics = evaluate_tokenizer(
            tokenizer=v0_tokenizer,
            path=path,
        )

        v1_statistics = evaluate_tokenizer(
            tokenizer=v1_tokenizer,
            path=path,
        )

        results[split_name] = (
            v0_statistics,
            v1_statistics,
        )

        print_statistics(
            tokenizer_name="LekaLM v0",
            split_name=split_name,
            statistics=v0_statistics,
        )

        print_statistics(
            tokenizer_name="LekaLM v1",
            split_name=split_name,
            statistics=v1_statistics,
        )

        print_comparison(
            split_name=split_name,
            v0=v0_statistics,
            v1=v1_statistics,
        )

    test_known_strings(
        v0_tokenizer=v0_tokenizer,
        v1_tokenizer=v1_tokenizer,
    )

    for split_name, (
        v0_statistics,
        v1_statistics,
    ) in results.items():
        if v0_statistics.unknown_token_count != 0:
            raise RuntimeError(
                f"v0 produced unknown tokens on "
                f"{split_name}."
            )

        if v1_statistics.unknown_token_count != 0:
            raise RuntimeError(
                f"v1 produced unknown tokens on "
                f"{split_name}."
            )

        if v0_statistics.round_trip_failures != 0:
            raise RuntimeError(
                f"v0 failed exact round-trip on "
                f"{split_name}."
            )

        if v1_statistics.round_trip_failures != 0:
            raise RuntimeError(
                f"v1 failed exact round-trip on "
                f"{split_name}."
            )

    print("===== Result =====")
    print(
        f"LekaLM v1 tokenizer saved to: "
        f"{V1_TOKENIZER_PATH}"
    )
    print(
        "Both tokenizers produced zero unknown tokens "
        "and exact text round-trips."
    )


if __name__ == "__main__":
    main()