from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers import decoders
from tokenizers import models
from tokenizers import pre_tokenizers
from tokenizers import trainers


PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"


SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
]


def train_byte_level_bpe_tokenizer(
    corpus_paths: list[Path],
    output_path: Path,
    *,
    vocab_size: int,
    min_frequency: int = 2,
) -> Tokenizer:
    """
    Train a byte-level BPE tokenizer from text files and save it as JSON.

    Args:
        corpus_paths:
            Text files used to learn the vocabulary and merge rules.

        output_path:
            Location where tokenizer.json will be saved.

        vocab_size:
            Maximum number of normal and special tokens.

        min_frequency:
            Minimum number of times a pair must appear before BPE may
            merge it into a larger token.
    """

    if not corpus_paths:
        raise ValueError("At least one corpus file is required.")

    missing_paths = [
        path
        for path in corpus_paths
        if not path.is_file()
    ]

    if missing_paths:
        formatted_paths = ", ".join(
            str(path)
            for path in missing_paths
        )

        raise FileNotFoundError(
            f"Corpus files do not exist: {formatted_paths}"
        )

    minimum_byte_level_vocabulary = (
        len(pre_tokenizers.ByteLevel.alphabet())
        + len(SPECIAL_TOKENS)
    )

    if vocab_size < minimum_byte_level_vocabulary:
        raise ValueError(
            "vocab_size is too small for the byte-level alphabet "
            "and special tokens. "
            f"Minimum: {minimum_byte_level_vocabulary}, "
            f"received: {vocab_size}."
        )

    tokenizer = Tokenizer(
        models.BPE(
            unk_token=UNK_TOKEN,
        )
    )

    tokenizer.pre_tokenizer = (
        pre_tokenizers.ByteLevel(
            add_prefix_space=False,
        )
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=(
            pre_tokenizers.ByteLevel.alphabet()
        ),
        show_progress=True,
    )

    tokenizer.train(
        files=[
            str(path)
            for path in corpus_paths
        ],
        trainer=trainer,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer.save(str(output_path))

    return tokenizer

def train_byte_level_bpe_tokenizer_from_iterator(
    texts: Iterable[str],
    output_path: Path,
    *,
    vocab_size: int,
    min_frequency: int = 2,
) -> Tokenizer:
    """
    Train a byte-level BPE tokenizer from an iterable of text documents.

    This is useful for JSONL datasets where each document must first
    be extracted from a JSON object.
    """

    minimum_byte_level_vocabulary = (
        len(pre_tokenizers.ByteLevel.alphabet())
        + len(SPECIAL_TOKENS)
    )

    if vocab_size < minimum_byte_level_vocabulary:
        raise ValueError(
            "vocab_size is too small for the byte-level alphabet "
            "and special tokens. "
            f"Minimum: {minimum_byte_level_vocabulary}, "
            f"received: {vocab_size}."
        )

    if min_frequency <= 0:
        raise ValueError(
            "min_frequency must be greater than zero."
        )

    tokenizer = Tokenizer(
        models.BPE(
            unk_token=UNK_TOKEN,
        )
    )

    tokenizer.pre_tokenizer = (
        pre_tokenizers.ByteLevel(
            add_prefix_space=False,
        )
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=(
            pre_tokenizers.ByteLevel.alphabet()
        ),
        show_progress=True,
    )

    tokenizer.train_from_iterator(
        texts,
        trainer=trainer,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer.save(str(output_path))

    return tokenizer

def load_tokenizer(path: Path) -> Tokenizer:
    """Load a previously trained tokenizer from a JSON file."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Tokenizer file does not exist: {path}"
        )

    return Tokenizer.from_file(str(path))