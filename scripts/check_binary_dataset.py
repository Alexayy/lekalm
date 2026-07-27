import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lekalm.data import BinaryNextTokenDataset
from lekalm.tokenizer import load_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tinystories"
)

TRAIN_PATH = DATA_DIRECTORY / "train.bin"
VALIDATION_PATH = DATA_DIRECTORY / "validation.bin"
METADATA_PATH = DATA_DIRECTORY / "metadata.json"

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "lekalm_v0_tokenizer.json"
)


def main() -> None:
    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    sequence_length = 256
    dtype = metadata["dtype"]

    train_dataset = BinaryNextTokenDataset(
        TRAIN_PATH,
        sequence_length=sequence_length,
        stride=sequence_length,
        dtype=dtype,
    )

    validation_dataset = BinaryNextTokenDataset(
        VALIDATION_PATH,
        sequence_length=sequence_length,
        stride=sequence_length,
        dtype=dtype,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    input_ids, targets = next(
        iter(train_loader)
    )

    vocabulary_size = (
        tokenizer.get_vocab_size()
    )

    shift_is_correct = torch.equal(
        input_ids[:, 1:],
        targets[:, :-1],
    )

    all_ids_are_valid = (
        input_ids.min().item() >= 0
        and targets.min().item() >= 0
        and input_ids.max().item() < vocabulary_size
        and targets.max().item() < vocabulary_size
    )

    # With stride equal to sequence length, the final target
    # of one example is also the first input of the next.
    consecutive_windows_are_continuous = (
        targets[0, -1].item()
        == input_ids[1, 0].item()
    )

    decoded_input = tokenizer.decode(
        input_ids[0].tolist(),
        skip_special_tokens=False,
    )

    decoded_target = tokenizer.decode(
        targets[0].tolist(),
        skip_special_tokens=False,
    )

    expected_train_tokens = int(
        metadata["splits"]["train"]["tokens"]
    )

    expected_validation_tokens = int(
        metadata["splits"]["validation"]["tokens"]
    )

    print("===== Binary dataset check =====")
    print(f"Storage dtype:              {dtype}")
    print(f"Sequence length:            {sequence_length}")
    print(f"Vocabulary size:            {vocabulary_size:,}")
    print()

    print("===== Training split =====")
    print(
        f"Recorded tokens:            "
        f"{expected_train_tokens:,}"
    )
    print(
        f"Memory-mapped tokens:       "
        f"{train_dataset.token_count:,}"
    )
    print(
        f"Training examples:          "
        f"{len(train_dataset):,}"
    )
    print(
        f"Unused tail tokens:         "
        f"{train_dataset.unused_tail_tokens:,}"
    )

    print()
    print("===== Validation split =====")
    print(
        f"Recorded tokens:            "
        f"{expected_validation_tokens:,}"
    )
    print(
        f"Memory-mapped tokens:       "
        f"{validation_dataset.token_count:,}"
    )
    print(
        f"Validation examples:        "
        f"{len(validation_dataset):,}"
    )
    print(
        f"Unused tail tokens:         "
        f"{validation_dataset.unused_tail_tokens:,}"
    )

    print()
    print("===== First batch =====")
    print(
        f"Input shape:                "
        f"{tuple(input_ids.shape)}"
    )
    print(
        f"Target shape:               "
        f"{tuple(targets.shape)}"
    )
    print(
        f"Input dtype:                "
        f"{input_ids.dtype}"
    )
    print(
        f"Shift is correct:           "
        f"{shift_is_correct}"
    )
    print(
        f"All IDs are valid:          "
        f"{all_ids_are_valid}"
    )
    print(
        f"Windows are continuous:     "
        f"{consecutive_windows_are_continuous}"
    )

    print()
    print("===== Decoded first example =====")
    print("Input:")
    print(repr(decoded_input[:800]))

    print()
    print("Target:")
    print(repr(decoded_target[:800]))

    assert train_dataset.token_count == (
        expected_train_tokens
    )

    assert validation_dataset.token_count == (
        expected_validation_tokens
    )

    assert input_ids.shape == (
        4,
        sequence_length,
    )

    assert targets.shape == input_ids.shape
    assert input_ids.dtype == torch.long
    assert targets.dtype == torch.long
    assert shift_is_correct
    assert all_ids_are_valid
    assert consecutive_windows_are_continuous

    print()
    print("All binary dataset checks passed.")


if __name__ == "__main__":
    main()