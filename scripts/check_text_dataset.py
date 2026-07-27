from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lekalm.data import (
    NextTokenDataset,
    encode_text_file_by_line,
)
from lekalm.tokenizer import load_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tokenizer_sanity.txt"
)

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "sanity_tokenizer.json"
)


def main() -> None:
    tokenizer = load_tokenizer(TOKENIZER_PATH)

    token_ids, document_count = (
        encode_text_file_by_line(
            tokenizer=tokenizer,
            path=CORPUS_PATH,
        )
    )

    sequence_length = 32

    dataset = NextTokenDataset(
        token_ids,
        sequence_length=sequence_length,
        stride=16,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    input_ids, targets = next(iter(data_loader))

    vocabulary_size = tokenizer.get_vocab_size()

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

    first_input_text = tokenizer.decode(
        input_ids[0].tolist(),
        skip_special_tokens=False,
    )

    first_target_text = tokenizer.decode(
        targets[0].tolist(),
        skip_special_tokens=False,
    )

    print("===== Text dataset check =====")
    print(f"Documents:          {document_count}")
    print(f"Token stream size:  {len(token_ids)}")
    print(f"Vocabulary size:    {vocabulary_size}")
    print(f"Sequence length:    {sequence_length}")
    print(f"Dataset examples:   {len(dataset)}")
    print(f"Batch shape:        {tuple(input_ids.shape)}")
    print(f"Target shape:       {tuple(targets.shape)}")
    print(f"Shift is correct:   {shift_is_correct}")
    print(f"All IDs are valid:  {all_ids_are_valid}")

    print()
    print("===== First training example =====")
    print(f"Input IDs:")
    print(input_ids[0].tolist())

    print()
    print("Target IDs:")
    print(targets[0].tolist())

    print()
    print(f"Decoded input:")
    print(repr(first_input_text))

    print()
    print(f"Decoded target:")
    print(repr(first_target_text))

    assert input_ids.shape == (
        4,
        sequence_length,
    )

    assert targets.shape == input_ids.shape
    assert input_ids.dtype == torch.long
    assert targets.dtype == torch.long
    assert shift_is_correct
    assert all_ids_are_valid

    print()
    print("All text dataset checks passed.")


if __name__ == "__main__":
    main()