
from pathlib import Path
import numpy as np

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from lekalm.tokenizer import BOS_TOKEN, EOS_TOKEN


def encode_text_file_by_line(
    tokenizer: Tokenizer,
    path: Path,
) -> tuple[list[int], int]:
    """
    Encode every nonempty line as a separate document.

    Each document becomes:

        <|bos|> document tokens <|eos|>

    Returns:
        A single combined token stream and the number of documents.
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"Text file does not exist: {path}"
        )

    bos_token_id = tokenizer.token_to_id(BOS_TOKEN)
    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)

    if bos_token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {BOS_TOKEN}."
        )

    if eos_token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {EOS_TOKEN}."
        )

    token_ids: list[int] = []
    document_count = 0

    text = path.read_text(encoding="utf-8")

    for line in text.splitlines():
        if not line.strip():
            continue

        encoding = tokenizer.encode(
            line,
            add_special_tokens=False,
        )

        token_ids.append(bos_token_id)
        token_ids.extend(encoding.ids)
        token_ids.append(eos_token_id)

        document_count += 1

    if document_count == 0:
        raise ValueError(
            f"Text file contains no usable documents: {path}"
        )

    return token_ids, document_count


class NextTokenDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor]]
):
    """
    Split one long token stream into next-token training examples.
    """

    def __init__(
        self,
        token_ids: list[int],
        *,
        sequence_length: int,
        stride: int | None = None,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError(
                "sequence_length must be greater than zero."
            )

        if stride is None:
            stride = sequence_length

        if stride <= 0:
            raise ValueError(
                "stride must be greater than zero."
            )

        required_tokens = sequence_length + 1

        if len(token_ids) < required_tokens:
            raise ValueError(
                "The token stream is too short. "
                f"Need at least {required_tokens} tokens, "
                f"received {len(token_ids)}."
            )

        self.tokens = torch.tensor(
            token_ids,
            dtype=torch.long,
        )

        self.sequence_length = sequence_length
        self.stride = stride

        self.start_positions = range(
            0,
            len(token_ids) - sequence_length,
            stride,
        )

    def __len__(self) -> int:
        return len(self.start_positions)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.start_positions[index]
        stop = start + self.sequence_length + 1

        window = self.tokens[start:stop]

        input_ids = window[:-1]
        targets = window[1:]

        return input_ids, targets


class BinaryNextTokenDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor]]
):
    """
    Read next-token training examples from a memory-mapped binary file.

    The complete binary file remains on disk. Only the requested
    sequence window is copied into memory.
    """

    def __init__(
        self,
        path: Path,
        *,
        sequence_length: int,
        stride: int | None = None,
        dtype: str = "<u2",
    ) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"Binary token file does not exist: {path}"
            )

        if sequence_length <= 0:
            raise ValueError(
                "sequence_length must be greater than zero."
            )

        if stride is None:
            stride = sequence_length

        if stride <= 0:
            raise ValueError(
                "stride must be greater than zero."
            )

        self.path = path
        self.sequence_length = sequence_length
        self.stride = stride
        self.dtype = np.dtype(dtype)

        file_size = path.stat().st_size

        if file_size % self.dtype.itemsize != 0:
            raise ValueError(
                "Binary file size is not divisible by the "
                f"configured dtype size of "
                f"{self.dtype.itemsize} bytes."
            )

        self.tokens = np.memmap(
            path,
            dtype=self.dtype,
            mode="r",
        )

        self.token_count = int(self.tokens.size)

        required_tokens = sequence_length + 1

        if self.token_count < required_tokens:
            raise ValueError(
                "Binary token stream is too short. "
                f"Need at least {required_tokens} tokens, "
                f"received {self.token_count}."
            )

        self.example_count = (
            (
                self.token_count
                - required_tokens
            )
            // self.stride
            + 1
        )

        final_start = (
            self.example_count - 1
        ) * self.stride

        final_stop = (
            final_start
            + required_tokens
        )

        self.unused_tail_tokens = (
            self.token_count - final_stop
        )

    def __len__(self) -> int:
        return self.example_count

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError(
                f"Dataset index out of range: {index}"
            )

        start = index * self.stride

        stop = (
            start
            + self.sequence_length
            + 1
        )

        # Copy only this small window and convert uint16 to int64.
        # PyTorch Embedding expects integer indices as torch.long.
        window_array = np.array(
            self.tokens[start:stop],
            dtype=np.int64,
            copy=True,
        )

        window = torch.from_numpy(window_array)

        input_ids = window[:-1]
        targets = window[1:]

        return input_ids, targets