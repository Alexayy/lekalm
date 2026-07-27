import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from lekalm.config import ModelConfig
from lekalm.data import BinaryNextTokenDataset
from lekalm.model import LekaLM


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

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "tinystories_smoke.pt"
)


BATCH_SIZE = 4
MAX_TRAINING_STEPS = 100
VALIDATION_BATCHES = 20

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
MAX_GRADIENT_NORM = 1.0

RANDOM_SEED = 1337


def count_parameters(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


@torch.no_grad()
def evaluate(
    *,
    model: LekaLM,
    data_loader: DataLoader,
    device: torch.device,
    maximum_batches: int,
) -> float:
    """Calculate average loss over a limited validation subset."""

    model.eval()

    total_loss = 0.0
    evaluated_batches = 0

    for input_ids, targets in data_loader:
        input_ids = input_ids.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        _, loss = model(
            input_ids=input_ids,
            targets=targets,
        )

        if loss is None:
            raise RuntimeError(
                "Model did not return validation loss."
            )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Validation loss is not finite."
            )

        total_loss += loss.item()
        evaluated_batches += 1

        if evaluated_batches >= maximum_batches:
            break

    if evaluated_batches == 0:
        raise RuntimeError(
            "No validation batches were evaluated."
        )

    return total_loss / evaluated_batches


def main() -> None:
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    vocabulary_size = int(
        metadata["vocabulary_size"]
    )

    storage_dtype = metadata["dtype"]

    config = ModelConfig(
        vocab_size=vocabulary_size,
        max_seq_len=256,
        dropout=0.1,
    )

    train_dataset = BinaryNextTokenDataset(
        TRAIN_PATH,
        sequence_length=config.max_seq_len,
        stride=config.max_seq_len,
        dtype=storage_dtype,
    )

    validation_dataset = BinaryNextTokenDataset(
        VALIDATION_PATH,
        sequence_length=config.max_seq_len,
        stride=config.max_seq_len,
        dtype=storage_dtype,
    )

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(RANDOM_SEED)

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=shuffle_generator,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = LekaLM(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )

    print("===== TinyStories smoke training =====")
    print(f"Device:                  {device}")
    print(f"Model parameters:        {count_parameters(model):,}")
    print(f"Vocabulary size:         {config.vocab_size:,}")
    print(f"Sequence length:         {config.max_seq_len}")
    print(f"Batch size:              {BATCH_SIZE}")
    print(f"Tokens per batch:        {BATCH_SIZE * config.max_seq_len:,}")
    print(f"Training examples:       {len(train_dataset):,}")
    print(f"Validation examples:     {len(validation_dataset):,}")
    print(f"Maximum training steps:  {MAX_TRAINING_STEPS}")
    print()

    print("Calculating initial validation loss...")

    initial_validation_loss = evaluate(
        model=model,
        data_loader=validation_loader,
        device=device,
        maximum_batches=VALIDATION_BATCHES,
    )

    print(
        f"Initial validation loss: "
        f"{initial_validation_loss:.6f}"
    )
    print()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()

    started_at = time.perf_counter()
    processed_tokens = 0
    final_training_loss = float("inf")
    completed_steps = 0

    for step, (input_ids, targets) in enumerate(
        train_loader,
        start=1,
    ):
        if step > MAX_TRAINING_STEPS:
            break

        input_ids = input_ids.to(
            device,
            non_blocking=True,
        )

        targets = targets.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(
            input_ids=input_ids,
            targets=targets,
        )

        if loss is None:
            raise RuntimeError(
                "Model did not return training loss."
            )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Loss became non-finite at step {step}: "
                f"{loss.item()}"
            )

        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRADIENT_NORM,
        )

        optimizer.step()

        completed_steps = step
        final_training_loss = loss.item()
        processed_tokens += input_ids.numel()

        if step == 1 or step % 10 == 0:
            elapsed_seconds = (
                time.perf_counter() - started_at
            )

            tokens_per_second = (
                processed_tokens / elapsed_seconds
            )

            print(
                f"Step {step:>3}/{MAX_TRAINING_STEPS} | "
                f"loss={loss.item():.6f} | "
                f"grad_norm={float(gradient_norm):.4f} | "
                f"tokens/s={tokens_per_second:,.0f}"
            )

    elapsed_seconds = time.perf_counter() - started_at

    print()
    print("Calculating final validation loss...")

    final_validation_loss = evaluate(
        model=model,
        data_loader=validation_loader,
        device=device,
        maximum_batches=VALIDATION_BATCHES,
    )

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_config": asdict(config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "completed_steps": completed_steps,
            "training_loss": final_training_loss,
            "initial_validation_loss": (
                initial_validation_loss
            ),
            "final_validation_loss": (
                final_validation_loss
            ),
            "processed_tokens": processed_tokens,
        },
        CHECKPOINT_PATH,
    )

    print()
    print("===== Smoke-test result =====")
    print(
        f"Completed steps:          "
        f"{completed_steps}"
    )
    print(
        f"Processed tokens:         "
        f"{processed_tokens:,}"
    )
    print(
        f"Elapsed time:             "
        f"{elapsed_seconds:.2f} seconds"
    )
    print(
        f"Average tokens/second:    "
        f"{processed_tokens / elapsed_seconds:,.0f}"
    )
    print(
        f"Last training loss:       "
        f"{final_training_loss:.6f}"
    )
    print(
        f"Initial validation loss:  "
        f"{initial_validation_loss:.6f}"
    )
    print(
        f"Final validation loss:    "
        f"{final_validation_loss:.6f}"
    )

    if device.type == "cuda":
        peak_memory_mb = (
            torch.cuda.max_memory_allocated(device)
            / (1024**2)
        )

        print(
            f"Peak CUDA allocation:     "
            f"{peak_memory_mb:.2f} MB"
        )

    print(f"Checkpoint:               {CHECKPOINT_PATH}")

    if final_validation_loss >= initial_validation_loss:
        raise RuntimeError(
            "Validation loss did not improve during "
            "the smoke test."
        )

    print()
    print("Validation loss improved.")
    print("The real TinyStories training path works.")


if __name__ == "__main__":
    main()