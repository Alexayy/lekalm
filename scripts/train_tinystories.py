import sys
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from lekalm.config import ModelConfig
from lekalm.data import BinaryNextTokenDataset
from lekalm.model import LekaLM
from lekalm.training import (
    TrainingConfig,
    calculate_training_layout,
    cosine_learning_rate,
    set_optimizer_learning_rate,
)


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

CHECKPOINT_DIRECTORY = (
    PROJECT_ROOT
    / "checkpoints"
    / "tinystories_v0"
)

LATEST_CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY
    / "latest.pt"
)

BEST_CHECKPOINT_PATH = (
    CHECKPOINT_DIRECTORY
    / "best.pt"
)

HISTORY_PATH = (
    CHECKPOINT_DIRECTORY
    / "history.json"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LekaLM v0 on TinyStories."
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from checkpoints/tinystories_v0/latest.pt.",
    )

    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help=(
            "Stop after this epoch while preserving the full "
            "10-epoch learning-rate schedule."
        ),
    )

    return parser.parse_args()


def count_parameters(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours > 0:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"

    if minutes > 0:
        return f"{minutes}m {seconds:02d}s"

    return f"{seconds}s"


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset metadata does not exist: {METADATA_PATH}"
        )

    return json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )


def create_optimizer(
    model: LekaLM,
    config: TrainingConfig,
) -> torch.optim.AdamW:
    """
    Apply weight decay to matrices, but not to biases or LayerNorm vectors.
    """

    decay_parameters: list[nn.Parameter] = []
    no_decay_parameters: list[nn.Parameter] = []

    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue

        if parameter.ndim >= 2:
            decay_parameters.append(parameter)
        else:
            no_decay_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": decay_parameters,
                "weight_decay": config.weight_decay,
            },
            {
                "params": no_decay_parameters,
                "weight_decay": 0.0,
            },
        ],
        lr=config.peak_learning_rate,
        betas=(0.9, 0.95),
    )

    return optimizer


def create_train_loader(
    *,
    dataset: BinaryNextTokenDataset,
    training_config: TrainingConfig,
    epoch: int,
    pin_memory: bool,
) -> DataLoader:
    """
    Create deterministic but different shuffling for every epoch.
    """

    generator = torch.Generator()
    generator.manual_seed(
        training_config.random_seed + epoch
    )

    return DataLoader(
        dataset,
        batch_size=training_config.micro_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=True,
    )


@torch.no_grad()
def evaluate(
    *,
    model: LekaLM,
    data_loader: DataLoader,
    device: torch.device,
    maximum_batches: int,
    amp_enabled: bool,
    autocast_dtype: torch.dtype,
) -> float:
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

        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=amp_enabled,
        ):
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


def atomic_torch_save(
    payload: dict[str, Any],
    path: Path,
) -> None:
    """
    Write to a temporary file first, then replace the destination.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(
        f"{path.name}.tmp"
    )

    torch.save(
        payload,
        temporary_path,
    )

    temporary_path.replace(path)


def atomic_json_save(
    payload: Any,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(
        f"{path.name}.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(path)


def save_latest_checkpoint(
    *,
    model: LekaLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    completed_epoch: int,
    global_update_step: int,
    processed_tokens: int,
    training_loss: float,
    validation_loss: float,
    best_validation_loss: float,
    device: torch.device,
) -> None:
    payload = {
        "format_version": 1,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "completed_epoch": completed_epoch,
        "global_update_step": global_update_step,
        "processed_tokens": processed_tokens,
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "best_validation_loss": best_validation_loss,
        "tokenizer_path": str(TOKENIZER_PATH),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all()
            if device.type == "cuda"
            else None
        ),
    }

    atomic_torch_save(
        payload,
        LATEST_CHECKPOINT_PATH,
    )


def save_best_checkpoint(
    *,
    model: LekaLM,
    model_config: ModelConfig,
    completed_epoch: int,
    global_update_step: int,
    validation_loss: float,
) -> None:
    """
    Best checkpoint only needs model weights for later generation.

    It does not need optimizer state, so it is smaller than latest.pt.
    """

    payload = {
        "format_version": 1,
        "model_config": asdict(model_config),
        "model_state_dict": model.state_dict(),
        "completed_epoch": completed_epoch,
        "global_update_step": global_update_step,
        "validation_loss": validation_loss,
        "tokenizer_path": str(TOKENIZER_PATH),
    }

    atomic_torch_save(
        payload,
        BEST_CHECKPOINT_PATH,
    )


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_PATH.is_file():
        return []

    history = json.loads(
        HISTORY_PATH.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(history, list):
        raise ValueError(
            f"Invalid training history: {HISTORY_PATH}"
        )

    return history


def restore_latest_checkpoint(
    *,
    model: LekaLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    device: torch.device,
) -> dict[str, Any]:
    if not LATEST_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            "Cannot resume because the latest checkpoint "
            f"does not exist: {LATEST_CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        LATEST_CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    saved_model_config = ModelConfig(
        **checkpoint["model_config"]
    )

    saved_training_config = TrainingConfig(
        **checkpoint["training_config"]
    )

    if saved_model_config != model_config:
        raise ValueError(
            "The checkpoint model configuration differs "
            "from the current configuration."
        )

    if saved_training_config != training_config:
        raise ValueError(
            "The checkpoint training configuration differs "
            "from the current configuration."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    cpu_rng_state = checkpoint[
        "cpu_rng_state"
    ]

    if not isinstance(cpu_rng_state, torch.Tensor):
        raise TypeError(
            "Checkpoint CPU RNG state is not a tensor."
        )

    # map_location=device may have moved this state to CUDA.
    # The CPU RNG generator requires a CPU ByteTensor.
    torch.set_rng_state(
        cpu_rng_state.detach().cpu()
    )

    cuda_rng_state_all = checkpoint.get(
        "cuda_rng_state_all"
    )

    if (
            device.type == "cuda"
            and cuda_rng_state_all is not None
    ):
        normalized_cuda_rng_states = [
            state.detach().cpu()
            for state in cuda_rng_state_all
        ]

        torch.cuda.set_rng_state_all(
            normalized_cuda_rng_states
        )

    return checkpoint


def main() -> None:
    arguments = parse_arguments()

    torch.manual_seed(1337)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    metadata = load_metadata()

    vocabulary_size = int(
        metadata["vocabulary_size"]
    )

    storage_dtype = str(
        metadata["dtype"]
    )

    model_config = ModelConfig(
        vocab_size=vocabulary_size,
        max_seq_len=256,
        dropout=0.1,
    )

    training_config = TrainingConfig()

    train_dataset = BinaryNextTokenDataset(
        TRAIN_PATH,
        sequence_length=model_config.max_seq_len,
        stride=model_config.max_seq_len,
        dtype=storage_dtype,
    )

    validation_dataset = BinaryNextTokenDataset(
        VALIDATION_PATH,
        sequence_length=model_config.max_seq_len,
        stride=model_config.max_seq_len,
        dtype=storage_dtype,
    )

    layout = calculate_training_layout(
        dataset_examples=len(train_dataset),
        sequence_length=model_config.max_seq_len,
        config=training_config,
    )

    total_update_steps = int(
        layout["total_optimizer_updates"]
    )

    pin_memory = device.type == "cuda"

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=training_config.micro_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = LekaLM(model_config).to(device)

    optimizer = create_optimizer(
        model,
        training_config,
    )

    amp_enabled = (
        training_config.use_amp
        and device.type == "cuda"
    )

    autocast_dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.bfloat16
    )

    scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_enabled,
    )

    start_epoch = 1
    global_update_step = 0
    processed_tokens = 0
    best_validation_loss = float("inf")

    history = load_history()

    if arguments.resume:
        checkpoint = restore_latest_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            model_config=model_config,
            training_config=training_config,
            device=device,
        )

        completed_epoch = int(
            checkpoint["completed_epoch"]
        )

        start_epoch = completed_epoch + 1

        global_update_step = int(
            checkpoint["global_update_step"]
        )

        processed_tokens = int(
            checkpoint["processed_tokens"]
        )

        best_validation_loss = float(
            checkpoint["best_validation_loss"]
        )

        print("===== Resumed training =====")
        print(
            f"Checkpoint:              "
            f"{LATEST_CHECKPOINT_PATH}"
        )
        print(
            f"Completed epoch:         "
            f"{completed_epoch}"
        )
        print(
            f"Next epoch:              "
            f"{start_epoch}"
        )
        print(
            f"Global update step:      "
            f"{global_update_step:,}"
        )
        print(
            f"Best validation loss:    "
            f"{best_validation_loss:.6f}"
        )
        print()

    elif LATEST_CHECKPOINT_PATH.exists():
        raise FileExistsError(
            "A latest checkpoint already exists. "
            "Use --resume to continue it, or manually remove "
            f"{CHECKPOINT_DIRECTORY} to start over."
        )

    final_requested_epoch = (
        arguments.stop_after_epoch
        if arguments.stop_after_epoch is not None
        else training_config.epochs
    )

    if final_requested_epoch <= 0:
        raise ValueError(
            "--stop-after-epoch must be positive."
        )

    if final_requested_epoch > training_config.epochs:
        raise ValueError(
            "--stop-after-epoch cannot exceed the configured "
            f"{training_config.epochs} epochs."
        )

    if start_epoch > training_config.epochs:
        print(
            "Training is already complete according to "
            "the latest checkpoint."
        )
        return

    if final_requested_epoch < start_epoch:
        print(
            f"Epoch {final_requested_epoch} has already "
            "been completed."
        )
        return

    print("===== LekaLM TinyStories training =====")
    print(f"Device:                       {device}")
    print(f"AMP enabled:                  {amp_enabled}")
    print(f"AMP dtype:                    {autocast_dtype}")
    print(
        f"Model parameters:             "
        f"{count_parameters(model):,}"
    )
    print(
        f"Training examples:            "
        f"{len(train_dataset):,}"
    )
    print(
        f"Validation examples:          "
        f"{len(validation_dataset):,}"
    )
    print(
        f"Sequence length:              "
        f"{model_config.max_seq_len}"
    )
    print(
        f"Micro batch size:             "
        f"{training_config.micro_batch_size}"
    )
    print(
        f"Gradient accumulation:        "
        f"{training_config.gradient_accumulation_steps}"
    )
    print(
        f"Effective batch size:         "
        f"{training_config.effective_batch_size}"
    )
    print(
        f"Tokens per optimizer update:  "
        f"{layout['tokens_per_optimizer_update']:,}"
    )
    print(
        f"Updates per epoch:            "
        f"{layout['optimizer_updates_per_epoch']:,}"
    )
    print(
        f"Total scheduled updates:      "
        f"{total_update_steps:,}"
    )
    print(
        f"Starting epoch:               "
        f"{start_epoch}"
    )
    print(
        f"Stopping after epoch:         "
        f"{final_requested_epoch}"
    )
    print()

    if not arguments.resume:
        print("Calculating initial validation loss...")

        initial_validation_loss = evaluate(
            model=model,
            data_loader=validation_loader,
            device=device,
            maximum_batches=(
                training_config.validation_batches
            ),
            amp_enabled=amp_enabled,
            autocast_dtype=autocast_dtype,
        )

        print(
            f"Initial validation loss: "
            f"{initial_validation_loss:.6f}"
        )
        print()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    session_started_at = time.perf_counter()
    session_start_update = global_update_step
    session_processed_tokens = 0

    usable_micro_batches = int(
        layout["usable_micro_batches_per_epoch"]
    )

    accumulation_steps = (
        training_config.gradient_accumulation_steps
    )

    for epoch in range(
        start_epoch,
        final_requested_epoch + 1,
    ):
        epoch_started_at = time.perf_counter()

        train_loader = create_train_loader(
            dataset=train_dataset,
            training_config=training_config,
            epoch=epoch,
            pin_memory=pin_memory,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)

        epoch_loss_sum = 0.0
        epoch_micro_batches = 0
        accumulated_update_loss = 0.0

        print(
            f"===== Epoch {epoch}/{training_config.epochs} ====="
        )

        for micro_batch_index, (
            input_ids,
            targets,
        ) in enumerate(
            train_loader,
            start=1,
        ):
            if micro_batch_index > usable_micro_batches:
                break

            input_ids = input_ids.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=amp_enabled,
            ):
                _, loss = model(
                    input_ids=input_ids,
                    targets=targets,
                )

                if loss is None:
                    raise RuntimeError(
                        "Model did not return training loss."
                    )

                loss_for_backward = (
                    loss / accumulation_steps
                )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Training loss became non-finite at "
                    f"epoch {epoch}, micro batch "
                    f"{micro_batch_index}: {loss.item()}"
                )

            scaler.scale(
                loss_for_backward
            ).backward()

            raw_loss = loss.item()

            epoch_loss_sum += raw_loss
            accumulated_update_loss += raw_loss
            epoch_micro_batches += 1

            batch_tokens = input_ids.numel()

            processed_tokens += batch_tokens
            session_processed_tokens += batch_tokens

            accumulation_complete = (
                micro_batch_index
                % accumulation_steps
                == 0
            )

            if not accumulation_complete:
                continue

            learning_rate = cosine_learning_rate(
                update_step=global_update_step,
                total_update_steps=total_update_steps,
                config=training_config,
            )

            set_optimizer_learning_rate(
                optimizer,
                learning_rate,
            )

            scaler.unscale_(optimizer)

            gradient_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=(
                        training_config.max_gradient_norm
                    ),
                )
            )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

            global_update_step += 1

            average_update_loss = (
                accumulated_update_loss
                / accumulation_steps
            )

            accumulated_update_loss = 0.0

            should_log = (
                global_update_step == 1
                or global_update_step
                % training_config.log_every_updates
                == 0
            )

            if should_log:
                session_elapsed = (
                    time.perf_counter()
                    - session_started_at
                )

                session_updates = (
                    global_update_step
                    - session_start_update
                )

                tokens_per_second = (
                    session_processed_tokens
                    / session_elapsed
                )

                remaining_updates = (
                    total_update_steps
                    - global_update_step
                )

                seconds_per_update = (
                    session_elapsed
                    / max(session_updates, 1)
                )

                estimated_remaining = (
                    remaining_updates
                    * seconds_per_update
                )

                current_scale = scaler.get_scale()

                print(
                    f"Update "
                    f"{global_update_step:>4}/"
                    f"{total_update_steps} | "
                    f"loss={average_update_loss:.4f} | "
                    f"lr={learning_rate:.8f} | "
                    f"grad={float(gradient_norm):.3f} | "
                    f"scale={current_scale:.0f} | "
                    f"tokens/s={tokens_per_second:,.0f} | "
                    f"ETA={format_duration(estimated_remaining)}"
                )

        if epoch_micro_batches == 0:
            raise RuntimeError(
                "The epoch did not process any micro batches."
            )

        average_training_loss = (
            epoch_loss_sum
            / epoch_micro_batches
        )

        print()
        print("Calculating validation loss...")

        validation_loss = evaluate(
            model=model,
            data_loader=validation_loader,
            device=device,
            maximum_batches=(
                training_config.validation_batches
            ),
            amp_enabled=amp_enabled,
            autocast_dtype=autocast_dtype,
        )

        epoch_elapsed = (
            time.perf_counter()
            - epoch_started_at
        )

        improved = (
            validation_loss
            < best_validation_loss
        )

        if improved:
            best_validation_loss = validation_loss

            save_best_checkpoint(
                model=model,
                model_config=model_config,
                completed_epoch=epoch,
                global_update_step=global_update_step,
                validation_loss=validation_loss,
            )

        save_latest_checkpoint(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            model_config=model_config,
            training_config=training_config,
            completed_epoch=epoch,
            global_update_step=global_update_step,
            processed_tokens=processed_tokens,
            training_loss=average_training_loss,
            validation_loss=validation_loss,
            best_validation_loss=best_validation_loss,
            device=device,
        )

        history_entry = {
            "epoch": epoch,
            "global_update_step": global_update_step,
            "processed_tokens": processed_tokens,
            "training_loss": average_training_loss,
            "validation_loss": validation_loss,
            "best_validation_loss": (
                best_validation_loss
            ),
            "learning_rate": (
                optimizer.param_groups[0]["lr"]
            ),
            "epoch_seconds": epoch_elapsed,
            "improved": improved,
        }

        history.append(history_entry)

        atomic_json_save(
            history,
            HISTORY_PATH,
        )

        print()
        print(f"===== Epoch {epoch} result =====")
        print(
            f"Training loss:        "
            f"{average_training_loss:.6f}"
        )
        print(
            f"Validation loss:      "
            f"{validation_loss:.6f}"
        )
        print(
            f"Best validation loss: "
            f"{best_validation_loss:.6f}"
        )
        print(
            f"Epoch time:           "
            f"{format_duration(epoch_elapsed)}"
        )
        print(
            f"New best model:       "
            f"{improved}"
        )
        print(
            f"Latest checkpoint:    "
            f"{LATEST_CHECKPOINT_PATH}"
        )

        if improved:
            print(
                f"Best checkpoint:      "
                f"{BEST_CHECKPOINT_PATH}"
            )

        if device.type == "cuda":
            peak_memory_mb = (
                torch.cuda.max_memory_allocated(device)
                / (1024**2)
            )

            print(
                f"Peak CUDA allocation: "
                f"{peak_memory_mb:.2f} MB"
            )

        print()

    session_elapsed = (
        time.perf_counter()
        - session_started_at
    )

    print("===== Training session complete =====")
    print(
        f"Completed through epoch: "
        f"{final_requested_epoch}"
    )
    print(
        f"Global update step:      "
        f"{global_update_step:,}/"
        f"{total_update_steps:,}"
    )
    print(
        f"Session tokens:          "
        f"{session_processed_tokens:,}"
    )
    print(
        f"Session time:            "
        f"{format_duration(session_elapsed)}"
    )

    if final_requested_epoch < training_config.epochs:
        print()
        print(
            "Training stopped at the requested epoch."
        )
        print(
            "Continue with:"
        )
        current_script = Path(
            sys.argv[0]
        ).as_posix()

        print(
            f"python {current_script} --resume"
        )
    else:
        print()
        print("All configured epochs are complete.")


if __name__ == "__main__":
    main()