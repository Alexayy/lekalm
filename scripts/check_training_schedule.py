from pathlib import Path

from lekalm.data import BinaryNextTokenDataset
from lekalm.training import (
    TrainingConfig,
    calculate_training_layout,
    cosine_learning_rate,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tinystories"
    / "train.bin"
)


def main() -> None:
    sequence_length = 256

    dataset = BinaryNextTokenDataset(
        TRAIN_PATH,
        sequence_length=sequence_length,
        stride=sequence_length,
        dtype="<u2",
    )

    config = TrainingConfig()

    layout = calculate_training_layout(
        dataset_examples=len(dataset),
        sequence_length=sequence_length,
        config=config,
    )

    total_updates = layout[
        "total_optimizer_updates"
    ]

    inspected_steps = [
        0,
        24,
        49,
        config.warmup_steps - 1,
        config.warmup_steps,
        total_updates // 4,
        total_updates // 2,
        (3 * total_updates) // 4,
        total_updates - 1,
    ]

    inspected_steps = sorted(
        set(inspected_steps)
    )

    learning_rates = [
        cosine_learning_rate(
            update_step=step,
            total_update_steps=total_updates,
            config=config,
        )
        for step in range(total_updates)
    ]

    first_learning_rate = learning_rates[0]

    warmup_final_learning_rate = learning_rates[
        config.warmup_steps - 1
    ]

    final_learning_rate = learning_rates[-1]

    warmup_is_increasing = all(
        earlier <= later
        for earlier, later in zip(
            learning_rates[
                :config.warmup_steps - 1
            ],
            learning_rates[
                1:config.warmup_steps
            ],
        )
    )

    decay_is_decreasing = all(
        earlier >= later
        for earlier, later in zip(
            learning_rates[
                config.warmup_steps:
            ],
            learning_rates[
                config.warmup_steps + 1:
            ],
        )
    )

    print("===== Full training layout =====")
    print(f"Dataset examples:               {len(dataset):,}")
    print(f"Epochs:                         {config.epochs}")
    print(f"Sequence length:                {sequence_length}")
    print(f"Micro batch size:               {config.micro_batch_size}")
    print(
        f"Gradient accumulation:          "
        f"{config.gradient_accumulation_steps}"
    )
    print(
        f"Effective batch size:           "
        f"{config.effective_batch_size}"
    )
    print(
        f"Tokens per micro batch:         "
        f"{layout['tokens_per_micro_batch']:,}"
    )
    print(
        f"Tokens per optimizer update:    "
        f"{layout['tokens_per_optimizer_update']:,}"
    )
    print(
        f"Micro batches per epoch:        "
        f"{layout['micro_batches_per_epoch']:,}"
    )
    print(
        f"Usable micro batches per epoch: "
        f"{layout['usable_micro_batches_per_epoch']:,}"
    )
    print(
        f"Optimizer updates per epoch:    "
        f"{layout['optimizer_updates_per_epoch']:,}"
    )
    print(
        f"Total optimizer updates:        "
        f"{layout['total_optimizer_updates']:,}"
    )
    print(
        f"Tokens per epoch:               "
        f"{layout['tokens_per_epoch']:,}"
    )
    print(
        f"Total training tokens:          "
        f"{layout['total_training_tokens']:,}"
    )
    print(
        f"Ignored examples per epoch:     "
        f"{layout['ignored_examples_per_epoch']}"
    )

    print()
    print("===== Learning-rate schedule =====")

    for step in inspected_steps:
        learning_rate = cosine_learning_rate(
            update_step=step,
            total_update_steps=total_updates,
            config=config,
        )

        print(
            f"Update {step + 1:>4}/{total_updates} | "
            f"lr={learning_rate:.8f}"
        )

    print()
    print(
        f"First learning rate:            "
        f"{first_learning_rate:.8f}"
    )
    print(
        f"Warmup final learning rate:     "
        f"{warmup_final_learning_rate:.8f}"
    )
    print(
        f"Final learning rate:            "
        f"{final_learning_rate:.8f}"
    )
    print(
        f"Warmup is increasing:           "
        f"{warmup_is_increasing}"
    )
    print(
        f"Cosine decay is decreasing:     "
        f"{decay_is_decreasing}"
    )

    assert layout[
        "optimizer_updates_per_epoch"
    ] == 271

    assert layout[
        "total_optimizer_updates"
    ] == 2710

    assert layout[
        "tokens_per_optimizer_update"
    ] == 8192

    assert layout[
        "ignored_examples_per_epoch"
    ] == 11

    assert (
        0.0
        < first_learning_rate
        < config.peak_learning_rate
    )

    assert abs(
        warmup_final_learning_rate
        - config.peak_learning_rate
    ) < 1e-12

    assert abs(
        final_learning_rate
        - config.minimum_learning_rate
    ) < 1e-12

    assert warmup_is_increasing
    assert decay_is_decreasing

    print()
    print("All training-schedule checks passed.")


if __name__ == "__main__":
    main()