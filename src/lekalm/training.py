import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Settings used by the full LekaLM training process."""

    epochs: int = 10

    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 4

    peak_learning_rate: float = 3e-4
    minimum_learning_rate: float = 3e-5
    warmup_steps: int = 100

    weight_decay: float = 0.1
    max_gradient_norm: float = 1.0

    validation_batches: int = 50
    log_every_updates: int = 25

    use_amp: bool = True
    random_seed: int = 1337

    def __post_init__(self) -> None:
        positive_integer_values = {
            "epochs": self.epochs,
            "micro_batch_size": self.micro_batch_size,
            "gradient_accumulation_steps": (
                self.gradient_accumulation_steps
            ),
            "validation_batches": self.validation_batches,
            "log_every_updates": self.log_every_updates,
        }

        for name, value in positive_integer_values.items():
            if value <= 0:
                raise ValueError(
                    f"{name} must be greater than zero."
                )

        if self.warmup_steps < 0:
            raise ValueError(
                "warmup_steps cannot be negative."
            )

        if self.peak_learning_rate <= 0.0:
            raise ValueError(
                "peak_learning_rate must be greater than zero."
            )

        if self.minimum_learning_rate < 0.0:
            raise ValueError(
                "minimum_learning_rate cannot be negative."
            )

        if (
            self.minimum_learning_rate
            > self.peak_learning_rate
        ):
            raise ValueError(
                "minimum_learning_rate cannot be greater "
                "than peak_learning_rate."
            )

        if self.weight_decay < 0.0:
            raise ValueError(
                "weight_decay cannot be negative."
            )

        if self.max_gradient_norm <= 0.0:
            raise ValueError(
                "max_gradient_norm must be greater than zero."
            )

    @property
    def effective_batch_size(self) -> int:
        """Number of sequences represented by one optimizer update."""

        return (
            self.micro_batch_size
            * self.gradient_accumulation_steps
        )

    def tokens_per_micro_batch(
        self,
        sequence_length: int,
    ) -> int:
        """Number of input tokens processed by one forward pass."""

        if sequence_length <= 0:
            raise ValueError(
                "sequence_length must be greater than zero."
            )

        return (
            self.micro_batch_size
            * sequence_length
        )

    def tokens_per_optimizer_update(
        self,
        sequence_length: int,
    ) -> int:
        """Number of input tokens represented by one optimizer update."""

        return (
            self.tokens_per_micro_batch(sequence_length)
            * self.gradient_accumulation_steps
        )


def calculate_training_layout(
    *,
    dataset_examples: int,
    sequence_length: int,
    config: TrainingConfig,
) -> dict[str, int]:
    """
    Calculate how many micro batches and optimizer updates fit in training.

    We intentionally ignore any incomplete micro batch or incomplete
    gradient-accumulation group.
    """

    if dataset_examples <= 0:
        raise ValueError(
            "dataset_examples must be greater than zero."
        )

    if sequence_length <= 0:
        raise ValueError(
            "sequence_length must be greater than zero."
        )

    micro_batches_per_epoch = (
        dataset_examples
        // config.micro_batch_size
    )

    usable_micro_batches_per_epoch = (
        micro_batches_per_epoch
        - (
            micro_batches_per_epoch
            % config.gradient_accumulation_steps
        )
    )

    if usable_micro_batches_per_epoch == 0:
        raise ValueError(
            "The dataset is too small for the configured "
            "micro batch and gradient accumulation sizes."
        )

    optimizer_updates_per_epoch = (
        usable_micro_batches_per_epoch
        // config.gradient_accumulation_steps
    )

    total_optimizer_updates = (
        optimizer_updates_per_epoch
        * config.epochs
    )

    if config.warmup_steps >= total_optimizer_updates:
        raise ValueError(
            "warmup_steps must be smaller than the total "
            "number of optimizer updates. "
            f"Warmup={config.warmup_steps}, "
            f"total={total_optimizer_updates}."
        )

    tokens_per_optimizer_update = (
        config.tokens_per_optimizer_update(
            sequence_length
        )
    )

    tokens_per_epoch = (
        optimizer_updates_per_epoch
        * tokens_per_optimizer_update
    )

    total_training_tokens = (
        tokens_per_epoch
        * config.epochs
    )

    ignored_examples_per_epoch = (
        dataset_examples
        - (
            usable_micro_batches_per_epoch
            * config.micro_batch_size
        )
    )

    return {
        "micro_batches_per_epoch": (
            micro_batches_per_epoch
        ),
        "usable_micro_batches_per_epoch": (
            usable_micro_batches_per_epoch
        ),
        "optimizer_updates_per_epoch": (
            optimizer_updates_per_epoch
        ),
        "total_optimizer_updates": (
            total_optimizer_updates
        ),
        "tokens_per_micro_batch": (
            config.tokens_per_micro_batch(
                sequence_length
            )
        ),
        "tokens_per_optimizer_update": (
            tokens_per_optimizer_update
        ),
        "tokens_per_epoch": tokens_per_epoch,
        "total_training_tokens": (
            total_training_tokens
        ),
        "ignored_examples_per_epoch": (
            ignored_examples_per_epoch
        ),
    }


def cosine_learning_rate(
    *,
    update_step: int,
    total_update_steps: int,
    config: TrainingConfig,
) -> float:
    """
    Calculate the learning rate for one zero-based optimizer update.

    The schedule has two phases:

        1. Linear warmup
        2. Cosine decay
    """

    if total_update_steps <= 0:
        raise ValueError(
            "total_update_steps must be greater than zero."
        )

    if update_step < 0 or update_step >= total_update_steps:
        raise ValueError(
            "update_step is outside the training schedule. "
            f"Received {update_step}, valid range is "
            f"0 to {total_update_steps - 1}."
        )

    if config.warmup_steps >= total_update_steps:
        raise ValueError(
            "warmup_steps must be smaller than "
            "total_update_steps."
        )

    if (
        config.warmup_steps > 0
        and update_step < config.warmup_steps
    ):
        warmup_progress = (
            update_step + 1
        ) / config.warmup_steps

        return (
            config.peak_learning_rate
            * warmup_progress
        )

    decay_steps = (
        total_update_steps
        - config.warmup_steps
    )

    decay_step = (
        update_step
        - config.warmup_steps
    )

    if decay_steps <= 1:
        decay_progress = 1.0
    else:
        decay_progress = (
            decay_step
            / (decay_steps - 1)
        )

    cosine_multiplier = 0.5 * (
        1.0
        + math.cos(
            math.pi * decay_progress
        )
    )

    return (
        config.minimum_learning_rate
        + cosine_multiplier
        * (
            config.peak_learning_rate
            - config.minimum_learning_rate
        )
    )


def set_optimizer_learning_rate(
    optimizer,
    learning_rate: float,
) -> None:
    """Apply one learning rate to every optimizer parameter group."""

    if learning_rate < 0.0:
        raise ValueError(
            "learning_rate cannot be negative."
        )

    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate