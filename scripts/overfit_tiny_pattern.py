import math

import torch
from torch import nn

from lekalm.config import ModelConfig
from lekalm.model import LekaLM


def create_training_batch(
    *,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create repeated sequences following this cycle:

        1, 2, 3, 4, 5, 6, 7, 8, 1, 2, ...

    Targets are shifted one token into the future.
    """

    cycle = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 8],
        dtype=torch.long,
        device=device,
    )

    required_tokens = sequence_length + 1

    repetitions = math.ceil(
        required_tokens / cycle.numel()
    )

    full_sequence = cycle.repeat(repetitions)[
        :required_tokens
    ]

    input_ids = full_sequence[:-1]
    targets = full_sequence[1:]

    input_ids = input_ids.unsqueeze(0).repeat(
        batch_size,
        1,
    )

    targets = targets.unsqueeze(0).repeat(
        batch_size,
        1,
    )

    return input_ids, targets


def calculate_gradient_norm(
    parameters: list[nn.Parameter],
) -> float:
    """Calculate the combined L2 norm of all available gradients."""

    squared_norms = [
        parameter.grad.detach().norm(2).square()
        for parameter in parameters
        if parameter.grad is not None
    ]

    if not squared_norms:
        return 0.0

    total_squared_norm = torch.stack(
        squared_norms
    ).sum()

    return total_squared_norm.sqrt().item()


def main() -> None:
    torch.manual_seed(1337)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Dropout is disabled for this diagnostic test.
    # We want the model to memorize one deterministic pattern.
    config = ModelConfig(
        dropout=0.0,
    )

    model = LekaLM(config).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.0,
    )

    input_ids, targets = create_training_batch(
        batch_size=16,
        sequence_length=32,
        device=device,
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    training_steps = 500

    print("===== Tiny-pattern overfit test =====")
    print(f"Device:          {device}")
    print(f"Input shape:     {tuple(input_ids.shape)}")
    print(f"Training steps:  {training_steps}")
    print()
    print(f"Input sample:    {input_ids[0].tolist()}")
    print(f"Target sample:   {targets[0].tolist()}")
    print()

    initial_loss: float | None = None
    final_loss: float | None = None

    for step in range(1, training_steps + 1):
        optimizer.zero_grad(set_to_none=True)

        _, loss = model(
            input_ids=input_ids,
            targets=targets,
        )

        if loss is None:
            raise RuntimeError(
                "Model did not return a training loss."
            )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Loss became non-finite at step {step}: "
                f"{loss.item()}"
            )

        if initial_loss is None:
            initial_loss = loss.item()

        loss.backward()

        gradient_norm_before_clipping = (
            calculate_gradient_norm(
                trainable_parameters
            )
        )

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0,
        )

        optimizer.step()

        final_loss = loss.item()

        if step == 1 or step % 50 == 0:
            print(
                f"Step {step:>4}/{training_steps} | "
                f"loss={loss.item():.6f} | "
                f"grad_norm="
                f"{gradient_norm_before_clipping:.6f}"
            )

    if initial_loss is None or final_loss is None:
        raise RuntimeError("Training loop did not run.")

    model.eval()

    with torch.no_grad():
        logits, evaluation_loss = model(
            input_ids=input_ids[:1],
            targets=targets[:1],
        )

        predictions = logits.argmax(dim=-1)

    if evaluation_loss is None:
        raise RuntimeError(
            "Model did not return evaluation loss."
        )

    expected = targets[:1]

    correct_tokens = (
        predictions == expected
    ).sum().item()

    total_tokens = expected.numel()

    accuracy = correct_tokens / total_tokens

    print()
    print("===== Final result =====")
    print(f"Initial loss:     {initial_loss:.6f}")
    print(f"Final train loss: {final_loss:.6f}")
    print(f"Evaluation loss:  {evaluation_loss.item():.6f}")
    print(
        f"Token accuracy:   "
        f"{correct_tokens}/{total_tokens} "
        f"({accuracy:.2%})"
    )

    print()
    print(
        "Expected: "
        f"{expected[0].tolist()}"
    )

    print(
        "Predicted: "
        f"{predictions[0].tolist()}"
    )

    assert final_loss < initial_loss
    assert evaluation_loss.item() < 0.1
    assert accuracy == 1.0

    print()
    print("The model successfully memorized the pattern.")
    print("The complete training pipeline works.")


if __name__ == "__main__":
    main()