import torch

from lekalm.config import ModelConfig
from lekalm.model import FeedForward


def count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def main() -> None:
    torch.manual_seed(1337)

    config = ModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    feed_forward = FeedForward(config).to(device)

    inputs = torch.randn(
        2,
        8,
        config.d_model,
        device=device,
        requires_grad=True,
    )

    outputs = feed_forward(inputs)

    expected_parameters = (
        config.d_model * config.d_ff
        + config.d_ff
        + config.d_ff * config.d_model
        + config.d_model
    )

    actual_parameters = count_parameters(feed_forward)

    loss = outputs.square().mean()
    loss.backward()

    parameters_have_gradients = all(
        parameter.grad is not None
        for parameter in feed_forward.parameters()
    )

    gradients_are_finite = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in feed_forward.parameters()
    )

    print("===== Feed-forward check =====")
    print(f"Device:                    {device}")
    print(f"Input shape:               {tuple(inputs.shape)}")
    print(f"Output shape:              {tuple(outputs.shape)}")
    print(f"Expected parameters:       {expected_parameters:,}")
    print(f"Actual parameters:         {actual_parameters:,}")
    print(f"Loss:                      {loss.item():.6f}")
    print(f"All parameters have grad:  {parameters_have_gradients}")
    print(f"All gradients are finite:  {gradients_are_finite}")

    assert outputs.shape == inputs.shape
    assert actual_parameters == expected_parameters
    assert inputs.grad is not None
    assert parameters_have_gradients
    assert gradients_are_finite

    print()
    print("All feed-forward checks passed.")


if __name__ == "__main__":
    main()