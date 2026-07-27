import torch
from torch import nn

from lekalm.config import ModelConfig
from lekalm.model import CausalSelfAttention


def count_parameters(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


def main() -> None:
    torch.manual_seed(1337)

    config = ModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    attention = CausalSelfAttention(config).to(device)

    expected_parameters = (
        config.d_model * (3 * config.d_model)
        + (
            3 * config.d_model
            if config.bias
            else 0
        )
        + config.d_model * config.d_model
        + (
            config.d_model
            if config.bias
            else 0
        )
    )

    actual_parameters = count_parameters(attention)

    inputs = torch.randn(
        2,
        8,
        config.d_model,
        device=device,
        requires_grad=True,
    )

    outputs = attention(inputs)

    loss = outputs.square().mean()
    loss.backward()

    parameters_have_gradients = all(
        parameter.grad is not None
        for parameter in attention.parameters()
    )

    gradients_are_finite = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in attention.parameters()
    )

    print("===== Attention shape and gradient check =====")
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
    print("===== Causal mask check =====")

    attention.eval()

    original = torch.randn(
        1,
        8,
        config.d_model,
        device=device,
    )

    modified = original.clone()

    # Menjamo samo tokene na pozicijama 4, 5, 6 i 7.
    modified[:, 4:, :] = torch.randn_like(
        modified[:, 4:, :]
    )

    with torch.no_grad():
        original_output = attention(original)
        modified_output = attention(modified)

    prefix_difference = (
        original_output[:, :4, :]
        - modified_output[:, :4, :]
    ).abs().max().item()

    future_difference = (
        original_output[:, 4:, :]
        - modified_output[:, 4:, :]
    ).abs().max().item()

    print(
        "Maximum difference in unchanged prefix: "
        f"{prefix_difference:.10f}"
    )
    print(
        "Maximum difference in modified future:  "
        f"{future_difference:.10f}"
    )

    assert prefix_difference < 1e-6
    assert future_difference > 0.0

    print()
    print("Causal mask works.")
    print("All attention checks passed.")


if __name__ == "__main__":
    main()