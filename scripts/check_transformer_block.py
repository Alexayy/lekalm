import torch
from torch import nn

from lekalm.config import ModelConfig
from lekalm.model import TransformerBlock
from torch.nn import functional as F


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

    block = TransformerBlock(config).to(device)

    inputs = torch.randn(
        2,
        8,
        config.d_model,
        device=device,
        requires_grad=True,
    )

    outputs = block(inputs)

    expected_layer_norm_parameters = (
        2
        * 2
        * config.d_model
    )

    expected_attention_parameters = (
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

    expected_feed_forward_parameters = (
        config.d_model * config.d_ff
        + (
            config.d_ff
            if config.bias
            else 0
        )
        + config.d_ff * config.d_model
        + (
            config.d_model
            if config.bias
            else 0
        )
    )

    expected_parameters = (
        expected_layer_norm_parameters
        + expected_attention_parameters
        + expected_feed_forward_parameters
    )

    actual_parameters = count_parameters(block)

    loss = outputs.square().mean()
    loss.backward()

    parameters_have_gradients = all(
        parameter.grad is not None
        for parameter in block.parameters()
    )

    gradients_are_finite = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in block.parameters()
    )

    print("===== Transformer block check =====")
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
    print("===== Residual connection check =====")

    identity_block = TransformerBlock(config).to(device)
    identity_block.eval()

    # If attention and feed-forward generate only zerors,
    # residual connections need to save original input.
    with torch.no_grad():
        for parameter in identity_block.attention.parameters():
            parameter.zero_()

        for parameter in identity_block.feed_forward.parameters():
            parameter.zero_()

        identity_input = torch.randn(
            1,
            8,
            config.d_model,
            device=device,
        )

        identity_output = identity_block(identity_input)

    maximum_identity_difference = (
        identity_output - identity_input
    ).abs().max().item()

    print(
        "Maximum input/output difference "
        "with zeroed sublayers: "
        f"{maximum_identity_difference:.10f}"
    )

    assert maximum_identity_difference < 1e-7

    print()
    print("Residual connections work.")
    print("All Transformer block checks passed.")


if __name__ == "__main__":
    main()