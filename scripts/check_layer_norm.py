import torch
from torch import nn

from lekalm.config import ModelConfig
from lekalm.model import LekaLayerNorm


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

    leka_norm = LekaLayerNorm(
        normalized_shape=config.d_model
    ).to(device)

    reference_norm = nn.LayerNorm(
        normalized_shape=config.d_model,
        eps=1e-5,
    ).to(device)

    # Obe implementacije dobijaju iste naučene parametre.
    with torch.no_grad():
        reference_norm.weight.copy_(leka_norm.weight)
        reference_norm.bias.copy_(leka_norm.bias)

    inputs = torch.randn(
        2,
        8,
        config.d_model,
        device=device,
        requires_grad=True,
    )

    outputs = leka_norm(inputs)
    reference_outputs = reference_norm(inputs)

    actual_parameters = count_parameters(leka_norm)
    expected_parameters = 2 * config.d_model

    maximum_implementation_difference = (
        outputs - reference_outputs
    ).abs().max().item()

    maximum_mean_error = (
        outputs.mean(dim=-1)
    ).abs().max().item()

    maximum_variance_error = (
        outputs.var(dim=-1, unbiased=False) - 1.0
    ).abs().max().item()

    loss = outputs.square().mean()
    loss.backward()

    parameters_have_gradients = all(
        parameter.grad is not None
        for parameter in leka_norm.parameters()
    )

    gradients_are_finite = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in leka_norm.parameters()
    )

    print("===== LayerNorm check =====")
    print(f"Device:                         {device}")
    print(f"Input shape:                    {tuple(inputs.shape)}")
    print(f"Output shape:                   {tuple(outputs.shape)}")
    print(f"Expected parameters:            {expected_parameters:,}")
    print(f"Actual parameters:              {actual_parameters:,}")
    print(
        "Maximum difference from PyTorch: "
        f"{maximum_implementation_difference:.10f}"
    )
    print(
        "Maximum normalized mean error:   "
        f"{maximum_mean_error:.10f}"
    )
    print(
        "Maximum normalized variance error: "
        f"{maximum_variance_error:.10f}"
    )
    print(f"All parameters have grad:       {parameters_have_gradients}")
    print(f"All gradients are finite:       {gradients_are_finite}")

    assert outputs.shape == inputs.shape
    assert actual_parameters == expected_parameters

    assert torch.allclose(
        outputs,
        reference_outputs,
        atol=1e-5,
        rtol=1e-5,
    )

    assert maximum_mean_error < 1e-5
    assert maximum_variance_error < 1e-4

    assert inputs.grad is not None
    assert parameters_have_gradients
    assert gradients_are_finite

    print()
    print("All LayerNorm checks passed.")


if __name__ == "__main__":
    main()