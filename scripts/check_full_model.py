import torch
from torch import nn

from lekalm.config import ModelConfig
from lekalm.model import LekaLM


def count_parameters(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


def main() -> None:
    torch.manual_seed(1337)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337)

    config = ModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = LekaLM(config).to(device)
    model.train()

    expected_parameters = (
        config.parameter_breakdown()["total"]
    )

    actual_parameters = count_parameters(model)

    embeddings_are_tied = (
        model.lm_head.weight
        is model.embeddings.token_embedding.weight
    )

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 8),
        dtype=torch.long,
        device=device,
    )

    targets = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 8),
        dtype=torch.long,
        device=device,
    )

    logits, loss = model(
        input_ids=input_ids,
        targets=targets,
    )

    if loss is None:
        raise RuntimeError(
            "The model did not calculate training loss."
        )

    loss.backward()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    parameters_have_gradients = all(
        parameter.grad is not None
        for parameter in trainable_parameters
    )

    gradients_are_finite = all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in trainable_parameters
    )

    print("===== Complete LekaLM check =====")
    print(f"Device:                    {device}")
    print(f"Input shape:               {tuple(input_ids.shape)}")
    print(f"Logits shape:              {tuple(logits.shape)}")
    print(f"Expected parameters:       {expected_parameters:,}")
    print(f"Actual parameters:         {actual_parameters:,}")
    print(f"Embeddings are tied:       {embeddings_are_tied}")
    print(f"Initial loss:              {loss.item():.6f}")
    print(f"All parameters have grad:  {parameters_have_gradients}")
    print(f"All gradients are finite:  {gradients_are_finite}")

    if device.type == "cuda":
        allocated_memory_mb = (
            torch.cuda.memory_allocated(device)
            / (1024**2)
        )

        reserved_memory_mb = (
            torch.cuda.memory_reserved(device)
            / (1024**2)
        )

        print(
            "CUDA memory allocated:      "
            f"{allocated_memory_mb:.2f} MB"
        )
        print(
            "CUDA memory reserved:       "
            f"{reserved_memory_mb:.2f} MB"
        )

    assert logits.shape == (
        2,
        8,
        config.vocab_size,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()

    assert actual_parameters == expected_parameters
    assert embeddings_are_tied
    assert parameters_have_gradients
    assert gradients_are_finite

    print()
    print("===== Complete-model causal check =====")

    model.eval()

    original = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(1, 8),
        dtype=torch.long,
        device=device,
    )

    modified = original.clone()

    modified[:, 4:] = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(1, 4),
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        original_logits, _ = model(original)
        modified_logits, _ = model(modified)

    prefix_difference = (
        original_logits[:, :4, :]
        - modified_logits[:, :4, :]
    ).abs().max().item()

    future_difference = (
        original_logits[:, 4:, :]
        - modified_logits[:, 4:, :]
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
    print("The complete model is causal.")
    print("All complete LekaLM checks passed.")


if __name__ == "__main__":
    main()