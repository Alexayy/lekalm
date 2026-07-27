import torch

from lekalm.config import ModelConfig
from lekalm.model import TokenPositionEmbedding


def count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def main() -> None:
    torch.manual_seed(1337)

    config = ModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    embedding_layer = TokenPositionEmbedding(config).to(device)

    input_ids = torch.tensor(
        [
            [10, 25, 300, 41, 8, 91, 7, 2],
            [82, 11, 49, 63, 5, 17, 4, 2],
        ],
        dtype=torch.long,
        device=device,
    )

    output = embedding_layer(input_ids)

    expected_parameters = (
        config.vocab_size * config.d_model
        + config.max_seq_len * config.d_model
    )

    actual_parameters = count_parameters(embedding_layer)

    print("===== Embedding check =====")
    print(f"Device:               {device}")
    print(f"Input shape:          {tuple(input_ids.shape)}")
    print(f"Output shape:         {tuple(output.shape)}")
    print(f"Expected parameters:  {expected_parameters:,}")
    print(f"Actual parameters:    {actual_parameters:,}")
    print(f"Output mean:          {output.mean().item():.6f}")
    print(f"Output standard dev:  {output.std().item():.6f}")

    assert output.shape == (
        2,
        8,
        config.d_model,
    )

    assert actual_parameters == expected_parameters

    assert output.device.type == device.type

    print()
    print("All embedding checks passed.")


if __name__ == "__main__":
    main()