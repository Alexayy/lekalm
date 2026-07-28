import argparse
from pathlib import Path

import torch

from lekalm.config import ModelConfig
from lekalm.model import LekaLM
from lekalm.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    load_tokenizer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "tinystories_v0"
    / "best.pt"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate text with the trained LekaLM model."
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time, there was a little dog",
        help="Text used to begin generation.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="Maximum number of newly generated tokens.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling randomness. Lower values are more predictable.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Sample only from the k most likely tokens.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed used during sampling.",
    )

    return parser.parse_args()


@torch.no_grad()
def generate(
    *,
    model: LekaLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> list[int]:
    if max_new_tokens <= 0:
        raise ValueError(
            "max_new_tokens must be greater than zero."
        )

    if temperature <= 0.0:
        raise ValueError(
            "temperature must be greater than zero."
        )

    vocabulary_size = tokenizer.get_vocab_size()

    if top_k <= 0 or top_k > vocabulary_size:
        raise ValueError(
            f"top_k must be between 1 and {vocabulary_size}."
        )

    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)

    if eos_token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {EOS_TOKEN}."
        )

    full_prompt = (
        prompt
        if prompt.startswith(BOS_TOKEN)
        else f"{BOS_TOKEN}{prompt}"
    )

    encoding = tokenizer.encode(
        full_prompt,
        add_special_tokens=False,
    )

    if not encoding.ids:
        raise ValueError(
            "Prompt did not produce any tokens."
        )

    generated = torch.tensor(
        [encoding.ids],
        dtype=torch.long,
        device=device,
    )

    model.eval()

    for _ in range(max_new_tokens):
        model_input = generated[
            :,
            -model.config.max_seq_len:
        ]

        logits, _ = model(model_input)

        next_token_logits = (
            logits[:, -1, :]
            / temperature
        )

        top_values, top_indices = torch.topk(
            next_token_logits,
            k=top_k,
            dim=-1,
        )

        probabilities = torch.softmax(
            top_values,
            dim=-1,
        )

        sampled_position = torch.multinomial(
            probabilities,
            num_samples=1,
        )

        next_token = torch.gather(
            top_indices,
            dim=-1,
            index=sampled_position,
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1,
        )

        if next_token.item() == eos_token_id:
            break

    return generated[0].tolist()


def main() -> None:
    arguments = parse_arguments()

    torch.manual_seed(arguments.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Best checkpoint does not exist: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    config = ModelConfig(
        **checkpoint["model_config"]
    )

    tokenizer_path = Path(
        checkpoint["tokenizer_path"]
    )

    tokenizer = load_tokenizer(
        tokenizer_path
    )

    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match the model. "
            f"Tokenizer={tokenizer.get_vocab_size()}, "
            f"model={config.vocab_size}."
        )

    model = LekaLM(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    generated_ids = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=arguments.prompt,
        device=device,
        max_new_tokens=arguments.max_new_tokens,
        temperature=arguments.temperature,
        top_k=arguments.top_k,
    )

    text_with_special_tokens = tokenizer.decode(
        generated_ids,
        skip_special_tokens=False,
    )

    clean_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    print("===== LekaLM generation =====")
    print(f"Device:           {device}")
    print(
        f"Checkpoint epoch: "
        f"{checkpoint['completed_epoch']}"
    )
    print(
        f"Validation loss:  "
        f"{checkpoint['validation_loss']:.6f}"
    )
    print(f"Temperature:      {arguments.temperature}")
    print(f"Top-k:            {arguments.top_k}")
    print(f"Seed:             {arguments.seed}")
    print()

    print("With special tokens:")
    print(repr(text_with_special_tokens))

    print()
    print("Generated story:")
    print(clean_text)


if __name__ == "__main__":
    main()