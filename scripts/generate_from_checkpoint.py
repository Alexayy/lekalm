from pathlib import Path

import torch

from lekalm.config import ModelConfig
from lekalm.model import LekaLM
from lekalm.tokenizer import EOS_TOKEN, load_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "sanity_text_model.pt"
)


@torch.no_grad()
def generate(
    *,
    model: LekaLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 40,
) -> str:
    model.eval()

    encoding = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    if not encoding.ids:
        raise ValueError(
            "Prompt must produce at least one token."
        )

    token_ids = torch.tensor(
        [encoding.ids],
        dtype=torch.long,
        device=device,
    )

    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)

    if eos_token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {EOS_TOKEN}."
        )

    for _ in range(max_new_tokens):
        model_input = token_ids[
            :,
            -model.config.max_seq_len:
        ]

        logits, _ = model(model_input)

        next_token_id = logits[
            :,
            -1,
            :,
        ].argmax(
            dim=-1,
            keepdim=True,
        )

        token_ids = torch.cat(
            [token_ids, next_token_id],
            dim=1,
        )

        if next_token_id.item() == eos_token_id:
            break

    return tokenizer.decode(
        token_ids[0].tolist(),
        skip_special_tokens=False,
    )


def main() -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {CHECKPOINT_PATH}"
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
            "Tokenizer and model vocabulary sizes differ. "
            f"Tokenizer={tokenizer.get_vocab_size()}, "
            f"model={config.vocab_size}."
        )

    model = LekaLM(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("===== Loaded checkpoint =====")
    print(f"Device:       {device}")
    print(f"Epoch:        {checkpoint['completed_epoch']}")
    print(f"Global step:  {checkpoint['global_step']}")
    print(f"Saved loss:   {checkpoint['loss']:.6f}")
    print(f"Vocabulary:   {config.vocab_size}")
    print()

    prompts = [
        "<|bos|>Lily",
        "<|bos|>The little dog",
        "<|bos|>Hello.",
        "<|bos|>I am",
        "<|bos|>Pas je",
    ]

    for prompt in prompts:
        generated = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
        )

        print(f"Prompt:    {prompt!r}")
        print(f"Generated: {generated!r}")
        print()


if __name__ == "__main__":
    main()