from dataclasses import asdict
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.utils.data import DataLoader

from lekalm.config import ModelConfig
from lekalm.data import (
    NextTokenDataset,
    encode_text_file_by_line,
)
from lekalm.model import LekaLM
from lekalm.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    load_tokenizer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "tokenizer_sanity.txt"
)

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "sanity_tokenizer.json"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "sanity_text_model.pt"
)


def count_parameters(module: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


@torch.no_grad()
def generate_greedy(
    *,
    model: LekaLM,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
) -> list[int]:
    """
    Generate tokens by repeatedly choosing the token with the highest logit.
    """

    model.eval()

    prompt_encoding = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    if not prompt_encoding.ids:
        raise ValueError(
            "The prompt must produce at least one token."
        )

    generated = torch.tensor(
        [prompt_encoding.ids],
        dtype=torch.long,
        device=device,
    )

    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)

    if eos_token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {EOS_TOKEN}."
        )

    for _ in range(max_new_tokens):
        # The model may only see max_seq_len tokens at once.
        model_input = generated[
            :,
            -model.config.max_seq_len:
        ]

        logits, _ = model(model_input)

        next_token = logits[
            :,
            -1,
            :,
        ].argmax(
            dim=-1,
            keepdim=True,
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1,
        )

        if next_token.item() == eos_token_id:
            break

    return generated[0].tolist()


def main() -> None:
    torch.manual_seed(1337)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1337)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = load_tokenizer(TOKENIZER_PATH)
    vocabulary_size = tokenizer.get_vocab_size()

    token_ids, document_count = (
        encode_text_file_by_line(
            tokenizer=tokenizer,
            path=CORPUS_PATH,
        )
    )

    sequence_length = 32

    dataset = NextTokenDataset(
        token_ids,
        sequence_length=sequence_length,
        stride=16,
    )

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(1337)

    data_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        generator=shuffle_generator,
    )

    config = ModelConfig(
        vocab_size=vocabulary_size,
        max_seq_len=64,
        dropout=0.0,
    )

    model = LekaLM(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=5e-4,
        weight_decay=0.0,
    )

    max_epochs = 300
    target_loss = 0.05

    print("===== Sanity text training =====")
    print(f"Device:             {device}")
    print(f"Documents:          {document_count}")
    print(f"Token stream:       {len(token_ids)}")
    print(f"Dataset examples:   {len(dataset)}")
    print(f"Vocabulary size:    {vocabulary_size}")
    print(f"Model parameters:   {count_parameters(model):,}")
    print(f"Maximum epochs:     {max_epochs}")
    print(f"Target loss:        {target_loss}")
    print()

    completed_epoch = 0
    average_loss = float("inf")
    global_step = 0

    for epoch in range(1, max_epochs + 1):
        model.train()

        total_loss = 0.0

        for input_ids, targets in data_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)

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
                    f"Loss became non-finite at epoch {epoch}."
                )

            loss.backward()

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += loss.item()
            global_step += 1

        average_loss = total_loss / len(data_loader)
        completed_epoch = epoch

        should_print = (
            epoch == 1
            or epoch % 10 == 0
            or average_loss < target_loss
        )

        if should_print:
            print(
                f"Epoch {epoch:>3}/{max_epochs} | "
                f"step={global_step:>4} | "
                f"loss={average_loss:.6f} | "
                f"grad_norm={float(gradient_norm):.6f}"
            )

        if average_loss < target_loss:
            print()
            print("Target loss reached.")
            break

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "model_config": asdict(config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "completed_epoch": completed_epoch,
            "global_step": global_step,
            "loss": average_loss,
            "tokenizer_path": str(TOKENIZER_PATH),
        },
        CHECKPOINT_PATH,
    )

    print()
    print("===== Checkpoint =====")
    print(f"Saved to: {CHECKPOINT_PATH}")

    prompt = f"{BOS_TOKEN}Lily"

    generated_ids = generate_greedy(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=40,
    )

    generated_with_special_tokens = tokenizer.decode(
        generated_ids,
        skip_special_tokens=False,
    )

    generated_clean_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    print()
    print("===== Greedy generation =====")
    print(f"Prompt: {prompt!r}")
    print(f"IDs:    {generated_ids}")

    print()
    print("With special tokens:")
    print(repr(generated_with_special_tokens))

    print()
    print("Clean text:")
    print(repr(generated_clean_text))

    print()
    print("Sanity text training completed.")


if __name__ == "__main__":
    main()