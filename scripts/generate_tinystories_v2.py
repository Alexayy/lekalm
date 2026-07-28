import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from lekalm.config import ModelConfig
from lekalm.model import LekaLM
from lekalm.tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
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
        description=(
            "Generate stories with improved sampling "
            "from the trained LekaLM model."
        )
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time, there was a little dog",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=220,
    )

    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=60,
        help=(
            "Do not allow EOS before this many new tokens "
            "have been generated."
        ),
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Keep only the k most likely tokens. Use 0 to disable.",
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.92,
        help=(
            "Keep the smallest group of likely tokens whose "
            "combined probability reaches this value."
        ),
    )

    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.12,
        help=(
            "Values above 1 reduce the probability of recently "
            "used tokens."
        ),
    )

    parser.add_argument(
        "--repetition-window",
        type=int,
        default=64,
        help=(
            "Only tokens within this recent window receive "
            "the repetition penalty."
        ),
    )

    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=3,
        help=(
            "Prevent exact repetition of an n-token phrase. "
            "Use 0 to disable."
        ),
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of stories generated from the same prompt.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
    )

    return parser.parse_args()


def validate_arguments(
    arguments: argparse.Namespace,
    *,
    vocabulary_size: int,
) -> None:
    if arguments.max_new_tokens <= 0:
        raise ValueError(
            "max-new-tokens must be greater than zero."
        )

    if arguments.min_new_tokens < 0:
        raise ValueError(
            "min-new-tokens cannot be negative."
        )

    if (
        arguments.min_new_tokens
        > arguments.max_new_tokens
    ):
        raise ValueError(
            "min-new-tokens cannot exceed max-new-tokens."
        )

    if arguments.temperature <= 0.0:
        raise ValueError(
            "temperature must be greater than zero."
        )

    if (
        arguments.top_k < 0
        or arguments.top_k > vocabulary_size
    ):
        raise ValueError(
            f"top-k must be between 0 and "
            f"{vocabulary_size}."
        )

    if not 0.0 < arguments.top_p <= 1.0:
        raise ValueError(
            "top-p must be greater than 0 and at most 1."
        )

    if arguments.repetition_penalty < 1.0:
        raise ValueError(
            "repetition-penalty must be at least 1."
        )

    if arguments.repetition_window <= 0:
        raise ValueError(
            "repetition-window must be greater than zero."
        )

    if (
        arguments.no_repeat_ngram_size == 1
        or arguments.no_repeat_ngram_size < 0
    ):
        raise ValueError(
            "no-repeat-ngram-size must be 0 or at least 2."
        )

    if arguments.samples <= 0:
        raise ValueError(
            "samples must be greater than zero."
        )


def require_token_id(
    tokenizer: Tokenizer,
    token: str,
) -> int:
    token_id = tokenizer.token_to_id(token)

    if token_id is None:
        raise ValueError(
            f"Tokenizer does not contain {token}."
        )

    return token_id


def find_banned_ngram_tokens(
    generated_ids: list[int],
    *,
    ngram_size: int,
) -> set[int]:
    """
    Find tokens that would recreate an n-gram already present.

    Example for ngram_size=3:

        "the little dog ... the little"

    The token "dog" is banned because it would repeat
    the earlier trigram "the little dog".
    """

    if ngram_size == 0:
        return set()

    if len(generated_ids) + 1 < ngram_size:
        return set()

    prefix_size = ngram_size - 1

    current_prefix = tuple(
        generated_ids[-prefix_size:]
    )

    banned_tokens: set[int] = set()

    possible_starts = (
        len(generated_ids)
        - ngram_size
        + 1
    )

    for start in range(possible_starts):
        previous_ngram = generated_ids[
            start:
            start + ngram_size
        ]

        previous_prefix = tuple(
            previous_ngram[:-1]
        )

        if previous_prefix == current_prefix:
            banned_tokens.add(
                previous_ngram[-1]
            )

    return banned_tokens


def apply_repetition_penalty(
    logits: torch.Tensor,
    *,
    generated: torch.Tensor,
    penalty: float,
    window_size: int,
) -> None:
    """
    Reduce logits of tokens recently used by the model.

    Positive logits are divided by the penalty.
    Negative logits are multiplied by the penalty.
    """

    if penalty == 1.0:
        return

    recent_ids = generated[
        0,
        -window_size:,
    ]

    unique_recent_ids = torch.unique(
        recent_ids
    )

    recent_logits = logits[
        :,
        unique_recent_ids,
    ]

    penalized_logits = torch.where(
        recent_logits < 0,
        recent_logits * penalty,
        recent_logits / penalty,
    )

    logits[
        :,
        unique_recent_ids,
    ] = penalized_logits


def apply_top_k(
    logits: torch.Tensor,
    *,
    top_k: int,
) -> torch.Tensor:
    """Remove every token outside the top-k candidates."""

    if top_k == 0:
        return logits

    top_k = min(
        top_k,
        logits.shape[-1],
    )

    threshold = torch.topk(
        logits,
        k=top_k,
        dim=-1,
    ).values[:, -1:]

    return logits.masked_fill(
        logits < threshold,
        float("-inf"),
    )


def sample_with_top_p(
    logits: torch.Tensor,
    *,
    top_p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """
    Sample from the smallest high-probability token set whose
    combined probability reaches top_p.
    """

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1,
    )

    sorted_probabilities = torch.softmax(
        sorted_logits,
        dim=-1,
    )

    cumulative_probabilities = torch.cumsum(
        sorted_probabilities,
        dim=-1,
    )

    tokens_to_remove = (
        cumulative_probabilities > top_p
    )

    # Keep the first token that crosses the threshold.
    # Otherwise top_p could remove every candidate.
    tokens_to_remove[:, 1:] = (
        tokens_to_remove[:, :-1].clone()
    )

    tokens_to_remove[:, 0] = False

    filtered_sorted_logits = (
        sorted_logits.masked_fill(
            tokens_to_remove,
            float("-inf"),
        )
    )

    final_probabilities = torch.softmax(
        filtered_sorted_logits,
        dim=-1,
    )

    sampled_sorted_position = torch.multinomial(
        final_probabilities,
        num_samples=1,
        generator=generator,
    )

    sampled_token = torch.gather(
        sorted_indices,
        dim=-1,
        index=sampled_sorted_position,
    )

    return sampled_token


@torch.inference_mode()
def generate(
    *,
    model: LekaLM,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    repetition_window: int,
    no_repeat_ngram_size: int,
    seed: int,
) -> list[int]:
    model.eval()

    full_prompt = (
        prompt
        if prompt.startswith(BOS_TOKEN)
        else f"{BOS_TOKEN}{prompt}"
    )

    prompt_encoding = tokenizer.encode(
        full_prompt,
        add_special_tokens=False,
    )

    if not prompt_encoding.ids:
        raise ValueError(
            "Prompt did not produce any tokens."
        )

    generated = torch.tensor(
        [prompt_encoding.ids],
        dtype=torch.long,
        device=device,
    )

    prompt_token_count = generated.shape[1]

    eos_token_id = require_token_id(
        tokenizer,
        EOS_TOKEN,
    )

    blocked_special_token_ids = [
        require_token_id(tokenizer, token)
        for token in (
            PAD_TOKEN,
            UNK_TOKEN,
            BOS_TOKEN,
            USER_TOKEN,
            ASSISTANT_TOKEN,
        )
    ]

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(seed)

    for _ in range(max_new_tokens):
        model_input = generated[
            :,
            -model.config.max_seq_len:,
        ]

        logits, _ = model(model_input)

        next_token_logits = (
            logits[:, -1, :]
            .float()
            .clone()
        )

        # These tokens do not belong inside an ordinary story.
        next_token_logits[
            :,
            blocked_special_token_ids,
        ] = float("-inf")

        generated_new_tokens = (
            generated.shape[1]
            - prompt_token_count
        )

        # Prevent stories from ending immediately.
        if generated_new_tokens < min_new_tokens:
            next_token_logits[
                :,
                eos_token_id,
            ] = float("-inf")

        apply_repetition_penalty(
            next_token_logits,
            generated=generated,
            penalty=repetition_penalty,
            window_size=repetition_window,
        )

        generated_id_list = (
            generated[0]
            .detach()
            .cpu()
            .tolist()
        )

        banned_ngram_tokens = (
            find_banned_ngram_tokens(
                generated_id_list,
                ngram_size=no_repeat_ngram_size,
            )
        )

        if banned_ngram_tokens:
            banned_tensor = torch.tensor(
                sorted(banned_ngram_tokens),
                dtype=torch.long,
                device=device,
            )

            next_token_logits[
                :,
                banned_tensor,
            ] = float("-inf")

        next_token_logits = (
            next_token_logits
            / temperature
        )

        next_token_logits = apply_top_k(
            next_token_logits,
            top_k=top_k,
        )

        if not torch.isfinite(
            next_token_logits
        ).any().item():
            raise RuntimeError(
                "All candidate tokens were filtered out."
            )

        next_token = sample_with_top_p(
            next_token_logits,
            top_p=top_p,
            generator=generator,
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1,
        )

        if next_token.item() == eos_token_id:
            break

    return generated[0].tolist()


def load_model_and_tokenizer(
    device: torch.device,
) -> tuple[LekaLM, Tokenizer, dict]:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Best checkpoint does not exist: "
            f"{CHECKPOINT_PATH}"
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

    model.eval()

    return model, tokenizer, checkpoint


def main() -> None:
    arguments = parse_arguments()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, tokenizer, checkpoint = (
        load_model_and_tokenizer(device)
    )

    validate_arguments(
        arguments,
        vocabulary_size=tokenizer.get_vocab_size(),
    )

    print("===== LekaLM improved generation =====")
    print(f"Device:                  {device}")
    print(
        f"Checkpoint epoch:        "
        f"{checkpoint['completed_epoch']}"
    )
    print(
        f"Validation loss:         "
        f"{checkpoint['validation_loss']:.6f}"
    )
    print(f"Prompt:                  {arguments.prompt!r}")
    print(f"Samples:                 {arguments.samples}")
    print(f"Temperature:             {arguments.temperature}")
    print(f"Top-k:                   {arguments.top_k}")
    print(f"Top-p:                   {arguments.top_p}")
    print(
        f"Repetition penalty:      "
        f"{arguments.repetition_penalty}"
    )
    print(
        f"Repetition window:       "
        f"{arguments.repetition_window}"
    )
    print(
        f"No-repeat n-gram size:   "
        f"{arguments.no_repeat_ngram_size}"
    )
    print(
        f"Minimum new tokens:      "
        f"{arguments.min_new_tokens}"
    )
    print()

    for sample_index in range(arguments.samples):
        sample_seed = (
            arguments.seed
            + sample_index
        )

        generated_ids = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=arguments.prompt,
            device=device,
            max_new_tokens=arguments.max_new_tokens,
            min_new_tokens=arguments.min_new_tokens,
            temperature=arguments.temperature,
            top_k=arguments.top_k,
            top_p=arguments.top_p,
            repetition_penalty=(
                arguments.repetition_penalty
            ),
            repetition_window=(
                arguments.repetition_window
            ),
            no_repeat_ngram_size=(
                arguments.no_repeat_ngram_size
            ),
            seed=sample_seed,
        )

        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        print(
            f"===== Sample {sample_index + 1} "
            f"| seed {sample_seed} ====="
        )

        print(generated_text)
        print()


if __name__ == "__main__":
    main()