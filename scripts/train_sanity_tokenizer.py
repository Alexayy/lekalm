from pathlib import Path

from lekalm.tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SPECIAL_TOKENS,
    USER_TOKEN,
    load_tokenizer,
    train_byte_level_bpe_tokenizer,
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


def main() -> None:
    tokenizer = train_byte_level_bpe_tokenizer(
        corpus_paths=[CORPUS_PATH],
        output_path=TOKENIZER_PATH,
        vocab_size=512,
        min_frequency=1,
    )

    print("===== Tokenizer training result =====")
    print(f"Saved to:          {TOKENIZER_PATH}")
    print(
        f"Actual vocabulary: "
        f"{tokenizer.get_vocab_size():,}"
    )

    print()
    print("===== Special tokens =====")

    for token in SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)

        print(
            f"{token:<18} "
            f"ID={token_id}"
        )

        assert token_id is not None

    sample_text = (
        "Ćao, LekaLM! "
        "The little dog writes C#.\n"
        "public class Dog {}"
    )

    encoding = tokenizer.encode(
        sample_text,
        add_special_tokens=False,
    )

    decoded_text = tokenizer.decode(
        encoding.ids,
        skip_special_tokens=False,
    )

    print()
    print("===== Plain-text round trip =====")
    print(f"Original: {sample_text!r}")
    print(f"Tokens:   {encoding.tokens}")
    print(f"IDs:      {encoding.ids}")
    print(f"Decoded:  {decoded_text!r}")
    print(
        f"Characters: {len(sample_text)} | "
        f"Tokens: {len(encoding.ids)}"
    )

    assert decoded_text == sample_text

    chat_text = (
        f"{BOS_TOKEN}"
        f"{USER_TOKEN}\n"
        "Hello. Who are you?\n"
        f"{ASSISTANT_TOKEN}\n"
        "I am LekaLM.\n"
        f"{EOS_TOKEN}"
    )

    chat_encoding = tokenizer.encode(
        chat_text,
        add_special_tokens=False,
    )

    print()
    print("===== Chat structure =====")
    print(f"Text:   {chat_text!r}")
    print(f"Tokens: {chat_encoding.tokens}")
    print(f"IDs:    {chat_encoding.ids}")

    required_chat_tokens = [
        BOS_TOKEN,
        USER_TOKEN,
        ASSISTANT_TOKEN,
        EOS_TOKEN,
    ]

    for token in required_chat_tokens:
        token_id = tokenizer.token_to_id(token)

        assert token_id is not None
        assert token_id in chat_encoding.ids

    print()
    print("All tokenizer checks passed.")

    reloaded = load_tokenizer(TOKENIZER_PATH)

    reloaded_encoding = reloaded.encode(
        sample_text,
        add_special_tokens=False,
    )

    assert reloaded_encoding.ids == encoding.ids

    print(
        "The saved tokenizer was reloaded successfully."
    )


if __name__ == "__main__":
    main()