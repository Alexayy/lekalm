from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture settings for LekaLM."""

    vocab_size: int = 4096
    max_seq_len: int = 256

    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536

    dropout: float = 0.1
    bias: bool = True
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        positive_values = {
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
        }

        for name, value in positive_values.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads. "
                f"Received d_model={self.d_model} and n_heads={self.n_heads}."
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be at least 0 and less than 1.")

    @property
    def head_dim(self) -> int:
        """Size of the vector handled by one attention head."""
        return self.d_model // self.n_heads

    def parameter_breakdown(self) -> dict[str, int]:
        """Calculate the expected parameter count for our planned model."""

        token_embeddings = self.vocab_size * self.d_model
        positional_embeddings = self.max_seq_len * self.d_model

        # Two LayerNorm modules per Transformer block.
        # Each LayerNorm has one weight and one bias per model dimension.
        layer_norms_per_block = 4 * self.d_model

        # One combined QKV projection and one attention output projection.
        attention_weights = (
            self.d_model * (3 * self.d_model)
            + self.d_model * self.d_model
        )
        attention_biases = 4 * self.d_model if self.bias else 0

        # MLP expands d_model to d_ff, then projects back to d_model.
        mlp_weights = (
            self.d_model * self.d_ff
            + self.d_ff * self.d_model
        )
        mlp_biases = self.d_ff + self.d_model if self.bias else 0

        one_transformer_block = (
            layer_norms_per_block
            + attention_weights
            + attention_biases
            + mlp_weights
            + mlp_biases
        )

        transformer_blocks = self.n_layers * one_transformer_block

        # Final LayerNorm also has a weight and bias.
        final_layer_norm = 2 * self.d_model

        # With weight tying, the output layer reuses token embedding weights.
        language_model_head = (
            0
            if self.tie_embeddings
            else self.d_model * self.vocab_size
        )

        return {
            "token_embeddings": token_embeddings,
            "positional_embeddings": positional_embeddings,
            "one_transformer_block": one_transformer_block,
            "all_transformer_blocks": transformer_blocks,
            "final_layer_norm": final_layer_norm,
            "language_model_head": language_model_head,
            "total": (
                token_embeddings
                + positional_embeddings
                + transformer_blocks
                + final_layer_norm
                + language_model_head
            ),
        }