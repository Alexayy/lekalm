import torch
from torch import nn
from torch.nn import functional as F

from lekalm.config import ModelConfig

class TokenPositionEmbedding(nn.Module):
    """Convert token IDs into vectors and add learned position information"""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(num_embeddings=config.vocab_size, embedding_dim=config.d_model)
        self.position_embedding = nn.Embedding(num_embeddings=config.max_seq_len, embedding_dim=config.d_model)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert token IDs with shape (batch, sequence) into vectors with shape (batch, sequence, model_width)
        :param input_ids:
        :return:
        """

        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must have shape (batch_size, sequence_length). Received shape {tuple(input_ids.shape)}.")

        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds the configured maximum of {self.config.max_seq_len}.")

        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must use torch.long because they contain integer token IDs.")

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
            dtype=torch.long,
        )

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)

        embeddings = token_vectors + position_vectors

        return self.dropout(embeddings)


class LekaLayerNorm(nn.Module):
    """Normalize each token representation across its feature dimension."""

    def __init__(
        self,
        normalized_shape: int,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()

        if normalized_shape <= 0:
            raise ValueError("normalized_shape must be greater than zero.")

        if epsilon <= 0:
            raise ValueError("epsilon must be greater than zero.")

        self.normalized_shape = normalized_shape
        self.epsilon = epsilon

        self.weight = nn.Parameter(
            torch.ones(normalized_shape)
        )

        self.bias = nn.Parameter(
            torch.zeros(normalized_shape)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Normalize the final dimension of the input tensor.

        Expected shape:
            (..., normalized_shape)
        """

        if inputs.shape[-1] != self.normalized_shape:
            raise ValueError(
                "The final input dimension must match normalized_shape. "
                f"Expected {self.normalized_shape}, "
                f"received {inputs.shape[-1]}."
            )

        mean = inputs.mean(
            dim=-1,
            keepdim=True,
        )

        variance = inputs.var(
            dim=-1,
            unbiased=False,
            keepdim=True,
        )

        normalized = (
            inputs - mean
        ) / torch.sqrt(
            variance + self.epsilon
        )

        return self.weight * normalized + self.bias


class CausalSelfAttention(nn.Module):
    """Allow each token to attend only to itself and earlier tokens."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.config = config
        self.head_dim = config.head_dim

        self.qkv_projection = nn.Linear(
            in_features=config.d_model,
            out_features=3 * config.d_model,
            bias=config.bias,
        )

        self.output_projection = nn.Linear(
            in_features=config.d_model,
            out_features=config.d_model,
            bias=config.bias,
        )

        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(
            torch.ones(
                config.max_seq_len,
                config.max_seq_len,
                dtype=torch.bool,
            )
        )

        self.register_buffer(
            "causal_mask",
            causal_mask.view(
                1,
                1,
                config.max_seq_len,
                config.max_seq_len,
            ),
            persistent=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Apply multi-head causal self-attention.

        Expected input and output shape:
            (batch_size, sequence_length, d_model)
        """

        if inputs.ndim != 3:
            raise ValueError(
                "CausalSelfAttention expects shape "
                "(batch_size, sequence_length, d_model). "
                f"Received {tuple(inputs.shape)}."
            )

        batch_size, sequence_length, model_width = inputs.shape

        if model_width != self.config.d_model:
            raise ValueError(
                "The final input dimension must match d_model. "
                f"Expected {self.config.d_model}, "
                f"received {model_width}."
            )

        if sequence_length > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds "
                f"the configured maximum of "
                f"{self.config.max_seq_len}."
            )

        qkv = self.qkv_projection(inputs)

        queries, keys, values = qkv.chunk(
            chunks=3,
            dim=-1,
        )

        queries = queries.view(
            batch_size,
            sequence_length,
            self.config.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        keys = keys.view(
            batch_size,
            sequence_length,
            self.config.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        values = values.view(
            batch_size,
            sequence_length,
            self.config.n_heads,
            self.head_dim,
        ).transpose(1, 2)

        attention_scores = (
            queries @ keys.transpose(-2, -1)
        ) * (self.head_dim ** -0.5)

        active_mask = self.causal_mask[
            :,
            :,
            :sequence_length,
            :sequence_length,
        ]

        attention_scores = attention_scores.masked_fill(
            ~active_mask,
            torch.finfo(attention_scores.dtype).min,
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=-1,
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        context = attention_weights @ values

        context = (
            context
            .transpose(1, 2)
            .contiguous()
            .view(
                batch_size,
                sequence_length,
                self.config.d_model,
            )
        )

        output = self.output_projection(context)

        return self.output_dropout(output)


class FeedForward(nn.Module):
    """Process each token representation independently."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                in_features=config.d_model,
                out_features=config.d_ff,
                bias=config.bias,
            ),
            nn.GELU(),
            nn.Linear(
                in_features=config.d_ff,
                out_features=config.d_model,
                bias=config.bias,
            ),
            nn.Dropout(config.dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Process token vectors without changing their overall tensor shape.

        Expected shape:
            (batch_size, sequence_length, d_model)
        """

        if inputs.ndim != 3:
            raise ValueError(
                "FeedForward expects shape "
                "(batch_size, sequence_length, d_model). "
                f"Received {tuple(inputs.shape)}."
            )

        return self.network(inputs)


class TransformerBlock(nn.Module):
    """One pre-normalized Transformer block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.config = config

        self.attention_norm = LekaLayerNorm(
            normalized_shape=config.d_model,
        )

        self.attention = CausalSelfAttention(config)

        self.feed_forward_norm = LekaLayerNorm(
            normalized_shape=config.d_model,
        )

        self.feed_forward = FeedForward(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Process token representations through attention and feed-forward layers.

        Expected input and output shape:
            (batch_size, sequence_length, d_model)
        """

        if inputs.ndim != 3:
            raise ValueError(
                "TransformerBlock expects shape "
                "(batch_size, sequence_length, d_model). "
                f"Received {tuple(inputs.shape)}."
            )

        if inputs.shape[-1] != self.config.d_model:
            raise ValueError(
                "The final input dimension must match d_model. "
                f"Expected {self.config.d_model}, "
                f"received {inputs.shape[-1]}."
            )

        inputs = inputs + self.attention(
            self.attention_norm(inputs)
        )

        inputs = inputs + self.feed_forward(
            self.feed_forward_norm(inputs)
        )

        return inputs


class LekaLM(nn.Module):
    """A small decoder-only Transformer language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.config = config

        self.embeddings = TokenPositionEmbedding(config)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(config)
                for _ in range(config.n_layers)
            ]
        )

        self.final_norm = LekaLayerNorm(
            normalized_shape=config.d_model,
        )

        self.lm_head = nn.Linear(
            in_features=config.d_model,
            out_features=config.vocab_size,
            bias=False,
        )

        self.apply(self._initialize_weights)

        if config.tie_embeddings:
            self.lm_head.weight = (
                self.embeddings.token_embedding.weight
            )

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize trainable matrices with small random values."""

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Produce next-token logits and optionally calculate training loss.

        Args:
            input_ids:
                Token IDs with shape
                (batch_size, sequence_length).

            targets:
                Expected next-token IDs with the same shape as input_ids.
                When omitted, loss is not calculated.

        Returns:
            logits:
                Tensor with shape
                (batch_size, sequence_length, vocabulary_size).

            loss:
                Scalar cross-entropy loss when targets are provided,
                otherwise None.
        """

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape "
                "(batch_size, sequence_length). "
                f"Received {tuple(input_ids.shape)}."
            )

        if input_ids.dtype != torch.long:
            raise TypeError(
                "input_ids must use torch.long."
            )

        hidden_states = self.embeddings(input_ids)

        for block in self.blocks:
            hidden_states = block(hidden_states)

        hidden_states = self.final_norm(hidden_states)

        logits = self.lm_head(hidden_states)

        loss: torch.Tensor | None = None

        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    "targets must have the same shape as input_ids. "
                    f"input_ids={tuple(input_ids.shape)}, "
                    f"targets={tuple(targets.shape)}."
                )

            if targets.dtype != torch.long:
                raise TypeError(
                    "targets must use torch.long."
                )

            if targets.device != input_ids.device:
                raise ValueError(
                    "targets and input_ids must be on the same device."
                )

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.config.vocab_size,
                ),
                targets.reshape(-1),
            )

        return logits, loss