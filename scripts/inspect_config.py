from lekalm.config import ModelConfig

def main() -> None:
    config = ModelConfig()
    breakdown = config.parameter_breakdown()

    print("===== LekaLM v0 configuration =====")
    print(f"Vocabulary size:       {config.vocab_size:,}")
    print(f"Maximum sequence:      {config.max_seq_len:,}")
    print(f"Transformer layers:    {config.n_layers}")
    print(f"Model width:           {config.d_model}")
    print(f"Attention heads:       {config.n_heads}")
    print(f"Dimension per head:    {config.head_dim}")
    print(f"MLP width:             {config.d_ff}")
    print(f"Dropout:               {config.dropout}")
    print(f"Tied embeddings:       {config.tie_embeddings}")

    print()
    print("===== Parameter estimate =====")

    for name, count in breakdown.items():
        readable_name = name.replace("_", " ").title()
        print(f"{readable_name:<28} {count:>12,}")


if __name__ == "__main__":
    main()