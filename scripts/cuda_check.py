import torch


def main() -> None:
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch does not see NVIDIA GPU.")

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}")

    properties = torch.cuda.get_device_properties(device)
    total_vram_gb = properties.total_memory / (1024**3)
    print(f"VRAM: {total_vram_gb:.2f} GB")

    # Two tensors directly onto the gpu
    left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    right = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)

    result = left @ right

    print("Matrix multiplication result:")
    print(result)
    print(f"Result device: {result.device}")


if __name__ == "__main__":
    main()