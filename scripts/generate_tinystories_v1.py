from pathlib import Path

import generate_tinystories_v2 as generator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    generator.CHECKPOINT_PATH = (
        PROJECT_ROOT
        / "checkpoints"
        / "tinystories_v1"
        / "best.pt"
    )

    generator.main()


if __name__ == "__main__":
    main()