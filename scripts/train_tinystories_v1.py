from pathlib import Path

import train_tinystories as trainer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tinystories_v1"
)

CHECKPOINT_DIRECTORY = (
    PROJECT_ROOT
    / "checkpoints"
    / "tinystories_v1"
)


def configure_v1_training() -> None:
    """
    Point the existing TinyStories trainer at the cleaned v1 dataset.

    The model architecture and training configuration remain identical
    to v0 so that the two runs can be compared fairly.
    """

    trainer.DATA_DIRECTORY = DATA_DIRECTORY

    trainer.TRAIN_PATH = (
        DATA_DIRECTORY
        / "train.bin"
    )

    trainer.VALIDATION_PATH = (
        DATA_DIRECTORY
        / "validation.bin"
    )

    trainer.METADATA_PATH = (
        DATA_DIRECTORY
        / "metadata.json"
    )

    trainer.TOKENIZER_PATH = (
        PROJECT_ROOT
        / "tokenizer"
        / "lekalm_v1_tokenizer.json"
    )

    trainer.CHECKPOINT_DIRECTORY = (
        CHECKPOINT_DIRECTORY
    )

    trainer.LATEST_CHECKPOINT_PATH = (
        CHECKPOINT_DIRECTORY
        / "latest.pt"
    )

    trainer.BEST_CHECKPOINT_PATH = (
        CHECKPOINT_DIRECTORY
        / "best.pt"
    )

    trainer.HISTORY_PATH = (
        CHECKPOINT_DIRECTORY
        / "history.json"
    )


def main() -> None:
    configure_v1_training()

    trainer.main()


if __name__ == "__main__":
    main()