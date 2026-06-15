import argparse
from pathlib import Path

README_TEXT = """
This directory is a labeled dataset for AI voice detection.

Place human audio examples in the `human/` folder and AI-generated audio examples in the `ai/` folder.

Requirements:
- at least 50 files in each folder for training and evaluation
- supported extensions: .wav, .mp3, .flac, .ogg, .m4a

Use `python detector.py train <dataset_dir> <model_path>` to train a model.
"""


def create_dataset_skeleton(dataset_dir: Path) -> None:
    dataset_dir = dataset_dir.resolve()
    if dataset_dir.exists() and not dataset_dir.is_dir():
        raise FileExistsError(f"Path exists and is not a directory: {dataset_dir}")

    human_dir = dataset_dir / "human"
    ai_dir = dataset_dir / "ai"
    human_dir.mkdir(parents=True, exist_ok=True)
    ai_dir.mkdir(parents=True, exist_ok=True)

    readme_path = dataset_dir / "README.txt"
    if not readme_path.exists():
        readme_path.write_text(README_TEXT.strip() + "\n")

    gitkeep_human = human_dir / ".gitkeep"
    gitkeep_ai = ai_dir / ".gitkeep"
    gitkeep_human.write_text("")
    gitkeep_ai.write_text("")

    print(f"Created dataset skeleton at: {dataset_dir}")
    print(f"  - {human_dir}")
    print(f"  - {ai_dir}")
    print("Add audio files to the folders and then train your model with detector.py.")


def main():
    parser = argparse.ArgumentParser(description="Create a labeled dataset skeleton for AI voice detection.")
    parser.add_argument("dataset_dir", help="Directory to create for the labeled dataset")
    args = parser.parse_args()

    create_dataset_skeleton(Path(args.dataset_dir))


if __name__ == "__main__":
    main()
