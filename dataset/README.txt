This directory is a labeled dataset for AI voice detection.

Place human audio examples in the `human/` folder and AI-generated audio examples in the `ai/` folder.

Requirements:
- at least 50 files in each folder for training and evaluation
- supported extensions: .wav, .mp3, .flac, .ogg, .m4a

Use `python detector.py train <dataset_dir> <model_path>` to train a model.
