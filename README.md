# AI Audio Detection

A simple Python-based classifier to distinguish AI-generated speech from human voice.

## Setup

1. Activate the project virtual environment:

```bash
source venv_ai_voice/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

- Train the detector:

```bash
python detector.py train dataset model.pkl
```

- Evaluate the detector:

```bash
python detector.py evaluate dataset model.pkl
```

- Predict a new audio sample:

```bash
python detector.py predict <audio_file> model.pkl
```

## Notes

- Supported audio formats: WAV, MP3, FLAC, OGG, M4A.
- Uses `librosa` for feature extraction and `scikit-learn` for model training.
