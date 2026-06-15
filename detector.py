import argparse
import datetime
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import joblib
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
FEATURE_NAMES = [
    "duration",
    "pitch_mean",
    "pitch_std",
    "pitch_voiced_ratio",
    "spectral_centroid_mean",
    "spectral_bandwidth_mean",
    "rolloff_mean",
    "rms_mean",
    "zcr_mean",
    "spectral_flux_mean",
    "contrast_mean",
    "mfcc_variance",
    "chroma_mean",
    "tonnetz_mean",
]
LABEL_MAP = {"human": 0, "ai": 1}


def load_audio(audio_path):
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Audio path is not a regular file: {path}")

    try:
        return librosa.load(str(path), sr=None)
    except Exception as exc:
        if path.suffix.lower() == ".mp3":
            ffmpeg_exe = ffmpeg.get_ffmpeg_exe()
            command = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                "22050",
                "-",
            ]
            process = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if process.returncode != 0:
                raise RuntimeError(
                    "Could not decode MP3 with ffmpeg: "
                    + process.stderr.decode(errors="ignore")
                )

            samples = np.frombuffer(process.stdout, dtype=np.float32)
            if samples.size == 0:
                raise RuntimeError("FFmpeg decoded no audio data from the MP3 file.")

            return samples, 22050

        raise RuntimeError(f"Unable to load audio file {path}: {exc}") from exc


def compute_spectral_flux(y, n_fft=2048, hop_length=512):
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    flux = np.sqrt(np.sum(np.diff(stft, axis=1) ** 2, axis=0))
    return float(np.mean(flux)) if flux.size else 0.0


def extract_audio_features(audio_path):
    y, sr = load_audio(audio_path)
    if y.ndim > 1:
        y = librosa.to_mono(y)
    y = y.astype(np.float32)

    duration = float(librosa.get_duration(y=y, sr=sr))
    zcr = librosa.feature.zero_crossing_rate(y)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rmse = librosa.feature.rms(y=y)
    try:
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    except Exception:
        try:
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=4)
        except Exception:
            contrast = np.zeros((1, 1), dtype=np.float32)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    spectral_flux = compute_spectral_flux(y)

    try:
        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=500)
        voiced_flag = voiced_flag.astype(float)
        pitch_values = f0[~np.isnan(f0)]
        pitch_mean = float(np.mean(pitch_values)) if pitch_values.size else 0.0
        pitch_std = float(np.std(pitch_values)) if pitch_values.size else 0.0
        voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag.size else 0.0
    except Exception:
        pitch_mean = 0.0
        pitch_std = 0.0
        voiced_ratio = 0.0

    return {
        "duration": duration,
        "pitch_mean": pitch_mean,
        "pitch_std": pitch_std,
        "pitch_voiced_ratio": voiced_ratio,
        "spectral_centroid_mean": float(np.mean(centroid)) if centroid.size else 0.0,
        "spectral_bandwidth_mean": float(np.mean(bandwidth)) if bandwidth.size else 0.0,
        "rolloff_mean": float(np.mean(rolloff)) if rolloff.size else 0.0,
        "rms_mean": float(np.mean(rmse)) if rmse.size else 0.0,
        "zcr_mean": float(np.mean(zcr)) if zcr.size else 0.0,
        "spectral_flux_mean": spectral_flux,
        "contrast_mean": float(np.mean(contrast)) if contrast.size else 0.0,
        "mfcc_variance": float(np.var(mfcc)) if mfcc.size else 0.0,
        "chroma_mean": float(np.mean(chroma)) if chroma.size else 0.0,
        "tonnetz_mean": float(np.mean(tonnetz)) if tonnetz.size else 0.0,
    }


def feature_vector(feature_dict):
    return np.array([feature_dict[name] for name in FEATURE_NAMES], dtype=np.float32)


def heuristic_ai_score(features):
    score = 0.0
    score += 1.5 if features["pitch_std"] < 30 else 0.0
    score += 1.0 if features["mfcc_variance"] < 12000 else 0.0
    score += 1.0 if features["spectral_flux_mean"] < 35 else 0.0
    score += 1.0 if features["contrast_mean"] < 28 else 0.0
    score += 0.5 if features["zcr_mean"] < 0.07 else 0.0
    score += 0.5 if features["pitch_voiced_ratio"] > 0.85 else 0.0
    score += 0.2 if features["spectral_centroid_mean"] < 1500 else 0.0
    score = max(0.0, min(score, 5.0))
    return score / 5.0


def heuristic_predict(features):
    ai_score = heuristic_ai_score(features)
    label = "ai" if ai_score >= 0.5 else "human"
    return {
        "label": label,
        "ai_score": round(ai_score, 4),
        "confidence": round(ai_score, 4),
        "features": features,
        "detector": "heuristic",
    }


def validate_dataset(dataset_dir):
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists() or not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    human_dir = dataset_path / "human"
    ai_dir = dataset_path / "ai"
    if not human_dir.is_dir() or not ai_dir.is_dir():
        raise ValueError(
            "Dataset must contain 'human' and 'ai' subdirectories for labeled training and evaluation."
        )

    human_files = sorted(
        [
            p
            for p in human_dir.iterdir()
            if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file()
        ]
    )
    ai_files = sorted(
        [p for p in ai_dir.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file()]
    )

    if len(human_files) < 50 or len(ai_files) < 50:
        raise ValueError(
            "Dataset must contain at least 50 audio files per class in 'human' and 'ai' subfolders. "
            f"Found {len(human_files)} human and {len(ai_files)} ai files."
        )

    return human_files, ai_files


def load_labeled_features(dataset_dir):
    human_files, ai_files = validate_dataset(dataset_dir)
    X = []
    y = []

    for audio_path in human_files:
        features = extract_audio_features(audio_path)
        X.append(feature_vector(features))
        y.append(LABEL_MAP["human"])
        print(f"Loaded {audio_path.name} -> human")

    for audio_path in ai_files:
        features = extract_audio_features(audio_path)
        X.append(feature_vector(features))
        y.append(LABEL_MAP["ai"])
        print(f"Loaded {audio_path.name} -> ai")

    if not X:
        raise ValueError(
            "No labeled audio files found. Create subfolders 'human' and 'ai' with audio files."
        )

    return np.vstack(X), np.array(y, dtype=np.int64), len(human_files), len(ai_files)


def train_detector(dataset_dir, output_path, test_size=0.2, random_state=42):
    X, y, human_count, ai_count = load_labeled_features(dataset_dir)
    print(f"Loaded {human_count} human samples and {ai_count} ai samples.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=500,
                    max_depth=None,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Training complete")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["human", "ai"]))

    importances = pipeline.named_steps["classifier"].feature_importances_
    top_features = sorted(
        zip(FEATURE_NAMES, importances), key=lambda item: item[1], reverse=True
    )[:10]
    print("Top 10 feature importances:")
    for name, importance in top_features:
        print(f"  {name}: {importance:.4f}")

    metadata = {
        "model": pipeline,
        "feature_names": FEATURE_NAMES,
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
        "human_samples": human_count,
        "ai_samples": ai_count,
        "classifier": "RandomForestClassifier",
    }
    joblib.dump(metadata, output_path)
    print(f"Saved detector model to {output_path}")


def load_detector(model_path):
    data = joblib.load(model_path)
    return data["model"], data.get("feature_names", FEATURE_NAMES)


def classify_audio(audio_path, model_path=None):
    features = extract_audio_features(audio_path)
    if model_path:
        model_path_obj = Path(model_path)
        if model_path_obj.exists():
            model, _ = load_detector(model_path)
            vector = feature_vector(features)
            probabilities = None
            ai_score = 0.0
            confidence = 0.0
            try:
                probabilities = model.predict_proba([vector])[0]
                ai_score = float(probabilities[1])
                confidence = float(np.max(probabilities))
            except Exception:
                prediction = model.predict([vector])[0]
                ai_score = float(prediction)
                confidence = 1.0

            label = "ai" if ai_score >= 0.5 else "human"
            return {
                "label": label,
                "ai_score": round(ai_score, 4),
                "confidence": round(confidence, 4),
                "features": features,
                "detector": "model",
            }
        print(
            f"Warning: model file not found at {model_path}. Falling back to heuristic detection.",
            file=sys.stderr,
        )
    else:
        print(
            "Warning: no trained model supplied. Falling back to heuristic detection.",
            file=sys.stderr,
        )

    return heuristic_predict(features)


def evaluate_detector(dataset_dir, model_path):
    X, y, human_count, ai_count = load_labeled_features(dataset_dir)
    print(f"Evaluation dataset loaded: {human_count} human samples, {ai_count} ai samples.")
    model, _ = load_detector(model_path)
    y_pred = model.predict(X)

    try:
        probabilities = model.predict_proba(X)
        ai_scores = probabilities[:, 1]
    except Exception:
        ai_scores = None

    cm = confusion_matrix(y, y_pred)
    precision = precision_score(y, y_pred, pos_label=1)
    recall = recall_score(y, y_pred, pos_label=1)
    f1 = f1_score(y, y_pred, pos_label=1)
    accuracy = accuracy_score(y, y_pred)

    print("Confusion matrix:")
    print(cm)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    if ai_scores is not None:
        print(f"Average AI score: {float(np.mean(ai_scores)):.4f}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Supervised AI voice detection using labeled human and AI audio. "
            "Train a model first instead of relying on heuristic detection."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict",
        help=(
            "Predict whether an audio file is AI-generated using a trained model. "
            "If no model is supplied, a heuristic fallback is used (not recommended)."
        ),
    )
    predict_parser.add_argument("audio_path", help="Path to the audio file")
    predict_parser.add_argument(
        "model_path",
        nargs="?",
        default=None,
        help="Optional path to the trained model file; a model is strongly recommended.",
    )

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract features from a single audio file",
    )
    extract_parser.add_argument("audio_path", help="Path to the audio file")

    train_parser = subparsers.add_parser(
        "train",
        help="Train a detector on a labeled dataset with human and ai subfolders",
    )
    train_parser.add_argument("dataset_dir", help="Dataset directory with subfolders 'human' and 'ai'")
    train_parser.add_argument("model_path", help="Output path for the trained model")

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained model against a labeled dataset",
    )
    evaluate_parser.add_argument("dataset_dir", help="Dataset directory with subfolders 'human' and 'ai'")
    evaluate_parser.add_argument("model_path", help="Path to the trained model file")

    args = parser.parse_args()

    if args.command == "extract":
        features = extract_audio_features(args.audio_path)
        print(features)
        return

    if args.command == "train":
        train_detector(args.dataset_dir, args.model_path)
        return

    if args.command == "evaluate":
        evaluate_detector(args.dataset_dir, args.model_path)
        return

    if args.command == "predict":
        result = classify_audio(args.audio_path, args.model_path)
        print(result)
        return


if __name__ == "__main__":
    main()
