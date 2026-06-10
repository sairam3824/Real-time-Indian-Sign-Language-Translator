# Real-time Indian Sign Language Translator

A research prototype for recognizing isolated Indian Sign Language (ISL) glosses from webcam video. The Python pipeline extracts MediaPipe hand and pose landmarks, trains a lightweight PyTorch BiLSTM classifier, and can run predictions in a Streamlit webcam UI. A SwiftUI/CoreML scaffold is included for macOS experimentation.

> This project is not a certified interpretation tool. Accuracy depends on the training data, lighting, camera angle, signer variation, and the gloss vocabulary you train.

## Features

- Privacy-friendly landmark features instead of raw-video model input
- Webcam recording script for collecting custom gloss samples
- MediaPipe preprocessing into fixed-length NumPy landmark sequences
- Stratified train, validation, and test manifest generation
- PyTorch BiLSTM classifier with temporal attention pooling
- Streamlit real-time demo with gloss buffering, sentence smoothing, and speech output
- Optional CoreML export path for the SwiftUI macOS prototype

## Repository Layout

```text
apps/
  streamlit/      Python webcam demo
  swiftui/        macOS SwiftUI/CoreML prototype scaffold
data/
  raw/            Local raw recordings and dataset metadata
  processed/      Generated landmark arrays and manifests
docs/             Data collection notes and flip-safe gloss list
models/           Generated checkpoints and exported models
scripts/          Dataset, preprocessing, training, eval, and export CLIs
src/              Shared landmark, data, model, inference, and smoothing code
```

Large generated files are intentionally ignored by git. Keep only small metadata files such as `data/raw/DATASET_SOURCE.json`.

## Requirements

- Python 3.10 or newer
- Webcam access for recording or real-time inference
- macOS for the included `say` speech command and optional SwiftUI/CoreML app

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`mediapipe` and `opencv-python` are required for recording/preprocessing/live webcam extraction. Training and evaluation from existing `.npy` landmarks do not require importing MediaPipe at runtime.

## Run the Streamlit Demo

Train or place a checkpoint at `models/landmark_lstm/best.pt` and a label map at `models/landmark_lstm/labels.json`, then run:

```bash
streamlit run apps/streamlit/app.py
```

The app waits until it has a full landmark window before showing predictions. Use the sidebar to point at a different checkpoint or labels file.

## Training Workflow

1. Record samples for each gloss:

```bash
python scripts/record.py --gloss HELLO --samples 30 --seconds 2.5 --output-dir data/raw/self_recorded
```

2. Extract MediaPipe landmarks:

```bash
python scripts/preprocess.py \
  --input-dir data/raw/self_recorded \
  --output-dir data/processed \
  --split train \
  --flip-safe-glosses docs/flip_safe_glosses.txt
```

3. Create train, validation, and test manifests:

```bash
python scripts/split_manifest.py \
  --manifest data/processed/train.csv \
  --output-dir data/processed
```

4. Train the classifier:

```bash
python scripts/train.py \
  --train-manifest data/processed/train.csv \
  --val-manifest data/processed/val.csv \
  --output-dir models/landmark_lstm
```

5. Evaluate accuracy and latency:

```bash
python scripts/eval.py \
  --checkpoint models/landmark_lstm/best.pt \
  --labels models/landmark_lstm/labels.json \
  --test-manifest data/processed/test.csv
```

6. Export to CoreML for the SwiftUI prototype:

```bash
python scripts/export_coreml.py \
  --checkpoint models/landmark_lstm/best.pt \
  --labels models/landmark_lstm/labels.json \
  --output models/ISLLandmarkLSTM.mlpackage
```

## Data Notes

Use `scripts/download_isl.py` to document or fetch supported public sources, or record your own data with `scripts/record.py`. Review dataset licenses before training or redistributing any dataset-derived artifacts.

For self-recording guidance, see `docs/SELF_RECORD_PROTOCOL.md`. Add only signs that are safe to mirror to `docs/flip_safe_glosses.txt`; one-handed or direction-sensitive signs may change meaning when flipped.

## Development Checks

Quick syntax check:

```bash
python -m compileall src scripts apps/streamlit
```

The repository includes `pyproject.toml` settings for pytest discovery and Ruff line length if you add those tools locally.

## License

This project is licensed under the MIT License. See `LICENSE` for the full license text.
