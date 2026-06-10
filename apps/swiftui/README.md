# SwiftUI macOS App

This is the preferred M1 showcase path: webcam capture with AVFoundation, landmark extraction, CoreML inference, gloss buffering, and local sentence smoothing. The Python Streamlit app is included for faster iteration, but this native app is the lower-latency target.

## Target

- macOS 13+
- Apple Silicon Mac recommended
- Xcode 15+
- Exported model at `models/ISLLandmarkLSTM.mlpackage`

## Build Steps

1. Train and export the model from the repo root:

   ```bash
   python scripts/train.py --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv
   python scripts/export_coreml.py --output models/ISLLandmarkLSTM.mlpackage
   ```

2. Create an Xcode macOS SwiftUI app named `ISLTranslator`.

3. Add the Swift files from this folder to the app target.

4. Drag `models/ISLLandmarkLSTM.mlpackage` into the Xcode project and confirm it is included in the app target.

5. Add a MediaPipe Tasks Swift dependency for hand/pose landmarks, or bridge the Python landmark server during early prototyping. The app code expects a `LandmarkProvider` that returns a 30-frame rolling window with 192 features per frame:

   - left hand: 21 landmarks * xyz
   - right hand: 21 landmarks * xyz
   - pose: 33 landmarks * xy

6. Run on a physical Mac with webcam permissions enabled.

## Why SwiftUI/CoreML

The LSTM is small, but moving the classification window through CoreML keeps the hot path predictable on Apple Silicon. MediaPipe landmark extraction remains the dominant cost; CoreML inference should be comfortably under 100 ms per 30-frame window on M1-class hardware.

## Files

- `ISLTranslatorApp.swift`: app entry.
- `ContentView.swift`: live preview, predictions, buffer, sentence panel, clear/speak buttons.
- `CameraManager.swift`: AVFoundation webcam capture.
- `CoreMLPredictor.swift`: typed CoreML wrapper around `ISLLandmarkLSTM`.
- `LandmarkProvider.swift`: protocol and placeholder for MediaPipe Tasks integration.
- `SentenceAssembler.swift`: confidence/consecutive-frame buffering and `say` integration.
