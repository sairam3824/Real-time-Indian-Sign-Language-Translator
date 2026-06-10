# Streamlit Webcam App

This is the Python-only realtime prototype. It is easier to run than the native app and is useful while collecting data and validating a PyTorch checkpoint.

## Run

From the repo root:

```bash
pip install -r requirements.txt
streamlit run apps/streamlit/app.py
```

Expected model files:

- `models/landmark_lstm/best.pt`
- `models/landmark_lstm/labels.json`

The app extracts MediaPipe hand and pose landmarks from the webcam stream, runs the `LandmarkLSTM`, shows top-3 gloss predictions, buffers stable predictions above `0.8`, and can smooth the gloss sequence with local MLX-LM.

## Notes

- Browser webcam permissions are required.
- Streamlit WebRTC adds latency compared with the SwiftUI/CoreML app.
- The first MLX-LM grammar smoothing call may download or load the local model and can take longer than later calls.
