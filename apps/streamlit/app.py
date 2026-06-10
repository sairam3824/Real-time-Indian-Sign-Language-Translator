from __future__ import annotations

import threading
import time
from pathlib import Path
import sys

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import TorchPredictor
from src.landmarks import LandmarkExtractor
from src.smoothing import GlossBuffer, smooth_with_mlx, speak


class ISLVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.extractor = LandmarkExtractor()
        self.predictor: TorchPredictor | None = None
        self.top3: list[tuple[str, float]] = []
        self.buffer = GlossBuffer()
        self.finalize_detector = GlossBuffer()
        self.smoothed = ""
        self.last_smooth_at = time.monotonic()
        self.model_error: str | None = None
        self.loaded_model_paths: tuple[str, str] | None = None

    def load_model(self, checkpoint: str, labels: str) -> None:
        paths = (checkpoint, labels)
        if self.loaded_model_paths == paths:
            return
        try:
            self.predictor = TorchPredictor(Path(checkpoint), Path(labels))
            self.model_error = None
            self.loaded_model_paths = paths
        except Exception as exc:  # noqa: BLE001 - surface model loading failures in UI.
            self.predictor = None
            self.model_error = str(exc)
            self.loaded_model_paths = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        features = self.extractor.frame_features(image)

        with self.lock:
            if self.predictor is not None:
                top3 = self.predictor.update(features)
                if top3:
                    self.top3 = top3
                    label, confidence = top3[0]
                    if label.upper() in {"FINALIZE", "DONE"}:
                        if self.finalize_detector.update(label, confidence):
                            self.smoothed = smooth_with_mlx(self.buffer.glosses)
                            self.finalize_detector.clear()
                    else:
                        self.buffer.update(label, confidence)
                    if time.monotonic() - self.last_smooth_at >= 3.0 and self.buffer.glosses:
                        self.smoothed = smooth_with_mlx(self.buffer.glosses)
                        self.last_smooth_at = time.monotonic()

                y = 34
                for label, confidence in self.top3:
                    cv2.putText(
                        image,
                        f"{label} {confidence:.2f}",
                        (18, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (24, 220, 24),
                        2,
                    )
                    y += 34

        return av.VideoFrame.from_ndarray(image, format="bgr24")


st.set_page_config(page_title="Real-time ISL Translator", layout="wide")
st.title("Real-time Indian Sign Language Translator")

with st.sidebar:
    st.header("Model")
    checkpoint = st.text_input("Checkpoint", "models/landmark_lstm/best.pt")
    labels = st.text_input("Labels", "models/landmark_lstm/labels.json")
    st.caption("Predictions are buffered at confidence > 0.8 for at least 5 consecutive frames.")

ctx = webrtc_streamer(
    key="isl-webcam",
    mode=WebRtcMode.SENDRECV,
    media_stream_constraints={"video": True, "audio": False},
    video_processor_factory=ISLVideoProcessor,
    async_processing=True,
)

if ctx.video_processor:
    with ctx.video_processor.lock:
        ctx.video_processor.load_model(checkpoint, labels)

col_predictions, col_sentence = st.columns([1, 1])
placeholder_predictions = col_predictions.empty()
placeholder_buffer = col_sentence.empty()
placeholder_sentence = col_sentence.empty()

button_col1, button_col2, button_col3 = st.columns([0.12, 0.12, 0.76])
clear_clicked = button_col1.button("Clear")
smooth_clicked = button_col2.button("Finalize")
speak_clicked = button_col3.button("Speak")

if ctx.video_processor:
    with ctx.video_processor.lock:
        if clear_clicked:
            ctx.video_processor.buffer.clear()
            ctx.video_processor.smoothed = ""
        if smooth_clicked:
            ctx.video_processor.smoothed = smooth_with_mlx(ctx.video_processor.buffer.glosses)
        if speak_clicked:
            speak(ctx.video_processor.smoothed or ctx.video_processor.buffer.text())

        if ctx.video_processor.model_error:
            st.warning(f"Model not loaded yet: {ctx.video_processor.model_error}")

        with placeholder_predictions.container():
            st.subheader("Top Predictions")
            if ctx.video_processor.top3:
                for label, confidence in ctx.video_processor.top3:
                    st.write(f"{label}: {confidence:.2f}")
                    st.progress(min(max(confidence, 0.0), 1.0))
            else:
                st.info("Waiting for 30 frames and a loaded checkpoint.")

        placeholder_buffer.metric("Gloss Buffer", ctx.video_processor.buffer.text() or "...")
        placeholder_sentence.text_area(
            "Smoothed Sentence",
            value=ctx.video_processor.smoothed,
            height=140,
        )
