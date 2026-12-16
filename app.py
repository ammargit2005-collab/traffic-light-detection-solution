"""
Streamlit Web Application for Traffic Light Detection & State Classification.

Run locally:
    streamlit run app.py
"""

from pathlib import Path
import tempfile
from typing import Dict, Any

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from model.predict import TrafficLightDetector


st.set_page_config(
    page_title="Traffic Light Detection (AI/ML Graduation Project)",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource
def load_detector(model_path: str) -> TrafficLightDetector:
    """Load and cache the YOLO detector once for maximum performance."""
    return TrafficLightDetector(model_path=model_path)


def render_summary(result: Dict[str, Any]) -> None:
    """Display detection counts, recommended driving action, and inference latency."""
    counts = result["counts"]
    action = result["recommended_action"]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🔴 Red", counts["RED"])
    col2.metric("🟡 Yellow", counts["YELLOW"])
    col3.metric("🟢 Green", counts["GREEN"])
    col4.metric("⚡ Latency", f"{result['inference_time_ms']} ms")

    action_badges = {
        "STOP": "🛑 STOP",
        "CAUTION": "⚠️ CAUTION",
        "GO": "✅ GO",
        "NONE": "➖ NO LIGHT",
    }
    col5.metric("🚗 Action", action_badges.get(action, action))

    if result["detections"]:
        rows = [
            {
                "Light #": idx + 1,
                "State": det["state"],
                "Detection Conf": f"{det['det_confidence']:.1%}",
                "Color State Conf": f"{det['state_confidence']:.1%}",
                "Overall Conf": f"{det['combined_confidence']:.1%}",
                "Bounding Box [x1, y1, x2, y2]": str(det["bbox"]),
            }
            for idx, det in enumerate(result["detections"])
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No traffic lights detected in this frame. Try lowering the confidence threshold or increasing image size.")


def main() -> None:
    st.title("🚦 Traffic Light Detection & State Classification")
    st.caption("Route Academy AI/ML Graduation Project — Powered by YOLOv8 + OpenCV HSV/Spatial Classifier")

    st.sidebar.header("⚙️ Model & Inference Settings")

    model_choice = st.sidebar.selectbox(
        "YOLO Model",
        options=["yolov8n.pt (Fastest)", "yolov8s.pt (Higher Accuracy)", "Custom (.pt / .onnx)"],
        index=0,
    )

    if model_choice.startswith("yolov8n"):
        model_path = "yolov8n.pt"
    elif model_choice.startswith("yolov8s"):
        model_path = "yolov8s.pt"
    else:
        model_path = st.sidebar.text_input("Custom model path", value="yolov8n.pt")

    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    imgsz = st.sidebar.select_slider(
        "YOLO Input Size (px)",
        options=[480, 640, 960],
        value=640,
        help="Larger size improves small/distant traffic light detection; smaller size is faster.",
    )

    apply_clahe = st.sidebar.checkbox(
        "Enhance Low-Light / Glare (CLAHE)",
        value=False,
        help="Useful for night or shadowed dashcam footage.",
    )

    with st.spinner(f"Loading model ({model_path})..."):
        try:
            detector = load_detector(model_path)
            st.sidebar.success(f"Model ready on `{detector.device.upper()}`")
        except Exception as exc:
            st.sidebar.error(f"Failed to load model: {exc}")
            st.stop()

    tab_img, tab_vid, tab_cam = st.tabs(["🖼️ Image Upload", "🎬 Video Upload", "📷 Webcam Capture"])

    with tab_img:
        uploaded_img = st.file_uploader(
            "Upload a dashcam or street image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_img is not None:
            pil_img = Image.open(uploaded_img).convert("RGB")
            result = detector.predict_frame(
                pil_img,
                conf_threshold=conf_threshold,
                imgsz=imgsz,
                apply_clahe=apply_clahe,
            )
            annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Original Image")
                st.image(pil_img, use_container_width=True)
            with c2:
                st.subheader("Detected Traffic Lights")
                st.image(annotated_rgb, use_container_width=True)

            render_summary(result)

    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Upload a dashcam video",
            type=["mp4", "avi", "mov", "mkv"],
        )
        frame_skip = st.slider(
            "Process every N-th frame (higher = faster)",
            min_value=1,
            max_value=5,
            value=2,
        )

        if uploaded_vid is not None and st.button("🚀 Process Video", type="primary"):
            suffix = Path(uploaded_vid.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(uploaded_vid.read())
                input_path = tmp_in.name

            output_path = input_path + "_annotated.mp4"
            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                st.error("Could not open the uploaded video file.")
            else:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                out_fps = max(1.0, fps / frame_skip)

                progress_bar = st.progress(0, text="Processing video frames...")
                frame_preview = st.empty()
                writer = None
                frame_idx = 0
                processed_count = 0
                last_result = None

                try:
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        if frame_idx % frame_skip == 0:
                            last_result = detector.predict_frame(
                                frame,
                                conf_threshold=conf_threshold,
                                imgsz=imgsz,
                                apply_clahe=apply_clahe,
                            )
                            annotated = last_result["annotated_image"]

                            if writer is None:
                                h, w = annotated.shape[:2]
                                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                                writer = cv2.VideoWriter(output_path, fourcc, out_fps, (w, h))

                            writer.write(annotated)
                            processed_count += 1

                            if processed_count % 5 == 0:
                                frame_preview.image(
                                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                    caption=f"Frame {frame_idx}/{total_frames}",
                                    use_container_width=True,
                                )

                        frame_idx += 1
                        progress_bar.progress(
                            min(1.0, frame_idx / total_frames),
                            text=f"Processing frame {frame_idx}/{total_frames}",
                        )
                finally:
                    cap.release()
                    if writer is not None:
                        writer.release()

                progress_bar.empty()
                st.success(f"Finished processing {processed_count} frames!")

                if Path(output_path).exists():
                    with open(output_path, "rb") as f:
                        st.download_button(
                            label="⬇️ Download Annotated Video",
                            data=f.read(),
                            file_name="traffic_light_detected.mp4",
                            mime="video/mp4",
                        )
                    if last_result is not None:
                        render_summary(last_result)

                Path(input_path).unlink(missing_ok=True)
                Path(output_path).unlink(missing_ok=True)

    with tab_cam:
        cam_img = st.camera_input("Take a photo using your webcam")
        if cam_img is not None:
            pil_cam = Image.open(cam_img).convert("RGB")
            result = detector.predict_frame(
                pil_cam,
                conf_threshold=conf_threshold,
                imgsz=imgsz,
                apply_clahe=apply_clahe,
            )
            annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, caption="Webcam Detection Result", use_container_width=True)
            render_summary(result)


if __name__ == "__main__":
    main()
