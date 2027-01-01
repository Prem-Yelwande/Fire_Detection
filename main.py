"""Real-time fire and smoke detection using a fine-tuned YOLO11 model and OpenCV.

Opens the default webcam, runs inference on each frame, draws bounding boxes,
and displays the annotated result. Press 'q' to exit.

Usage:
    python main.py                  # use default camera (index 0) and conf 0.25
    python main.py --camera 1       # use camera index 1
    python main.py --conf 0.4       # higher confidence to reduce false positives
    python main.py --show-fps       # overlay approximate FPS on the frame
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# Resolve weights next to this script so the process works from any cwd.
MODEL_PATH: Path = Path(__file__).resolve().parent / "best.pt"
# Typical class names in a fine-tuned fire/smoke model include 'fire' and 'smoke'.
# Verify via model.names after loading.

# Default confidence threshold for detections. Lower values increase sensitivity
# but may raise false positives. Typical range: 0.2-0.5.
# For fire/smoke, 0.25-0.4 often works well depending on lighting and camera quality.
# Adjust based on false positive rate observed during testing.
DEFAULT_CONF_THRESHOLD: float = 0.25

# Window title shown in the OpenCV display.
WINDOW_TITLE: str = "Fire and Smoke Detection"

# Key used to quit the detection loop.
# Note: the OpenCV window must have keyboard focus for the quit key to be registered
# on some platforms; click the window first if 'q' appears unresponsive.
QUIT_KEY: int = ord("q")

# Placeholder flag for future feature: save annotated frames to disk.
# Currently unused; set to True and implement saving logic if needed for evidence collection.
SAVE_FRAMES: bool = False


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for camera, confidence, and display options."""
    parser = argparse.ArgumentParser(description="Real-time fire and smoke detection")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=f"Confidence threshold for detections (default: {DEFAULT_CONF_THRESHOLD})",
    )
    parser.add_argument(
        "--show-fps",
        action="store_true",
        help="Overlay approximate frames-per-second on the display window",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_index: int = args.camera
    conf_threshold: float = args.conf
    show_fps: bool = args.show_fps

    if camera_index < 0:
        print(f"Error: Camera index must be non-negative (got {camera_index}).")
        print("Use --camera 0 for the default webcam, or a higher index for other devices.")
        sys.exit(1)

    if not (0.0 < conf_threshold <= 1.0):
        print(f"Error: Confidence threshold must be between 0 (exclusive) and 1 (inclusive) (got {conf_threshold})")
        print("Tip: start with 0.25-0.4 and raise if you see too many false positives.")
        sys.exit(1)

    if not MODEL_PATH.is_file():
        print(f"Error: model weights not found at {MODEL_PATH}")
        print("Please ensure 'best.pt' is in the same directory as this script.")
        print("You can train your own or download a suitable YOLO11 fire/smoke weights file.")
        sys.exit(1)

    # Load the trained fire & smoke detection model (classes typically include fire and smoke).
    # Note: the first inference call may be slower due to model warm-up on CPU/GPU.
    # Verify class names after load to confirm the correct weights were used.
    try:
        model = YOLO(str(MODEL_PATH))
        # Print class names and path so users can verify the model loaded correctly.
        print(f"Loaded model from: {MODEL_PATH}")
        print(f"Loaded model classes: {model.names}")
        print(f"Number of classes: {len(model.names)}")
        # Report device being used for inference (helps users confirm GPU usage).
        device = next(model.model.parameters()).device if hasattr(model, 'model') else 'cpu'
        print(f"Inference device: {device}")
    except Exception as e:
        print(f"Error: Failed to load YOLO model from {MODEL_PATH}: {e}")
        print("Check that the weights file is valid and ultralytics is installed correctly.")
        print("Also verify the file is not corrupted and that the ultralytics version supports YOLO11.")
        sys.exit(1)

    # Open webcam
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(
            f"Error: Could not open webcam (index {camera_index}). "
            "Please check that a camera is connected, not in use by another app, and accessible."
        )
        print("Tip: try a different index with --camera N if you have multiple devices.")
        print("Tip: on Linux, ensure your user is in the 'video' group (e.g. sudo usermod -aG video $USER) or check /dev/video* permissions.")
        print("Tip: close other apps (Zoom, Teams, browser) that may have locked the camera.")
        print("Tip: on macOS, grant camera permission to the terminal/Python in System Settings > Privacy & Security > Camera.")
        print("Tip: on Windows, check Privacy & security > Camera and ensure desktop apps are allowed. Also try running the terminal as Administrator if access is denied.")
        print("Tip: verify the camera works in another app first to rule out hardware issues.")
        print("Tip: If using a virtual machine, enable USB webcam passthrough.")
        print("Tip: Restart the terminal session after changing group membership or permissions.")
        sys.exit(1)

    # Optional: reduce resolution for smoother real-time performance on lower-end hardware.
    # Uncomment the lines below if you experience lag (also lowers CPU/GPU load).
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    # cap.set(cv2.CAP_PROP_FPS, 15)  # lower FPS can help on weaker machines

    print("Starting real-time fire and smoke detection...")
    print(f"Using camera index: {camera_index}")
    print(f"Window title: {WINDOW_TITLE}")
    print(f"Confidence threshold: {conf_threshold} (adjust with --conf to tune sensitivity)")
    if show_fps:
        print("FPS overlay enabled (approximate, based on wall-clock time between frames).")
        print("Note: FPS is smoothed with an exponential moving average for a more stable display.")
    print("Press 'q' to quit the detection window.")
    print("Note: the first frame may take longer while the model warms up.")
    print("Tip: For better performance on low-end hardware, consider lowering resolution (see comments above).")
    print("Tip: ensure good lighting and clear view of potential fire/smoke sources for best results.")
    print("Tip: a CUDA GPU will be used automatically if available for faster inference.")
    print("Tip: Press Ctrl+C in the terminal as an alternative way to stop if the window loses focus.")
    print("Tip: If FPS is consistently low, reduce input resolution or run on a machine with a dedicated GPU.")
    if SAVE_FRAMES:
        print("Note: SAVE_FRAMES is enabled but frame-saving logic is not yet implemented.")

    prev_time = time.perf_counter()
    smoothed_fps = 0.0  # exponential moving average for stable FPS display
    alpha = 0.1  # smoothing factor (lower = smoother, slower to react to changes)
    frame_count = 0  # track how many frames were successfully processed
    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None or frame.size == 0:
                print("Failed to grab a valid frame from webcam. Exiting.")
                break

            frame_count += 1

            # Run inference with configurable confidence. Catch inference errors
            # so a single bad frame does not crash the whole session.
            try:
                results = model(frame, conf=conf_threshold)
            except Exception as infer_err:
                print(f"Inference error on frame: {infer_err}. Skipping frame.")
                continue

            # Draw bounding boxes and labels
            annotated_frame = results[0].plot()

            # Optional FPS overlay (smoothed with exponential moving average for stability).
            # Instantaneous FPS fluctuates with system load; EMA provides a more readable value.
            # Lower alpha values produce smoother but less responsive FPS readings.
            # Green text is used for high visibility on typical video backgrounds.
            # Alpha=0.1 balances responsiveness and smoothness for real-time display.
            # The EMA is initialized to 0 and converges after a few frames.
            if show_fps:
                curr_time = time.perf_counter()
                instant_fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
                prev_time = curr_time
                smoothed_fps = alpha * instant_fps + (1 - alpha) * smoothed_fps
                cv2.putText(
                    annotated_frame,
                    f"FPS: {smoothed_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # Display the result
            cv2.imshow(WINDOW_TITLE, annotated_frame)

            # Exit on quit key (ensure the OpenCV window has focus)
            if cv2.waitKey(1) & 0xFF == QUIT_KEY:
                break
    finally:
        # Always release the device and destroy windows, including when inference raises or the user quits.
        # This helps avoid camera locks on subsequent runs and ensures clean shutdown.
        cap.release()
        cv2.destroyAllWindows()
        print(f"Detection stopped. Processed {frame_count} frames.")
        print("Webcam and windows released successfully.")
        print("Tip: if the camera stays locked, restart your terminal or check for other processes using it.")
        if frame_count == 0:
            print("Note: No frames were processed. Check camera connection and permissions.")


if __name__ == "__main__":
    main()
