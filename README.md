# Fire Detection

Real-time fire and smoke detection using YOLO11 and OpenCV.

## Features

- Fire detection
- Smoke detection
- Real-time webcam detection
- Bounding boxes with confidence scores
- High accuracy on common fire/smoke scenarios
- Optional FPS overlay for performance monitoring

## Tech Stack

- Python
- YOLO11 (Ultralytics)
- OpenCV
- PyTorch

## Model

The project uses a YOLO11 model fine-tuned on a fire and smoke dataset.

- `yolo11n.pt` — pretrained YOLO11 model
- `best.pt` — trained fire and smoke detection model

After loading, the script prints the model path and class names so you can verify it loaded correctly.

## Setup & Run

1. Install dependencies:

```bash
uv sync
```

2. Run the detection script:

```bash
python main.py
```

Or with a specific camera:

```bash
python main.py --camera 1
```

Adjust confidence threshold (default 0.25):

```bash
python main.py --conf 0.4
```

Overlay approximate FPS on the frame:

```bash
python main.py --show-fps
```

Press `q` to quit the webcam window. Click the OpenCV window first if the key does not register immediately.

## Notes

- Requires a working webcam.
- Make sure `best.pt` is present in the project root (the script will exit with a clear error if it is missing).
- For best results, ensure good lighting conditions.
- Model works best with clear visibility of potential fire/smoke sources.
- Camera resources are always released, even if inference fails.
- Confidence threshold can be set via the `--conf` flag (default 0.25). Lower values increase sensitivity but may raise false positives. A value around 0.4–0.5 often balances accuracy for fire/smoke scenes.
- Use the `--camera` flag to select a different device if the default (0) does not work.
- The `--show-fps` flag displays an approximate frames-per-second overlay to help tune performance.
- Tip: If you have a CUDA-capable GPU, the Ultralytics YOLO model will automatically use it for faster inference when available.
- Tip: On CPU-only systems, reduce input resolution in `main.py` (look for the commented CAP_PROP lines) to improve FPS.
- Tip: Check the printed class names after startup to confirm the model expects the classes you care about (typically fire and smoke).
- Tip: For consistent results across machines, pin the ultralytics and opencv-python versions in your environment.
- Tip: The first few frames after startup may be slower while the model warms up; subsequent frames should be faster.
- Tip: For multi-camera setups, run separate processes or modify the script to cycle through available devices.
- Tip: To process a video file instead of a live webcam, change `cv2.VideoCapture(camera_index)` in `main.py` to `cv2.VideoCapture('path/to/video.mp4')`.
- Tip: Monitor GPU memory usage with `nvidia-smi` if running on CUDA; high resolution frames can increase VRAM consumption.
- Tip: On macOS, grant camera permission to Terminal/Python in System Settings > Privacy & Security > Camera if the webcam fails to open.
- Tip: Ensure the display window has keyboard focus so the quit key is captured reliably.
- Tip: For video file input, the script will exit cleanly when the video ends (no more frames).
- Tip: For production monitoring, consider adding a logging handler instead of print statements and integrate with a notification service on detection.

## Troubleshooting

- **Webcam won't open**: Try `python main.py --camera 1` (or other indices). Make sure no other application is using the camera. On macOS, check camera permissions.
- **Low FPS / lag**: Uncomment the resolution and FPS lines in `main.py` to reduce load.
- **Model not found**: Confirm `best.pt` is in the same directory as `main.py`.
- **Import errors**: Run `uv sync` again to ensure all dependencies are installed.
- **Too many false positives**: Increase the confidence threshold with `--conf 0.5` (or higher).
- **High false negatives**: Lower the confidence threshold slightly (e.g. `--conf 0.2`) and ensure the scene is well-lit.
- **GPU not being used**: Ensure you have a CUDA-compatible PyTorch install (`torch.cuda.is_available()` should return True). Reinstall torch with the appropriate CUDA index if needed.

A Jupyter notebook (`app.ipynb`) is also included for interactive experimentation.

---
*Last updated: 2026-12-26*
