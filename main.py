#!/usr/bin/env python3
"""
Privacy-Preserving Face Anonymization Tool (OpenCV Haar Cascade + Gaussian blur / pixelation).

Detects frontal faces in every frame of a video (or a webcam stream) and hides them.

Examples
    python main.py --input input.mp4 --output results/out.mp4 --config config.yaml
    python main.py --input input.mp4 --output out.mp4 --method pixelate --report results/benchmark.json
    python main.py --input 0 --output webcam_out.mp4 --max-frames 300      # local webcam (index 0)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULTS = {
    "method": "gaussian",      # gaussian | pixelate | solid
    "padding": 0.20,           # box expansion ratio on every side
    "blur_kernel": 51,         # Gaussian kernel size (odd)
    "pixelation_scale": 0.08,  # down-sampling ratio for pixelation
    "scale_factor": 1.1,       # Haar image-pyramid step
    "min_neighbors": 5,        # Haar detection selectivity
    "min_face_size": 30,       # smallest face in pixels
}

_CASCADE = None


def read_config(path=None, **overrides):
    cfg = dict(DEFAULTS)
    if path and Path(path).exists():
        try:
            import yaml
        except ImportError as e:
            raise RuntimeError("Install PyYAML: pip install pyyaml") from e
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        unknown = set(data) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg.update(data)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg["method"] not in ("gaussian", "pixelate", "solid"):
        raise ValueError("method must be 'gaussian', 'pixelate' or 'solid'")
    return cfg


def get_cascade():
    global _CASCADE
    if _CASCADE is None:
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(f"OpenCV {cv2.__version__} has no Haar CascadeClassifier. Install OpenCV 4.x: pip install \"opencv-python<5\"")
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        _CASCADE = cv2.CascadeClassifier(str(path))
        if _CASCADE.empty():
            raise RuntimeError(f"Could not load Haar Cascade from {path}")
    return _CASCADE


def detect_faces(frame, cfg=None, cascade=None):
    """Return a list of (x, y, w, h) boxes found by the Haar Cascade."""
    cfg = cfg or DEFAULTS
    cascade = cascade or get_cascade()
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    s = int(cfg["min_face_size"])
    boxes = cascade.detectMultiScale(gray, scaleFactor=float(cfg["scale_factor"]),
                                     minNeighbors=int(cfg["min_neighbors"]), minSize=(s, s))
    return [tuple(map(int, b)) for b in boxes]


def expand_box(box, shape, padding=0.20):
    x, y, w, h = map(int, box)
    H, W = shape[:2]
    px, py = int(round(w * padding)), int(round(h * padding))
    x1, y1 = max(0, x - px), max(0, y - py)
    x2, y2 = min(W, x + w + px), min(H, y + h + py)
    return x1, y1, x2 - x1, y2 - y1


def gaussian_params(h, w, kernel=51):
    """Kernel size actually used for an h x w region and the sigma OpenCV derives from it."""
    k = max(3, int(kernel))
    k += (k % 2 == 0)
    max_k = min(h, w)
    max_k -= (max_k % 2 == 0)
    if max_k < 3:
        return None, None
    k = min(k, max_k)
    k -= (k % 2 == 0)
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8     # OpenCV's rule when sigma = 0
    return k, sigma


def anonymize_region(roi, cfg):
    h, w = roi.shape[:2]
    if cfg["method"] == "gaussian":
        k, _ = gaussian_params(h, w, cfg["blur_kernel"])
        if k is None:
            return cv2.resize(cv2.resize(roi, (1, 1)), (w, h), interpolation=cv2.INTER_NEAREST)
        return cv2.GaussianBlur(roi, (k, k), 0)
    if cfg["method"] == "pixelate":
        s = float(cfg["pixelation_scale"])
        small = cv2.resize(roi, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.zeros_like(roi)


def anonymize_frame(frame, boxes, cfg=None):
    """Return (anonymized copy of frame, list of applied expanded boxes)."""
    cfg = cfg or DEFAULTS
    out = frame.copy()
    applied = []
    for box in boxes:
        x, y, w, h = expand_box(box, out.shape, cfg["padding"])
        if w <= 0 or h <= 0:
            continue
        out[y:y + h, x:x + w] = anonymize_region(out[y:y + h, x:x + w], cfg)
        applied.append((x, y, w, h))
    return out, applied



def process_video(input_path, output_path, cfg=None, max_frames=0, quiet=False, frame_skip=1):
    """Detect + anonymize every readable frame. Returns a statistics dictionary."""

    if frame_skip != 1:
        raise ValueError("Privacy mode requires frame_skip=1 so every frame is processed.")

    cfg = cfg or dict(DEFAULTS)
    src = int(input_path) if str(input_path).isdigit() else str(input_path)

    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        raise ValueError(f"Cannot open input: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and np.isfinite(fps) and fps > 0 else 25.0

    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Preserve the frame count reported by video metadata.
    metadata_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Determine the maximum number of frames we intend to process.
    target_frames = (
        min(metadata_frames, max_frames)
        if max_frames and metadata_frames > 0
        else metadata_frames
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (sw, sh)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video; try an .avi path with XVID")

    cascade = get_cascade()

    n = 0
    faces = 0
    t_detect = 0.0
    t_anon = 0.0
    counts = []

    started = time.perf_counter()

    try:
        while True:

            if max_frames and n >= max_frames:
                break

            ok, frame = cap.read()

            if not ok:
                break

            t0 = time.perf_counter()

            boxes = detect_faces(frame, cfg, cascade)

            t1 = time.perf_counter()

            out, _ = anonymize_frame(frame, boxes, cfg)

            t2 = time.perf_counter()

            writer.write(out)

            n += 1
            faces += len(boxes)
            counts.append(len(boxes))

            t_detect += t1 - t0
            t_anon += t2 - t1

            if not quiet and n % 25 == 0:
                print(
                    f"\rframe {n}/{target_frames or '?'}  "
                    f"{n / (time.perf_counter() - started):.2f} FPS",
                    end="",
                    flush=True
                )

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - started

    # Frames actually processed are counted from successful reads.
    frames_not_processed = max(0, target_frames - n) if target_frames else 0

    stats = {
        "input": str(input_path),
        "output": str(output_path),

        "source_width": sw,
        "source_height": sh,
        "source_fps": fps,

        "metadata_frames": metadata_frames,
        "processed_frames": n,
        "frames_not_processed": frames_not_processed,

        "faces_detected_total": faces,
        "mean_faces_per_frame": float(np.mean(counts)) if counts else 0.0,
        "frames_with_zero_detections": int(sum(c == 0 for c in counts)),

        "detection_seconds": t_detect,
        "anonymization_seconds": t_anon,
        "other_seconds": max(0.0, elapsed - t_detect - t_anon),

        "elapsed_seconds": elapsed,
        "processing_fps": n / elapsed if elapsed else 0.0,

        "frame_coverage": n / target_frames if target_frames else None,

        "method": cfg["method"],
        "frame_skip": 1,
    }

    if not quiet:
        print()

    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="Anonymize faces in every video frame using OpenCV.")
    ap.add_argument("--input", required=True, help="video file, or a webcam index such as 0")
    ap.add_argument("--output", required=True, help="output .mp4 path")
    ap.add_argument("--config", default="config.yaml", help="YAML configuration file")
    ap.add_argument("--method", choices=["gaussian", "pixelate", "solid"], help="override config method")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
    ap.add_argument("--report", help="write a JSON benchmark report to this path")
    args = ap.parse_args(argv)
    cfg = read_config(args.config, method=args.method)
    stats = process_video(args.input, args.output, cfg, max_frames=args.max_frames)
    print(json.dumps(stats, indent=2))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps({"config": cfg, **stats}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
