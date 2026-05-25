"""
yolo_processor.py — Oyster Inference Engine

Runs object detection on three source types:
    - Single image file (.jpg, .jpeg, .png, .bmp, .tif, .tiff)
    - Folder of image files (batch mode)
    - Video file (.mp4, .avi, and other OpenCV-supported formats)

Supported inference backends:
    - Local YOLO model (Ultralytics, .pt weights file)
    - Roboflow Inference server (cloud or self-hosted)

Key behaviors:
    - CLAHE contrast enhancement is applied to every frame before inference.
      This improves detection accuracy in low-contrast underwater footage.
    - For inputs wider or taller than 1000 px, tiled inference is activated
      automatically (640x640 tiles, 20% overlap). This is equivalent to SAHI
      (Slicing Aided Hyper Inference) and avoids small-object misses on
      high-resolution sources.
    - In video mode, ByteTrack multi-object tracking is used. The total
      oyster count is incremented each time a tracked object crosses the
      horizontal midline of the frame in either direction.
    - If FFmpeg is available, the output video is re-encoded to H.264 (CRF 28)
      for broad player compatibility.

Output (placed in outputs/<session_name>/):
    Video mode:
        <name>_annotated.mp4  — annotated video
        <name>_data.csv       — per-frame: Frame, ts_abs_ms, Ostriche_Frame,
                                Totale, Confidences
    Single image mode:
        <name>_annotated.jpg
        <name>_data.csv
    Batch folder mode:
        <name>_annotated.jpg  — one file per input image
        batch_summary_detections.csv

Usage:
    python yolo_processor.py --source <path> --output <session_name> [options]

    See --help for full argument reference.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections import deque

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv
from inference import get_model


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def check_ffmpeg() -> bool:
    """Return True if FFmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def extract_timestamp_from_filename(filename: str) -> int:
    """
    Extract a UNIX timestamp from a filename.

    Matches a 13-digit millisecond timestamp or a 10-digit second timestamp
    embedded anywhere in the filename (e.g. frame_1708500000000.jpg or
    frame_1708500000.jpg). Seconds are converted to milliseconds.

    Returns 0 if no matching pattern is found.
    """
    basename = os.path.basename(filename)
    match = re.search(r"(\d{13})|(\d{10})", basename)
    if match:
        val = match.group(0)
        return int(val) * 1000 if len(val) == 10 else int(val)
    return 0


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to the L
    channel of the LAB color space.

    clipLimit=2.5 and tileGridSize=(8,8) are tuned for typical underwater
    footage. If conversion fails for any reason the original image is returned
    unchanged.
    """
    try:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    except Exception:
        return image


def is_image_file(filename: str) -> bool:
    """Return True if the file has a recognized image extension."""
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return os.path.splitext(filename)[1].lower() in valid_extensions


# ---------------------------------------------------------------------------
# Tiled inference (manual SAHI replacement)
# ---------------------------------------------------------------------------

def run_manual_slicing(
    frame: np.ndarray,
    mode: str,
    model,
    slice_wh: tuple = (640, 640),
    overlap_ratio: tuple = (0.2, 0.2),
) -> sv.Detections:
    """
    Run inference on overlapping tiles and merge results.

    This function replaces sv.InferenceSlicer to avoid version-compatibility
    issues. It:
        1. Divides the frame into overlapping 640x640 tiles.
        2. Runs inference on each tile independently.
        3. Offsets each detection's bounding box back to the original frame
           coordinate system.
        4. Merges all detections and applies Non-Maximum Suppression (NMS) to
           remove duplicate boxes at tile boundaries.

    Args:
        frame:         Full-resolution input frame (BGR numpy array).
        mode:          "ROBOFLOW" or "LOCAL".
        model:         Loaded inference model.
        slice_wh:      (width, height) of each tile in pixels.
        overlap_ratio: (horizontal, vertical) fractional overlap between tiles.

    Returns:
        A sv.Detections object in the original frame coordinate system.
    """
    img_h, img_w = frame.shape[:2]
    slice_w, slice_h = slice_wh

    stride_w = int(slice_w * (1 - overlap_ratio[0]))
    stride_h = int(slice_h * (1 - overlap_ratio[1]))

    all_detections = []

    for y in range(0, img_h, stride_h):
        for x in range(0, img_w, stride_w):
            y_max = min(img_h, y + slice_h)
            x_max = min(img_w, x + slice_w)
            crop = frame[y:y_max, x:x_max]

            # Run inference on the tile
            if mode == "ROBOFLOW":
                result = model.infer(crop, confidence=0.4)[0]
                dets = sv.Detections.from_inference(result)
            else:
                result = model.predict(crop, verbose=False, conf=0.4)[0]
                dets = sv.Detections.from_ultralytics(result)

            # Translate bounding box coordinates from tile-space to frame-space
            if len(dets) > 0:
                dets.xyxy[:, [0, 2]] += x  # shift x_min, x_max
                dets.xyxy[:, [1, 3]] += y  # shift y_min, y_max
                all_detections.append(dets)

            if x_max >= img_w:
                break
        if y_max >= img_h:
            break

    if not all_detections:
        return sv.Detections.empty()

    merged = sv.Detections.merge(all_detections)

    # Apply NMS to remove overlapping boxes at tile boundaries (IoU threshold 0.5)
    try:
        return merged.with_nms(threshold=0.5)
    except AttributeError:
        # Fallback for supervision versions that do not expose with_nms
        return merged


# ---------------------------------------------------------------------------
# Inference model loader
# ---------------------------------------------------------------------------

def load_inference_model(model_local: str, rf_model_id: str, api_key: str):
    """
    Load and return the appropriate inference model.

    Returns:
        (mode, model) where mode is "ROBOFLOW" or "LOCAL".
    """
    if rf_model_id and api_key:
        print(f"Backend: Roboflow Inference ({rf_model_id})")
        return "ROBOFLOW", get_model(model_id=rf_model_id, api_key=api_key)
    else:
        print(f"Backend: Local YOLO ({model_local})")
        return "LOCAL", YOLO(model_local)


# ---------------------------------------------------------------------------
# Frame-level inference
# ---------------------------------------------------------------------------

def run_inference_on_frame(frame: np.ndarray, mode: str, model, tracker=None):
    """
    Run detection on a single frame, choosing between tiled and standard
    inference based on frame resolution.

    Frames larger than 1000 px in either dimension use tiled inference.
    Smaller frames go through the standard single-pass path.

    In video mode (tracker is not None), ByteTrack is applied after detection
    to assign persistent track IDs across frames.

    Args:
        frame:   Preprocessed frame (BGR numpy array).
        mode:    "ROBOFLOW" or "LOCAL".
        model:   Loaded inference model.
        tracker: sv.ByteTrack instance (video mode) or None (image mode).

    Returns:
        (detections, labels) — sv.Detections object and list of label strings.
    """
    h, w = frame.shape[:2]
    use_slicing = max(h, w) > 1000  # Activate tiling for high-resolution inputs

    if use_slicing:
        detections = run_manual_slicing(frame, mode, model)
    else:
        if mode == "ROBOFLOW":
            results = model.infer(frame, confidence=0.4)[0]
            detections = sv.Detections.from_inference(results)
        else:
            if tracker is not None:
                # Track mode: persist=True allows ByteTrack to maintain IDs between calls
                results = model.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml", conf=0.4)[0]
            else:
                results = model.predict(frame, verbose=False, conf=0.4)[0]
            detections = sv.Detections.from_ultralytics(results)

    # Apply tracker update after merging tiled results (ensures correct NMS before tracking)
    if tracker is not None:
        detections = tracker.update_with_detections(detections)

    # Build human-readable label strings ("<class_name> <confidence>")
    labels = []
    if hasattr(detections, "data") and "class_name" in detections.data:
        labels = [
            f"{name} {conf:.2f}"
            for name, conf in zip(detections.data["class_name"], detections.confidence)
        ]
    elif mode == "LOCAL" and hasattr(model, "names"):
        labels = [
            f"{model.names[class_id]} {confidence:.2f}"
            for class_id, confidence in zip(detections.class_id, detections.confidence)
        ]
    else:
        if detections.confidence is not None:
            labels = [f"Obj {c:.2f}" for c in detections.confidence]
        else:
            labels = ["Obj"] * len(detections)

    return detections, labels


# ---------------------------------------------------------------------------
# Batch image folder processing
# ---------------------------------------------------------------------------

def process_image_folder(
    source_folder: str,
    output_dir: str,
    mode: str,
    model,
    global_start_ts: int,
) -> str:
    """
    Process all image files in a folder and write a summary CSV.

    Images are sorted alphabetically before processing. Each image is:
        1. Loaded and CLAHE-enhanced.
        2. Passed through inference.
        3. Annotated and saved as <basename>_annotated.jpg.

    The timestamp for each image is taken from `global_start_ts` if non-zero,
    otherwise extracted from the filename using `extract_timestamp_from_filename`.

    Args:
        source_folder:   Path to the input image folder.
        output_dir:      Directory where annotated images and the summary CSV are saved.
        mode:            "ROBOFLOW" or "LOCAL".
        model:           Loaded inference model.
        global_start_ts: UNIX start timestamp in ms (0 to use per-file extraction).

    Returns:
        Path to the generated summary CSV.
    """
    print(f"\nBatch mode — folder: {source_folder}")

    files = sorted(f for f in os.listdir(source_folder) if is_image_file(f))
    if not files:
        print("No image files found in folder.")
        return ""

    summary_data = []
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    total_imgs = len(files)

    for idx, fname in enumerate(files):
        path = os.path.join(source_folder, fname)
        frame = cv2.imread(path)
        if frame is None:
            continue

        proc_frame = apply_clahe(frame)
        detections, labels = run_inference_on_frame(proc_frame, mode, model, tracker=None)
        count = len(detections)

        # Annotate and save
        annotated = box_annotator.annotate(scene=proc_frame.copy(), detections=detections)
        annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
        base_name = os.path.splitext(fname)[0]
        cv2.imwrite(os.path.join(output_dir, f"{base_name}_annotated.jpg"), annotated)

        # Determine timestamp for this image
        if global_start_ts > 0:
            ts = global_start_ts
        else:
            ts = extract_timestamp_from_filename(fname)

        conf_str = ""
        if detections.confidence is not None:
            conf_str = "; ".join(f"{c:.2f}" for c in detections.confidence)

        summary_data.append({
            "Filename": fname,
            "Timestamp_ms": ts,
            "Ostriche_Count": count,
            "Confidences": conf_str,
        })

        h, w = frame.shape[:2]
        slicing_note = " [SLICING]" if max(h, w) > 1000 else ""
        sys.stdout.write(f"\rProcessed: {idx + 1}/{total_imgs} - {fname}{slicing_note}: {count} oysters")
        sys.stdout.flush()

    print("\nSaving summary CSV...")
    csv_path = os.path.join(output_dir, "batch_summary_detections.csv")
    pd.DataFrame(summary_data).to_csv(csv_path, index=False)
    return csv_path


# ---------------------------------------------------------------------------
# Video processing
# ---------------------------------------------------------------------------

def process_video_stream(
    source: str,
    output_dir: str,
    mode: str,
    model,
    start_ts: int,
) -> tuple:
    """
    Process a video file with per-frame inference and multi-object tracking.

    The oyster count is incremented using a line-crossing rule: when a tracked
    object's centroid crosses the horizontal midline of the frame (in either
    direction), the global counter is incremented by one. To avoid counting
    the same individual twice due to oscillation, the track history is cleared
    after each crossing event.

    High-resolution videos (> 1000 px in either dimension) trigger per-frame
    tiled inference, which is accurate but slow.

    If FFmpeg is available, the output video is re-encoded from the intermediate
    mp4v codec to H.264 (CRF 28) for broad compatibility.

    Args:
        source:    Path to the input video file.
        output_dir: Directory where the annotated video and CSV are saved.
        mode:      "ROBOFLOW" or "LOCAL".
        model:     Loaded inference model.
        start_ts:  UNIX timestamp in ms of the first video frame. Used to
                   compute absolute timestamps per frame in the output CSV.

    Returns:
        (video_path, csv_path) — paths to the annotated video and detection CSV.
    """
    ffmpeg_ok = check_ffmpeg()
    tracker = sv.ByteTrack()

    cap = cv2.VideoCapture(source)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    base_name = os.path.splitext(os.path.basename(source))[0]
    temp_vid = os.path.join(output_dir, f"temp_{base_name}.mp4")
    writer = cv2.VideoWriter(temp_vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # Midline Y coordinate for the line-crossing counter
    line_y = int(height * 0.5)
    # Scale factor for overlays (annotations readable at any resolution)
    sf = max(width, height) / 2000.0

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    # Per-track position history (maxlen=2 stores only previous and current Y)
    track_history: dict = {}
    total_count = 0
    detections_data = []
    idx = 0

    print(f"Starting video analysis ({total_frames} frames at {fps:.1f} fps)...")
    if max(width, height) > 1000:
        print("High-resolution video detected. Tiled inference enabled (processing will be slower).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        proc_frame = apply_clahe(frame)
        detections, labels = run_inference_on_frame(proc_frame, mode, model, tracker=tracker)

        annotated = box_annotator.annotate(scene=proc_frame.copy(), detections=detections)
        annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

        # --- Line-crossing counter ---
        current_ids = detections.tracker_id if detections.tracker_id is not None else []

        # Compute centroid for each detected box
        centroids = []
        if detections.xyxy is not None:
            for bbox in detections.xyxy:
                cx = int((bbox[0] + bbox[2]) / 2)
                cy = int((bbox[1] + bbox[3]) / 2)
                centroids.append((cx, cy))

        # Draw the reference line (cyan, scaled thickness)
        cv2.line(annotated, (0, line_y), (width, line_y), (255, 255, 0), int(sf * 4))

        if current_ids is not None:
            for track_id, (cx, cy) in zip(current_ids, centroids):
                if track_id not in track_history:
                    track_history[track_id] = deque(maxlen=2)
                track_history[track_id].append(cy)

                if len(track_history[track_id]) == 2:
                    y_prev, y_curr = track_history[track_id]
                    # Crossing condition: centroid moved from one side of the line to the other
                    crossed = (y_prev < line_y <= y_curr) or (y_prev > line_y >= y_curr)
                    # Guard: reject large vertical jumps (e.g. ID re-assignment artefacts)
                    smooth_motion = abs(y_curr - y_prev) < (height / 3)

                    if crossed and smooth_motion:
                        total_count += 1
                        # Visual feedback at crossing point
                        cv2.circle(annotated, (cx, cy), int(20 * sf), (0, 255, 0), -1)
                        track_history[track_id].clear()

        # Overlay running total
        cv2.putText(
            annotated, f"Total: {total_count}",
            (50, 100), cv2.FONT_HERSHEY_SIMPLEX, sf * 2.5, (0, 255, 0), int(sf * 5)
        )

        writer.write(annotated)

        # Compute absolute timestamp for this frame
        ms = start_ts + int((idx / fps) * 1000)
        conf_str = "; ".join(f"{c:.2f}" for c in detections.confidence) if detections.confidence is not None else ""
        detections_data.append([idx, ms, len(detections), total_count, conf_str])

        idx += 1
        # Progress update every 10 frames and at the last frame
        if idx % 10 == 0 or idx == total_frames:
            pct = int((idx / total_frames) * 100)
            sys.stdout.write(f"\rProgress: {pct}% - Count: {total_count}")
            sys.stdout.flush()

    cap.release()
    writer.release()

    print("\nFinalizing output video...")
    final_vid = os.path.join(output_dir, f"{base_name}_annotated.mp4")

    if ffmpeg_ok:
        # Re-encode to H.264 for broad player compatibility
        if os.path.exists(final_vid):
            os.remove(final_vid)
        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_vid, "-vcodec", "libx264", "-crf", "28", final_vid],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.remove(temp_vid)
    else:
        # Fall back to the raw mp4v output if FFmpeg is not installed
        os.rename(temp_vid, final_vid)

    # Save per-frame detection data
    csv_path = os.path.join(output_dir, f"{base_name}_data.csv")
    pd.DataFrame(
        detections_data,
        columns=["Frame", "ts_abs_ms", "Ostriche_Frame", "Totale", "Confidences"]
    ).to_csv(csv_path, index=False)

    return final_vid, csv_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Oyster detector — runs YOLO inference on a video, image, or folder of images."
    )
    parser.add_argument("--source", required=True,
                        help="Input: video file (.mp4/.avi), image file (.jpg/.png/...), or folder of images.")
    parser.add_argument("--output", required=True,
                        help="Output session name. A folder with this name is created inside outputs/.")
    parser.add_argument("--model", default="models/best.pt",
                        help="Path to local YOLO .pt weights file (default: models/best.pt).")
    parser.add_argument("--rf_model", default=None,
                        help="Roboflow model ID (e.g. oyster-project/2). Requires --api_key.")
    parser.add_argument("--api_key", default=None,
                        help="Roboflow API key (required when --rf_model is set).")
    parser.add_argument("--timestamp", type=int, default=0,
                        help=("UNIX start timestamp in milliseconds for the first frame/image. "
                              "Used to align detection data with GPS logs in gps_utils.py. "
                              "Set to 0 to disable (image mode will attempt filename extraction)."))

    args = parser.parse_args()

    # --- Validation ---
    if args.rf_model and not args.api_key:
        print("ERROR: --api_key is required when --rf_model is specified.")
        sys.exit(1)

    if not os.path.exists(args.source):
        print(f"ERROR: Source not found: {args.source}")
        sys.exit(1)

    # Output folder: use as-is if an absolute path, otherwise place inside outputs/
    out_path = args.output if os.path.sep in args.output else os.path.join("outputs", args.output)
    os.makedirs(out_path, exist_ok=True)

    try:
        mode, model = load_inference_model(args.model, args.rf_model, args.api_key)

        if os.path.isdir(args.source):
            # Batch folder mode
            csv_out = process_image_folder(args.source, out_path, mode, model, args.timestamp)
            print(f"\nBatch complete. Data saved to: {csv_out}")

        elif is_image_file(args.source):
            # Single image mode
            print("Processing single image...")
            frame = cv2.imread(args.source)
            proc_frame = apply_clahe(frame)
            detections, labels = run_inference_on_frame(proc_frame, mode, model)

            box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()
            annotated = box_annotator.annotate(scene=proc_frame, detections=detections)
            annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

            base_name = os.path.splitext(os.path.basename(args.source))[0]
            cv2.imwrite(os.path.join(out_path, f"{base_name}_annotated.jpg"), annotated)

            # Determine timestamp: explicit argument takes priority over filename extraction
            ts = args.timestamp if args.timestamp > 0 else extract_timestamp_from_filename(args.source)
            conf_str = "; ".join(f"{c:.2f}" for c in detections.confidence) if detections.confidence is not None else ""

            csv_out = os.path.join(out_path, f"{base_name}_data.csv")
            pd.DataFrame([{
                "Frame": 0,
                "ts_abs_ms": ts,
                "Ostriche_Frame": len(detections),
                "Totale": len(detections),
                "Confidences": conf_str,
            }]).to_csv(csv_out, index=False)

            print(f"\nImage complete. Data saved to: {csv_out}")

        else:
            # Video mode
            vid_out, csv_out = process_video_stream(args.source, out_path, mode, model, args.timestamp)
            print(f"\nVideo complete.\nAnnotated video: {vid_out}\nDetection data:  {csv_out}")

    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"\nCRITICAL ERROR: {exc}")
        sys.exit(1)
