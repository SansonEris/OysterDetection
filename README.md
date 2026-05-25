# NAUTILUS — Oyster Detection System

A modular pipeline for underwater oyster detection from video and images, GPS telemetry logging via BlueRobotics Companion REST API, and georeferenced output generation (KML, GeoJSON, spatial plots).

---

## Architecture

```
nautilus/
├── app.py                      # Streamlit web interface (4 tabs)
├── yolo_processor.py           # Inference engine: YOLO local or Roboflow, video + image
├── gps_mavlink.py              # GPS logger via BlueRobotics Companion REST API
├── gps_utils.py                # GPS-detection synchronizer, KML/GeoJSON/plot exporter
├── Dockerfile.cpu              # CPU image (python:3.10-slim + PyTorch CPU)
├── Dockerfile.gpu              # GPU image (ultralytics/ultralytics base + CUDA)
├── run.sh                      # Recommended launcher: auto-detects GPU, menu-driven
├── requirements.txt
├── config.toml                 # Streamlit theme configuration
├── models/
│   └── best.pt                 # YOLO weights (not included in repo)
├── gps/                        # GPS logs (CLI mode output)
├── videos/                     # Input video files
├── images/                     # Reference images, training graphs, test frames
├── outputs/                    # All inference results and merged geospatial data
│   └── <session_name>/
│       ├── <name>_data.csv
│       ├── <name>_annotated.mp4
│       ├── <name>_geotagged.csv
│       ├── <name>_map.kml
│       ├── <name>_map.geojson
│       ├── <name>_plot_map.png
│       └── <name>_plot_time.png
├── workspace/                  # Web interface uploads/outputs
│   ├── inputs/                 # Files uploaded through the Streamlit UI
│   └── outputs/
│       └── <session_name>/     # Same structure as outputs/ above
└── utils/                      # Standalone analysis and utility scripts (see section below)
```

**Data flow:**

```
[Video / Images]                [ROV / Drone GPS]
       |                                |
yolo_processor.py              gps_mavlink.py
       |                                |
  *_data.csv                      gps_log.csv
       \                              /
        -------- gps_utils.py --------
                      |
         _geotagged.csv  _map.kml  _map.geojson
         _plot_map.png   _plot_time.png
```

---

## Prerequisites

- Docker (recommended)
- OR Python 3.10+ with packages from `requirements.txt`
- FFmpeg (optional, required for H.264 video re-encoding)
- For GPU: NVIDIA drivers + `nvidia-container-toolkit`
- For `gps_mavlink.py`: a BlueRobotics Companion Computer or equivalent device exposing the MAVLink REST API (hardcoded at `http://192.168.2.2:6040`)

> **Note on GPS connection:** `gps_mavlink.py` does NOT use direct MAVLink socket connections (pymavlink). It polls the BlueRobotics Companion Computer HTTP REST API (`GLOBAL_POSITION_INT` message endpoint) at 5 Hz. The target URL is hardcoded to `http://192.168.2.2:6040/v1/mavlink/vehicles/1/components/1/messages/GLOBAL_POSITION_INT` and does not take command-line arguments.

---

## Quick Start

### Docker (recommended)

```bash
# Clone and enter project
git clone https://github.com/youruser/nautilus.git
cd nautilus

# Place your YOLO model weights
mkdir -p models
cp /path/to/best.pt models/

# Launch — auto-detects GPU, shows menu
./run.sh

# On next run, skip Docker rebuild
./run.sh          # uses cached image
./run.sh --build  # forces rebuild
```

The script presents two modes:
- **[1] Web App** — starts the Streamlit interface at `http://localhost:8501`
- **[2] CLI** — drops into an interactive shell inside the container

---

## CLI Usage

All scripts can be run independently from the command line inside or outside Docker.

### 1. Oyster Detection — `yolo_processor.py`

Analyzes a video file, a single image, or a folder of images. Outputs an annotated video (or images) and a CSV with per-frame detection counts.

```bash
# Video with local model, GPS timestamp synchronization enabled
python yolo_processor.py \
    --source videos/mission_01.mp4 \
    --output session_01 \
    --model models/best.pt \
    --timestamp 1708500000000

# Single image with Roboflow model
python yolo_processor.py \
    --source images/frame.jpg \
    --output session_img \
    --rf_model oyster-project/2 \
    --api_key YOUR_KEY

# Batch folder of images
python yolo_processor.py \
    --source images/batch_folder/ \
    --output session_batch \
    --model models/best.pt
```

| Argument | Required | Description |
|---|---|---|
| `--source` | Yes | Path to video file, image file, or image folder |
| `--output` | Yes | Output folder name (created inside `outputs/` if no path separator present) |
| `--model` | No | Path to local `.pt` weights (default: `models/best.pt`) |
| `--rf_model` | No | Roboflow model ID (e.g. `oyster-project/2`) |
| `--api_key` | No* | Roboflow API key (*required when using `--rf_model`) |
| `--timestamp` | No | UNIX start timestamp in milliseconds (default: 0). Set this to align detections with GPS logs. If 0 and source is an image, timestamp is extracted from the filename if present. |

**Output files (in `outputs/<session_name>/`):**

| File | Description |
|---|---|
| `<name>_annotated.mp4` | Video with bounding boxes and running count overlay |
| `<name>_data.csv` | Per-frame data: `Frame`, `ts_abs_ms`, `Ostriche_Frame`, `Totale`, `Confidences` |
| `<name>_annotated.jpg` | Annotated image (single image mode) |
| `<name>_data.csv` | Single image detection: `Filename`, `Timestamp_ms`, `Ostriche_Count`, `Confidences` |
| `batch_summary_detections.csv` | Summary table for batch folder mode (`Filename`, `Timestamp_ms`, `Ostriche_Count`, `Confidences`) |

**Processing notes:**
- CLAHE contrast enhancement (clipLimit=2.5, tileGridSize=8×8 on the LAB L-channel) is applied before inference to improve underwater visibility.
- For images or frames wider/taller than 1000 px, tiled inference (SAHI-style manual slicing, 640×640 with 20% overlap) is activated automatically. NMS (IoU threshold 0.5) is applied after merging tile results.
- In video mode, ByteTrack multi-object tracking is used. The oyster count is incremented each time a tracked object's centroid crosses the horizontal midline of the frame (in either direction). Track history is cleared after each crossing to prevent double-counting due to oscillation. Large vertical jumps (> 1/3 frame height) are rejected as tracker artefacts.
- If FFmpeg is available, the output video is re-encoded to H.264 (CRF 28) for broad player compatibility. Otherwise the raw `mp4v` intermediate file is kept.
- The `--output` argument is treated as an absolute path if it contains a path separator; otherwise the folder is created inside `outputs/`.

---

### 2. GPS Logging — `gps_mavlink.py`

Polls the BlueRobotics Companion Computer REST API for `GLOBAL_POSITION_INT` messages and writes them to a CSV at 5 Hz. The IP is fixed to the standard BlueRobotics address (`192.168.2.2:6040`); the full REST path is appended automatically.

```bash
# Default: polls http://192.168.2.2:6040, writes to gps.csv at 5 Hz
python gps_mavlink.py

# Custom output path and polling rate
python gps_mavlink.py --output gps/mission_01.csv --rate 0.5
```

| Argument | Required | Description |
|---|---|---|
| `--connection` | No | Base URL of the Companion API (default: `http://192.168.2.2:6040`). The REST path is appended automatically. |
| `--output` | No | Output CSV path (default: `gps.csv`) |
| `--rate` | No | Polling interval in seconds (default: `0.2` = 5 Hz) |

**Output CSV columns:**

| Column | Description |
|---|---|
| `ts_req_ms` | UNIX timestamp of the HTTP request (ms) |
| `ts_resp_ms` | UNIX timestamp of the HTTP response (ms) |
| `ts_mid_ms` | Midpoint estimate of the GPS fix time (ms) — used for synchronization |
| `lat_deg` | Latitude in decimal degrees |
| `lon_deg` | Longitude in decimal degrees |
| `alt_m` | Absolute altitude (m) |
| `rel_alt_m` | Relative altitude above home (m) |
| `hdg_deg` | Heading in degrees (firmware-dependent) |
| `vx_mps`, `vy_mps`, `vz_mps` | Velocity components (m/s) |

> If the Companion Computer is unavailable, the script prints an HTTP or connection error for each polling attempt and retries at the configured interval without crashing. Output CSV rows are only written when a valid JSON response is received. If the output file already exists, new rows are appended rather than overwriting.

---

### 3. GPS-Detection Synchronization — `gps_utils.py`

Merges the detection CSV from `yolo_processor.py` with the GPS CSV from `gps_mavlink.py` using nearest-neighbor timestamp matching (default tolerance: 2 seconds). Generates georeferenced output files and static plots.

```bash
python gps_utils.py \
    --detections outputs/session_01/mission_01_data.csv \
    --gps gps/mission_01.csv \
    --output outputs/session_01
```

| Argument | Required | Description |
|---|---|---|
| `--detections` | Yes | Path to the detection CSV (`*_data.csv`) from `yolo_processor.py` |
| `--gps` | Yes | Path to the GPS CSV from `gps_mavlink.py` |
| `--output` | Yes | Output folder for all generated files (created if it does not exist) |

**Column normalization:** The loader accepts minor column name variations in the detection CSV (`Timestamp_ms` → `ts_abs_ms`, `oysters_in_frame` → `Ostriche_Frame`). For the GPS CSV, column names are matched case-insensitively and the loader accepts `timestamp`/`time` and `latitude`/`lat`, `longitude`/`lon`. ISO 8601 string timestamps are converted to milliseconds automatically. Timestamps whose mean value is below 1×10¹⁰ are assumed to be in seconds and are multiplied by 1000.

**Synchronization:** `pandas.merge_asof` with `direction='nearest'` and `tolerance=2000 ms` is used. Rows with no GPS match within tolerance are dropped before export. If the resulting DataFrame is empty (no temporal overlap), the script prints the timestamp ranges of both inputs and exits with code 1.

**Output files:**

| File | Description |
|---|---|
| `<name>_geotagged.csv` | Merged table with detection counts and GPS coordinates per frame |
| `<name>_map.kml` | KML file for Google Earth (detection points: grey = 0 oysters, red = 1+ oysters) |
| `<name>_map.geojson` | GeoJSON for QGIS / ArcGIS / web mapping (properties: `frame`, `oysters`, `timestamp`) |
| `<name>_plot_map.png` | Static scatter plot: detection counts (color-coded by `Reds` colormap) overlaid on the GPS track |
| `<name>_plot_time.png` | Time-series plot: cumulative total (blue line) and per-frame count (red bars) over minutes from start |

The base name for output files is derived from the detection CSV filename with `_detections` and `_data` suffixes stripped.

---

## Web Interface

The Streamlit app (`app.py`) exposes all pipeline steps through a four-tab interface:

| Tab | Label | Function |
|---|---|---|
| 1 | Acquisizione Live GPS | Start/stop `gps_mavlink.py` with connection string and output file configuration |
| 2 | Rilevamento Video | Upload video/image, configure model, set timestamp, run `yolo_processor.py` |
| 3 | Sincronizzazione Dati | Select detection and GPS CSVs, run `gps_utils.py` merge |
| 4 | Visualizzazione Risultati | Browse output sessions, view plots, download CSV/KML/GeoJSON/MP4 files |
| 5 | Analisi Training | Upload a YOLO `results.csv`, run `analizza_result.py`, view and download loss/metrics charts |
| 6 | Grafico Transetti | Configure input paths, run `genera_grafico_ostriche.py`, download the interactive HTML report |

The UI polls running processes every second and displays live output via a background thread that reads `stdout` character by character into a queue. The YOLO tab parses `Progress: <N>%` lines from `yolo_processor.py` stdout to drive the progress bar.

**Tab 1 — GPS Acquisition:**
A "Verify Connection" button runs `gps_mavlink.py` for 5 seconds and checks whether the output CSV was created and is non-empty. The connection string field in the UI accepts an HTTP base URL (e.g. `http://192.168.2.2:6040`) which is passed to the script.

**Tab 2 — YOLO Detection:**
Uploaded files are saved to `workspace/inputs/`. If the filename matches the GLDS format (`GLDS<MMDD>_<HHMMSSms>`) and the recording year is set in the UI, the start timestamp is extracted automatically and pre-filled in the timestamp field. Both local `.pt` models and Roboflow cloud models are supported.

**Tab 3 — Synchronization:**
Detection and GPS files can be picked from previously generated sessions or uploaded manually. The output folder is created under `workspace/outputs/`.

**Tab 4 — Results:**
Sessions are listed newest-first. Each session expander shows the spatial map and time-series plot side-by-side and provides download buttons for all CSV, KML, GeoJSON, and MP4 files in the session folder.

**Tab 5 — Training Analysis:**
Upload the `results.csv` file produced by Ultralytics during model training. The tab runs `analizza_result.py`, prints the best-epoch metrics in LaTeX-ready format, and displays the loss and accuracy charts inline. Output PNGs are saved to `workspace/outputs/<session>/`.

**Tab 6 — Transect Chart:**
Runs `genera_grafico_ostriche.py` to produce a self-contained HTML report with an interactive Chart.js scatter plot (longitude vs. max oyster count per clip) and a sortable data table. Two input modes are available: upload a pre-built `master_ostriche.csv`, or point the script at a detection CSV folder and a GPS transect folder. The output HTML is saved to `workspace/outputs/<session>/` and available for direct download. The `MIDNIGHT_BY_PREFIX` dictionary in `genera_grafico_ostriche.py` must be updated for each new survey campaign (maps `MMDD` filename prefix to UTC midnight timestamp in ms).

---

## Timestamp Synchronization

Correct GPS-detection synchronization depends on both logs sharing the same absolute UNIX timestamp in milliseconds.

- The GPS log uses `ts_mid_ms` (midpoint of HTTP request/response round trip) as the position timestamp.
- The detection CSV uses `ts_abs_ms`, computed as: `start_timestamp_ms + (frame_index / fps) * 1000`.
- The `--timestamp` argument in `yolo_processor.py` must be set to the UNIX timestamp (ms) of the first video frame. For GLDS-format filenames (e.g. `GLDS0114_143022500.mp4`), the web interface extracts this automatically from the filename.
- `gps_utils.py` uses `pandas.merge_asof` with `direction='nearest'` and a default tolerance of 2000 ms. Rows without a GPS match within tolerance are dropped.

---

## Utility Scripts (`utils/`)

The `utils/` folder contains standalone scripts for analysis, dataset preparation, and diagnostics. `analizza_result.py` and `genera_grafico_ostriche.py` are also integrated into the web interface (Tab 5 and Tab 6).

| Script | Integrated in app.py | Description |
|---|---|---|
| `analizza_result.py` | ✅ Tab 5 | Reads a YOLO `results.csv`, prints best-epoch metrics (LaTeX format), saves `graph_loss.png` and `graph_metrics.png` to `--output` folder |
| `genera_grafico_ostriche.py` | ✅ Tab 6 | Reads detection CSVs and per-transect GPS logs, builds a consolidated summary, and outputs a self-contained HTML report with interactive Chart.js scatter plot and sortable data table |
| `augmentation.py` | — | Applies offline data augmentation to training images (flips, brightness, blur, noise via albumentations) |
| `calcola_fps.py` | — | Benchmarks YOLO inference speed on the current hardware using a synthetic dummy image; prints avg ms/frame and FPS |
| `clahe.py` | — | Standalone CLAHE preview: applies contrast enhancement to a single image and saves a side-by-side comparison JPEG |
| `genera_griglia_slicing.py` | — | Draws the tiling grid overlay on a sample image to visualize how SAHI slicing partitions it |
| `get_timestamp.py` | — | Prints the UNIX millisecond timestamp extracted from a GLDS-format filename |

### 4. Training Analysis — `analizza_result.py`

```bash
python analizza_result.py --input results.csv --output outputs/training_analysis
```

| Argument | Required | Description |
|---|---|---|
| `--input` | No | Path to YOLO `results.csv` (default: `results.csv`) |
| `--output` | No | Output folder for PNG charts (default: `outputs/training_analysis`) |

Output files: `graph_loss.png` (train/val box loss over epochs) and `graph_metrics.png` (mAP@50 and recall over epochs). Also prints the best epoch's mAP@50, mAP@50-95, precision, and recall in LaTeX table format.

### 5. Transect Chart — `genera_grafico_ostriche.py`

```bash
# From raw detection + GPS files
python genera_grafico_ostriche.py \
    --detection_dir outputs/transetti \
    --gps_dir gps \
    --output outputs/chart/oyster_chart.html

# From pre-built master CSV
python genera_grafico_ostriche.py \
    --master_csv gps/master_ostriche.csv \
    --output outputs/chart/oyster_chart.html
```

| Argument | Required | Description |
|---|---|---|
| `--master_csv` | No | Path to pre-built master CSV (default: `master_ostriche.csv`). If present, raw file loading is skipped. |
| `--gps_dir` | No | Directory containing `transetto_*.csv` GPS files (default: `gps`) |
| `--detection_dir` | No | Directory containing `*_data.csv` files from `yolo_processor.py` (default: `detection`) |
| `--detection_compact` | No | Directory containing compact detection CSVs (`<max_count>, MM:SSmin` format) (default: `detection_compact`) |
| `--output` | No | Output HTML file path (default: `oyster_chart.html`) |

**`MIDNIGHT_BY_PREFIX`** (in the script header) maps each 4-digit `MMDD` filename prefix to the corresponding UTC midnight UNIX timestamp in milliseconds. This must be updated for each new survey campaign. To compute the value for a date:

```python
import datetime, calendar
d = datetime.date(YEAR, MONTH, DAY)
print(calendar.timegm(d.timetuple()) * 1000)
```

---

## Docker Images

| Image | Base | Size | Use case |
|---|---|---|---|
| `oyster-detector-cpu` | `python:3.10-slim` | ~2 GB | Development, CPU-only servers |
| `oyster-detector-gpu` | `ultralytics/ultralytics` | ~8 GB | Production inference with CUDA |

Both images expose port `8501` and mount the project directory at `/app`.

---

## Known Issues and Limitations

**`gps_mavlink.py` — no CLI arguments:** The script currently has the Companion Computer URL and output path hardcoded. The `--connection` and `--output` arguments shown in the web interface are not implemented and will cause the process to fail silently. A future fix should add `argparse` support (see the `app.py` Tab 1 subprocess call for the expected interface).

**Single-image CSV schema mismatch with `gps_utils.py`:** When `yolo_processor.py` processes a single image, the output CSV uses the column name `Ostriche_Count` instead of `Ostriche_Frame`. `gps_utils.py` only normalizes `oysters_in_frame → Ostriche_Frame` and will not find the detection count column when fed a single-image CSV directly. Video and batch-folder outputs are not affected.

**Line-crossing counter direction:** The midline counter increments on crossings in both directions (top-to-bottom and bottom-to-top). In a typical ROV survey the camera moves in one direction, so this is generally fine, but in oscillating footage it can overcount. The current anti-oscillation guard (clearing track history after each crossing) mitigates this in most cases.

**FFmpeg dependency for H.264 output:** Without FFmpeg installed, the output video uses the `mp4v` codec, which is not supported by all players (notably web browsers). Install FFmpeg for universally compatible output.

---

## Directory Structure at Runtime

```
nautilus/
├── workspace/
│   ├── inputs/        # Uploaded files from the web interface
│   └── outputs/
│       └── <session_name>/
│           ├── <name>_data.csv
│           ├── <name>_annotated.mp4
│           ├── <name>_geotagged.csv
│           ├── <name>_map.kml
│           ├── <name>_map.geojson
│           ├── <name>_plot_map.png
│           └── <name>_plot_time.png
├── models/
│   └── best.pt        # YOLO weights (not included)
├── gps/               # GPS logs (CLI mode)
└── utils/             # Standalone analysis scripts
```
