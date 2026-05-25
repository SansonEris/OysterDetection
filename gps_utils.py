"""
gps_utils.py — GPS-Detection Synchronizer and Exporter

Merges the per-frame detection CSV produced by yolo_processor.py with the
GPS telemetry CSV produced by gps_mavlink.py, using nearest-neighbor timestamp
matching. Generates georeferenced output files and static analysis plots.

Synchronization method:
    pandas.merge_asof with direction='nearest' and a default tolerance of
    2000 ms. Rows with no GPS match within tolerance are dropped before export.

Output files (in --output directory):
    <name>_geotagged.csv  — merged table (detection counts + GPS coordinates)
    <name>_map.kml        — KML for Google Earth
    <name>_map.geojson    — GeoJSON for QGIS / ArcGIS
    <name>_plot_map.png   — static scatter plot: detections on Lat/Lon path
    <name>_plot_time.png  — time-series plot: instantaneous and cumulative counts

Usage:
    python gps_utils.py \\
        --detections outputs/session/video_data.csv \\
        --gps gps/mission.csv \\
        --output outputs/session
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_detections(file_path: str) -> pd.DataFrame:
    """
    Load the detection CSV produced by yolo_processor.py.

    Accepts minor column name variations:
        Timestamp_ms  -> ts_abs_ms
        oysters_in_frame -> Ostriche_Frame

    Required columns after normalization: ts_abs_ms, Ostriche_Frame, Totale.

    Args:
        file_path: Path to the detection CSV.

    Returns:
        DataFrame with at least ts_abs_ms, Ostriche_Frame, Totale columns.
    """
    print(f"Loading detections: {file_path}")
    df = pd.read_csv(file_path)

    # Normalize alternative column names produced by older versions
    if "ts_abs_ms" not in df.columns and "Timestamp_ms" in df.columns:
        df.rename(columns={"Timestamp_ms": "ts_abs_ms"}, inplace=True)
    if "Ostriche_Frame" not in df.columns and "oysters_in_frame" in df.columns:
        df.rename(columns={"oysters_in_frame": "Ostriche_Frame"}, inplace=True)

    return df


def load_gps(file_path: str) -> pd.DataFrame:
    """
    Load and normalize a GPS CSV file.

    Accepts common column name variants (case-insensitive):
        timestamp / time      -> timestamp
        latitude / lat        -> latitude
        longitude / lon       -> longitude

    Timestamp handling:
        - ISO 8601 strings are parsed and converted to milliseconds.
        - Integer values with mean < 1e10 are assumed to be in seconds and
          multiplied by 1000.

    Args:
        file_path: Path to the GPS CSV.

    Returns:
        DataFrame with columns: timestamp (ms), latitude, longitude.
        Sorted ascending by timestamp.

    Raises:
        ValueError: If required columns are not found.
    """
    print(f"Loading GPS: {file_path}")
    df = pd.read_csv(file_path)

    # Build a lowercase lookup to handle any capitalization variant
    cols = {c.lower(): c for c in df.columns}

    # Locate timestamp column
    if "timestamp" in cols:
        ts_col = cols["timestamp"]
    elif "time" in cols:
        ts_col = cols["time"]
    else:
        raise ValueError("No timestamp column found in GPS file.")

    # Locate latitude column
    if "latitude" in cols:
        lat_col = cols["latitude"]
    elif "lat" in cols:
        lat_col = cols["lat"]
    else:
        raise ValueError("No latitude column found in GPS file.")

    # Locate longitude column
    if "longitude" in cols:
        lon_col = cols["longitude"]
    elif "lon" in cols:
        lon_col = cols["lon"]
    else:
        raise ValueError("No longitude column found in GPS file.")

    df = df.rename(columns={ts_col: "timestamp", lat_col: "latitude", lon_col: "longitude"})

    # Convert string timestamps (ISO 8601) to integer milliseconds
    if df["timestamp"].dtype == "object":
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("int64") // 10**6
        except Exception:
            pass

    # If timestamps look like seconds (< 1e10), convert to milliseconds
    if df["timestamp"].mean() < 1e10:
        df["timestamp"] = df["timestamp"] * 1000

    return df[["timestamp", "latitude", "longitude"]].sort_values("timestamp")


# ---------------------------------------------------------------------------
# Synchronization
# ---------------------------------------------------------------------------

def synchronize_data(det_df: pd.DataFrame, gps_df: pd.DataFrame, tolerance_ms: int = 2000) -> pd.DataFrame:
    """
    Merge detection and GPS DataFrames by nearest timestamp.

    Uses pandas.merge_asof with direction='nearest', which finds the GPS row
    whose timestamp is closest to each detection timestamp. Rows where the
    nearest GPS timestamp is farther than tolerance_ms are excluded.

    Args:
        det_df:        Detection DataFrame with ts_abs_ms column.
        gps_df:        GPS DataFrame with timestamp column.
        tolerance_ms:  Maximum acceptable time delta for a valid match (ms).

    Returns:
        Merged DataFrame with detection and GPS columns. Rows without a valid
        GPS match are dropped.
    """
    print("Synchronizing data...")

    det_df = det_df.sort_values("ts_abs_ms")
    gps_df = gps_df.sort_values("timestamp")

    merged = pd.merge_asof(
        det_df,
        gps_df,
        left_on="ts_abs_ms",
        right_on="timestamp",
        direction="nearest",
        tolerance=tolerance_ms,
    )

    valid = merged.dropna(subset=["latitude", "longitude"])
    dropped = len(merged) - len(valid)

    print(f"Merged: {len(valid)} valid rows.")
    if dropped > 0:
        print(f"Warning: {dropped} frames had no GPS match within {tolerance_ms} ms tolerance and were dropped.")

    return valid


# ---------------------------------------------------------------------------
# Export functions
# ---------------------------------------------------------------------------

def export_kml(df: pd.DataFrame, output_path: str) -> None:
    """
    Write a KML file for Google Earth.

    Two point styles are used:
        normPoint — grey circle (zero oysters detected)
        highPoint — red circle (one or more oysters detected)

    Each placemark popup shows frame index, oyster count, and timestamp.

    Args:
        df:          Merged DataFrame with Frame, Ostriche_Frame, ts_abs_ms,
                     latitude, longitude columns.
        output_path: Destination file path.
    """
    header = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
    <name>Oyster Path</name>
    <Style id="normPoint">
        <IconStyle><scale>0.5</scale>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>
        </IconStyle>
    </Style>
    <Style id="highPoint">
        <IconStyle><scale>1.0</scale><color>ff0000ff</color>
        <Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>
        </IconStyle>
    </Style>
"""
    footer = "</Document></kml>"

    body = ""
    for _, row in df.iterrows():
        count = row["Ostriche_Frame"]
        style = "#highPoint" if count > 0 else "#normPoint"
        desc = f"Frame: {row['Frame']}<br>Oysters: {count}<br>Timestamp: {row['ts_abs_ms']}"
        body += f"""
    <Placemark>
        <styleUrl>{style}</styleUrl>
        <description><![CDATA[{desc}]]></description>
        <Point>
            <coordinates>{row['longitude']},{row['latitude']},0</coordinates>
        </Point>
    </Placemark>"""

    with open(output_path, "w") as f:
        f.write(header + body + footer)
    print(f"KML saved: {output_path}")


def export_geojson(df: pd.DataFrame, output_path: str) -> None:
    """
    Write a GeoJSON FeatureCollection.

    Each feature is a Point with properties:
        frame     — frame index (int)
        oysters   — oyster count in that frame (int)
        timestamp — UNIX timestamp in ms (int)

    Args:
        df:          Merged DataFrame.
        output_path: Destination file path.
    """
    features = []
    for _, row in df.iterrows():
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [row["longitude"], row["latitude"]],
            },
            "properties": {
                "frame": int(row["Frame"]),
                "oysters": int(row["Ostriche_Frame"]),
                "timestamp": int(row["ts_abs_ms"]),
            },
        })

    collection = {"type": "FeatureCollection", "features": features}

    with open(output_path, "w") as f:
        json.dump(collection, f)
    print(f"GeoJSON saved: {output_path}")


# ---------------------------------------------------------------------------
# Plot generation
# ---------------------------------------------------------------------------

def generate_plots(df: pd.DataFrame, output_dir: str, base_name: str) -> None:
    """
    Generate two static PNG plots.

    Plot 1 — Spatial distribution map:
        Grey polyline showing the full GPS track.
        Scatter overlay where detections occurred, color-mapped to oyster count.

    Plot 2 — Temporal analysis:
        Line: cumulative oyster total over time (minutes from start).
        Bar:  instantaneous per-frame count.

    Args:
        df:          Merged DataFrame with latitude, longitude, ts_abs_ms,
                     Ostriche_Frame, Totale columns.
        output_dir:  Folder where PNG files are saved.
        base_name:   Prefix for output filenames.
    """
    # --- Plot 1: Spatial map ---
    plt.figure(figsize=(10, 8))
    plt.plot(df["longitude"], df["latitude"], color="gray", alpha=0.5, linewidth=1, label="Track")

    oysters = df[df["Ostriche_Frame"] > 0]
    if not oysters.empty:
        sc = plt.scatter(
            oysters["longitude"], oysters["latitude"],
            c=oysters["Ostriche_Frame"], cmap="Reds",
            s=50, edgecolor="black", label="Detections"
        )
        plt.colorbar(sc, label="Oyster count")

    plt.title(f"Spatial Distribution — {base_name}")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    map_plot_path = os.path.join(output_dir, f"{base_name}_plot_map.png")
    plt.savefig(map_plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    # --- Plot 2: Temporal analysis ---
    plt.figure(figsize=(12, 6))
    start_time = df["ts_abs_ms"].min()
    minutes = (df["ts_abs_ms"] - start_time) / 1000 / 60  # Convert ms to minutes

    plt.plot(minutes, df["Totale"], label="Cumulative total", color="blue")
    plt.bar(minutes, df["Ostriche_Frame"], width=0.05, color="red", alpha=0.3, label="Per-frame count")

    plt.title(f"Temporal Analysis — {base_name}")
    plt.xlabel("Minutes from start")
    plt.ylabel("Oyster count")
    plt.legend()
    plt.grid(True, alpha=0.3)

    time_plot_path = os.path.join(output_dir, f"{base_name}_plot_time.png")
    plt.savefig(time_plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Plots saved: {map_plot_path}, {time_plot_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge detection CSV with GPS log and generate georeferenced output files."
    )
    parser.add_argument("--detections", required=True,
                        help="Path to the detection CSV from yolo_processor.py (*_data.csv).")
    parser.add_argument("--gps", required=True,
                        help="Path to the GPS CSV from gps_mavlink.py.")
    parser.add_argument("--output", required=True,
                        help="Output folder for all generated files.")

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    base_name = (
        os.path.splitext(os.path.basename(args.detections))[0]
        .replace("_detections", "")
        .replace("_data", "")
    )

    try:
        det_df = load_detections(args.detections)
        gps_df = load_gps(args.gps)

        merged_df = synchronize_data(det_df, gps_df)

        if merged_df.empty:
            print("ERROR: No temporal overlap found between detection and GPS data.")
            print(f"  Detection range: {det_df['ts_abs_ms'].min()} — {det_df['ts_abs_ms'].max()} ms")
            print(f"  GPS range:       {gps_df['timestamp'].min()} — {gps_df['timestamp'].max()} ms")
            sys.exit(1)

        # Merged CSV
        csv_path = os.path.join(args.output, f"{base_name}_geotagged.csv")
        merged_df.to_csv(csv_path, index=False)
        print(f"Geotagged CSV saved: {csv_path}")

        # Geospatial exports
        export_kml(merged_df, os.path.join(args.output, f"{base_name}_map.kml"))
        export_geojson(merged_df, os.path.join(args.output, f"{base_name}_map.geojson"))

        # Static plots
        generate_plots(merged_df, args.output, base_name)

        print("\nOperation completed successfully.")

    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
