"""
genera_grafico_ostriche.py — Transect Survey Chart Generator

Standalone post-processing script for multi-session, multi-transect survey
analysis. Reads processed detection data and GPS logs, builds a consolidated
summary, and outputs a self-contained HTML report.

This script is NOT integrated into the Streamlit web interface (app.py).
Run it manually after one or more survey sessions have been processed by
yolo_processor.py and gps_utils.py.

------------------------------------------------------------------------
INPUT — two modes, which can coexist in the same working directory:

  A) master_ostriche.csv (pre-built summary, takes priority if present)
     Required columns:
         ts_inizio_ms, ts_fine_ms, max_ostriche, transetto,
         latitudine, longitudine
     Optional columns:
         giorno, ora_inizio, file, durata_s, fonte

  B) Raw files (used when master CSV is absent):
     gps/
         transetto_1.csv, transetto_2.csv, ...   GPS logs per transect
     detection/
         *_data.csv                               Frame-by-frame output from yolo_processor.py
     detection_compact/
         *.csv                                    Compact format: "<max_count>, MM:SSmin"

OUTPUT:
    oyster_chart.html — open in any browser.
    Includes:
        - Interactive Chart.js scatter plot (longitude vs. max oyster count)
        - Sortable data table with all clips
        - PNG export button (html2canvas, 2.5x resolution)
        - CSV export button

------------------------------------------------------------------------
CONFIGURATION (edit the constants at the top of this file):

    MIDNIGHT_BY_PREFIX:
        Maps the 4-digit date prefix from filenames (MMDD format, e.g. "0114"
        for January 14) to the corresponding UTC midnight UNIX timestamp in
        milliseconds. This is used to reconstruct absolute timestamps from
        filenames that encode only the time-of-day (HHMMSS format).

        You MUST update this dictionary for each new survey campaign.

        Example:
            "0114": 1768348800000   # 2026-01-14 00:00:00 UTC in ms
            "1106": 1762387200000   # 2025-11-06 00:00:00 UTC in ms

        To compute the value for a date D:
            import datetime, calendar
            d = datetime.date(YEAR, MONTH, DAY)
            midnight_ms = calendar.timegm(d.timetuple()) * 1000
            print(midnight_ms)

Usage:
    python genera_grafico_ostriche.py
"""

import datetime
import glob
import json
import os
import sys

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Input/output paths — defaults, overridden by argparse at runtime
MASTER_CSV        = "master_ostriche.csv"
GPS_DIR           = "gps"
DETECTION_DIR     = "detection"
DETECTION_COMPACT = "detection_compact"
OUTPUT_FILE       = "oyster_chart.html"

# Maps 4-digit MMDD filename prefix to UTC midnight UNIX timestamp (ms).
# UPDATE THIS FOR EACH SURVEY CAMPAIGN.
MIDNIGHT_BY_PREFIX = {
    "0114": 1768348800000,   # 2026-01-14 00:00:00 UTC
    "1106": 1762387200000,   # 2025-11-06 00:00:00 UTC
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def parse_filename_ms(basename: str) -> int:
    """
    Extract the time-of-day offset in milliseconds from a GLDS filename.

    Expected filename format: GLDS<MMDD>_<HHMMSS><mmm>.<ext>
    Example: GLDS0114_143022500.mp4
        -> HHMMSS = 14:30:22, ms = 500
        -> returns (14*3600 + 30*60 + 22) * 1000 + 500 = 52222500

    Args:
        basename: Filename without directory path.

    Returns:
        Time-of-day in milliseconds since midnight.
    """
    raw = basename.split("_")[1].split(".")[0]
    hh  = int(raw[0:2])
    mm  = int(raw[2:4])
    ss  = int(raw[4:6])
    ms  = int(raw[6:9])
    return (hh * 3600 + mm * 60 + ss) * 1000 + ms


def parse_duration_ms(dur_str: str) -> int:
    """
    Parse a duration string in "MM:SSmin" format to milliseconds.

    Example: "02:15min" -> 135000 ms

    Args:
        dur_str: Duration string from a compact detection CSV.

    Returns:
        Duration in milliseconds.
    """
    d = dur_str.strip().replace("min", "").replace("s", "")
    parts = d.split(":")
    return (int(parts[0]) * 60 + int(parts[1])) * 1000


def ts_to_time(ts_ms: int, midnight_ms: int) -> str:
    """
    Convert an absolute UNIX timestamp to a HH:MM:SS string relative to the
    given midnight reference.

    Args:
        ts_ms:      Absolute UNIX timestamp in milliseconds.
        midnight_ms: Midnight reference timestamp in milliseconds.

    Returns:
        Time string in HH:MM:SS format.
    """
    elapsed_s = (ts_ms - midnight_ms) // 1000
    hh = elapsed_s // 3600
    mm = (elapsed_s % 3600) // 60
    ss = elapsed_s % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def find_transect(ts_ms: int, transects: list) -> tuple:
    """
    Find the transect whose GPS log covers the given timestamp and return the
    closest position.

    The timestamp is compared against the min/max of each transect's timestamp
    column. The first matching transect is used (transects should not overlap
    in time).

    Args:
        ts_ms:     Target UNIX timestamp in milliseconds.
        transects: List of (transect_id, gps_dataframe) tuples.

    Returns:
        (transect_id, latitude, longitude) or (None, None, None) if no match.
    """
    for tid, gps in transects:
        if gps["timestamp"].min() <= ts_ms <= gps["timestamp"].max():
            idx = (gps["timestamp"] - ts_ms).abs().argmin()
            return tid, float(gps.iloc[idx]["latitude"]), float(gps.iloc[idx]["longitude"])
    return None, None, None


def load_transects(gps_dir: str) -> list:
    """
    Load all per-transect GPS CSV files from a directory.

    Expected filenames: transetto_<id>.csv
    Required column: timestamp (UNIX seconds or milliseconds).

    Args:
        gps_dir: Directory containing transect GPS files.

    Returns:
        List of (transect_id, DataFrame) tuples, sorted by filename.
    """
    transects = []
    for f in sorted(glob.glob(os.path.join(gps_dir, "transetto_*.csv"))):
        tid = os.path.basename(f).replace("transetto_", "").replace(".csv", "")
        df = pd.read_csv(f)
        df["timestamp"] = df["timestamp"].astype("int64")
        transects.append((tid, df))
        print(f"  GPS transetto_{tid}: {len(df)} rows")
    return transects


# ---------------------------------------------------------------------------
# Data loaders for raw file modes
# ---------------------------------------------------------------------------

def rows_from_datafiles(det_dir: str, transects: list) -> list:
    """
    Build summary rows from frame-by-frame detection CSVs (*_data.csv).

    For each file:
        - Extracts the 4-digit MMDD prefix to look up the midnight reference.
        - Reads ts_abs_ms range and Totale max from the CSV.
        - Looks up the closest transect and GPS position at the end timestamp.

    Args:
        det_dir:   Directory containing *_data.csv files.
        transects: List of (transect_id, DataFrame) tuples from load_transects.

    Returns:
        List of row dictionaries for the master DataFrame.
    """
    rows = []
    for f in sorted(glob.glob(os.path.join(det_dir, "*_data.csv"))):
        df = pd.read_csv(f)
        base = os.path.basename(f)
        prefix = base[4:8]  # Extract MMDD from GLDS<MMDD>_...
        midnight = MIDNIGHT_BY_PREFIX.get(prefix)
        if not midnight:
            print(f"  Warning: unknown prefix '{prefix}' in {base} — skipping.")
            continue

        ts_start = int(df["ts_abs_ms"].min())
        ts_end   = int(df["ts_abs_ms"].max())
        max_tot  = int(df["Totale"].max())
        tid, lat, lon = find_transect(ts_end, transects)
        dt = datetime.datetime.fromtimestamp(ts_start / 1000, tz=datetime.timezone.utc)

        rows.append({
            "data":         dt.strftime("%Y-%m-%d"),
            "giorno":       f"GLDS{prefix}",
            "file":         base,
            "ora_inizio":   ts_to_time(ts_start, midnight),
            "ts_inizio_ms": ts_start,
            "ts_fine_ms":   ts_end,
            "durata_s":     round((ts_end - ts_start) / 1000, 1),
            "max_ostriche": max_tot,
            "transetto":    tid or "N/A",
            "latitudine":   round(lat, 5) if lat is not None else "",
            "longitudine":  round(lon, 5) if lon is not None else "",
            "fonte":        "frame-by-frame CSV",
        })
        print(f"  {base}: max={max_tot:4d} -> {'T' + tid if tid else 'N/A'}")
    return rows


def rows_from_compact(compact_dir: str, transects: list) -> list:
    """
    Build summary rows from compact detection CSVs.

    Compact format: a single-line CSV with "<max_count>, <MM:SSmin>"
    Example file content: "87, 02:15min"

    The absolute start timestamp is reconstructed from the filename's
    time-of-day component and the MMDD midnight reference.

    Args:
        compact_dir: Directory containing compact detection CSV files.
        transects:   List of (transect_id, DataFrame) tuples.

    Returns:
        List of row dictionaries for the master DataFrame.
    """
    rows = []
    # Exclude any *_data.csv files that may have been placed in this folder
    files = [x for x in glob.glob(os.path.join(compact_dir, "*.csv")) if "_data" not in x]
    for f in sorted(files):
        with open(f) as fp:
            content = fp.read().strip()
        if "," not in content:
            continue

        max_str, dur_str = content.split(",", 1)
        max_ost  = int(max_str.strip())
        dur_ms   = parse_duration_ms(dur_str.strip())
        base     = os.path.basename(f)
        prefix   = base[4:8]
        midnight = MIDNIGHT_BY_PREFIX.get(prefix)
        if not midnight:
            print(f"  Warning: unknown prefix '{prefix}' in {base} — skipping.")
            continue

        ts_start = midnight + parse_filename_ms(base)
        ts_end   = ts_start + dur_ms
        tid, lat, lon = find_transect(ts_end, transects)
        dt = datetime.datetime.fromtimestamp(ts_start / 1000, tz=datetime.timezone.utc)

        rows.append({
            "data":         dt.strftime("%Y-%m-%d"),
            "giorno":       f"GLDS{prefix}",
            "file":         base,
            "ora_inizio":   ts_to_time(ts_start, midnight),
            "ts_inizio_ms": ts_start,
            "ts_fine_ms":   ts_end,
            "durata_s":     round(dur_ms / 1000, 1),
            "max_ostriche": max_ost,
            "transetto":    tid or "N/A",
            "latitudine":   round(lat, 5) if lat is not None else "",
            "longitudine":  round(lon, 5) if lon is not None else "",
            "fonte":        "compact CSV",
        })
        print(f"  {base}: max={max_ost:4d} -> {'T' + tid if tid else 'N/A'}")
    return rows


# ---------------------------------------------------------------------------
# HTML report builder
# ---------------------------------------------------------------------------

def build_html(df_all: pd.DataFrame, output_file: str) -> None:
    """
    Generate the self-contained HTML report.

    The report includes:
        - A Chart.js scatter plot (longitude on X axis, max oysters on Y axis).
          One dataset per (day, transect) group, color-coded.
          Peak clip per group highlighted in amber.
          Clips without GPS coordinates are excluded from the chart.
        - A full data table with all clips (including those without GPS).
          Rows without GPS are visually de-emphasized.
        - A PNG export button using html2canvas (2.5x scale).
        - A CSV export button (client-side, no server needed).

    Args:
        df_all:      Master DataFrame with all clips.
        output_file: Path for the output HTML file.
    """
    # Filter to clips with valid GPS for the chart
    df_plot = df_all[df_all["transetto"] != "N/A"].copy()
    df_plot["longitudine"] = pd.to_numeric(df_plot["longitudine"], errors="coerce")
    df_plot["latitudine"]  = pd.to_numeric(df_plot["latitudine"],  errors="coerce")
    df_plot = (
        df_plot
        .dropna(subset=["longitudine", "latitudine"])
        .sort_values(["transetto", "longitudine"])
    )

    # Color palette for dataset series (border + transparent fill)
    palette = [
        {"border": "#2563eb", "bg": "rgba(37,99,235,0.07)"},
        {"border": "#16a34a", "bg": "rgba(22,163,74,0.07)"},
        {"border": "#dc2626", "bg": "rgba(220,38,38,0.07)"},
        {"border": "#9333ea", "bg": "rgba(147,51,234,0.07)"},
        {"border": "#ea580c", "bg": "rgba(234,88,12,0.07)"},
        {"border": "#0891b2", "bg": "rgba(8,145,178,0.07)"},
    ]

    # Group clips by (day, transect) for separate chart series
    groups: dict = {}
    for _, row in df_plot.iterrows():
        key = f"{row['giorno']} - Transetto {row['transetto']}"
        groups.setdefault(key, []).append(row)

    datasets = []
    for i, (label, clips) in enumerate(sorted(groups.items())):
        col = palette[i % len(palette)]
        max_g = max(r["max_ostriche"] for r in clips)
        datasets.append({
            "label": label,
            "data": [
                {
                    "x":      float(r["longitudine"]),
                    "y":      int(r["max_ostriche"]),
                    "time":   str(r["ora_inizio"]),
                    "lat":    float(r["latitudine"]),
                    "frames": float(r.get("durata_s", 0)),
                    "file":   str(r["file"]),
                }
                for r in clips
            ],
            "borderColor":        col["border"],
            "backgroundColor":    col["bg"],
            # Highlight the peak clip in amber; all others use the series color
            "pointBackgroundColor": [
                "#f59e0b" if r["max_ostriche"] == max_g else col["border"] for r in clips
            ],
            "pointRadius":      [8 if r["max_ostriche"] == max_g else 5 for r in clips],
            "pointBorderColor": "#fff",
            "pointBorderWidth": 2,
            "pointHoverRadius": 10,
            "fill":             True,
            "tension":          0.3,
            "borderWidth":      2,
            "parsing":          {"xAxisKey": "x", "yAxisKey": "y"},
        })

    # Summary statistics for the header cards
    max_val    = int(df_all["max_ostriche"].max())
    n_clips    = len(df_all)
    n_gps      = len(df_plot)
    n_days     = df_all["data"].nunique()
    n_above100 = int((df_all["max_ostriche"] > 100).sum())

    data_js  = json.dumps({"datasets": datasets})
    table_js = json.dumps(
        df_all.sort_values(["data", "ts_inizio_ms"]).to_dict(orient="records")
    )

    html = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Oyster Presence — Trans Lagoonal Survey</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f8fafc;color:#0f172a;padding:32px 24px;max-width:1200px;margin:0 auto}}
header{{margin-bottom:28px}}
.header-top{{display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:16px}}
h1{{font-size:22px;font-weight:700;color:#0f172a}}
.subtitle{{font-size:13px;color:#64748b;margin-top:4px}}
.btn-group{{display:flex;gap:8px;flex-wrap:wrap}}
.btn{{padding:8px 16px;border-radius:6px;border:none;cursor:pointer;font-size:13px;font-weight:600}}
.btn-primary{{background:#2563eb;color:#fff}}.btn-primary:hover{{background:#1d4ed8}}
.btn-secondary{{background:#f1f5f9;color:#374151;border:1px solid #e2e8f0}}.btn-secondary:hover{{background:#e2e8f0}}
.stats-row{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:24px}}
.stat{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px}}
.stat-lbl{{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px}}
.stat-val{{font-size:28px;font-weight:700;color:#0f172a}}
.stat-sub{{font-size:11px;color:#94a3b8;margin-top:2px}}
#chartCard,#tableCard{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:24px;margin-bottom:20px}}
.chart-hdr,.table-hdr{{margin-bottom:8px}}
.chart-hdr h2,.table-hdr h3{{font-size:15px;font-weight:700}}
.chart-sub{{font-size:11px;color:#94a3b8;margin-bottom:16px}}
.canvas-wrap{{position:relative;height:380px}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:12px}}
th{{background:#f8fafc;padding:10px 11px;text-align:left;font-size:11px;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:.4px;border-bottom:2px solid #e2e8f0}}
tbody tr:hover{{background:#f8fafc}}
tbody tr.no-gps td{{opacity:.55;font-style:italic}}
td{{padding:8px 11px;color:#374151}}
td.num{{font-weight:700;color:#0f172a;font-size:12px}}
td.peak{{font-weight:700;color:#2563eb;font-size:12px}}
.tag{{display:inline-block;font-size:9px;padding:2px 7px;border-radius:99px;font-weight:700}}
.t1{{background:#dbeafe;color:#1d4ed8}}.t2{{background:#dcfce7;color:#15803d}}
.t3{{background:#fce7f3;color:#be185d}}.tna{{background:#f1f5f9;color:#64748b}}
.d0114{{background:#fef3c7;color:#92400e}}.d1106{{background:#ede9fe;color:#6b21a8}}
.bar-bg{{background:#e2e8f0;border-radius:3px;height:5px;overflow:hidden;min-width:70px}}
.bar-fill{{height:100%;background:#2563eb;border-radius:3px}}
footer{{font-size:9px;color:#94a3b8;text-align:right;margin-top:16px}}
@media(max-width:700px){{.stats-row{{grid-template-columns:repeat(2,1fr)}};body{{padding:16px 12px}}}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div class="header-top">
    <div>
      <h1>Oyster presence along the Trans Lagoonal</h1>
      <p class="subtitle">{n_clips} clip · {n_gps} with GPS · {n_days} survey day{'s' if n_days != 1 else ''} · Laguna di Venezia</p>
    </div>
    <div class="btn-group">
      <button class="btn btn-primary" onclick="downloadChartPNG()">Download Chart PNG</button>
      <button class="btn btn-secondary" onclick="downloadCSV()">Download Table CSV</button>
    </div>
  </div>
</header>

<div class="stats-row">
  <div class="stat"><div class="stat-lbl">Max oysters</div><div class="stat-val">{max_val}</div><div class="stat-sub">absolute peak</div></div>
  <div class="stat"><div class="stat-lbl">Total clips</div><div class="stat-val">{n_clips}</div><div class="stat-sub">{n_gps} with GPS coordinates</div></div>
  <div class="stat"><div class="stat-lbl">Survey days</div><div class="stat-val">{n_days}</div><div class="stat-sub">field sessions</div></div>
  <div class="stat"><div class="stat-lbl">Clips > 100 oysters</div><div class="stat-val">{n_above100}</div><div class="stat-sub">out of {n_clips} total</div></div>
</div>

<div id="chartCard">
  <div class="chart-hdr"><h2>Oyster presence along the Trans Lagoonal</h2></div>
  <p class="chart-sub">Maximum oyster count per clip · X axis = GPS longitude · clips without GPS coordinates excluded</p>
  <div class="canvas-wrap"><canvas id="mainChart"></canvas></div>
</div>

<div id="tableCard">
  <div class="table-hdr"><h3>All clips ({n_clips})</h3></div>
  <table>
    <thead><tr>
      <th>Day</th><th>Start time</th><th>Duration (s)</th><th>Max oysters</th>
      <th>Bar</th><th>Transect</th><th>Latitude</th><th>Longitude</th><th>Source</th>
    </tr></thead>
    <tbody id="tbody"></tbody>
  </table>
</div>
<footer>Laguna di Venezia · AI Oyster Detection · Trans Lagoonal Survey</footer>
</div>

<script>
const chartData = {data_js};
const tableRows = {table_js};
const GMAX      = {max_val};

// Populate table
const tbody = document.getElementById('tbody');
tableRows.forEach(d => {{
  const pct    = (d.max_ostriche / GMAX * 100).toFixed(1);
  const isPeak = d.max_ostriche === GMAX;
  const noGps  = !d.latitudine || d.transetto === 'N/A';
  const tagT   = {{1:'t1', 2:'t2', 3:'t3'}}[d.transetto] || 'tna';
  const tagD   = d.giorno === 'GLDS0114' ? 'd0114' : 'd1106';
  tbody.innerHTML += `<tr class="${{noGps ? 'no-gps' : ''}}">
    <td><span class="tag ${{tagD}}">${{d.giorno}}</span></td>
    <td>${{d.ora_inizio}}</td>
    <td style="color:#94a3b8">${{d.durata_s ?? ''}}</td>
    <td class="${{isPeak ? 'peak' : 'num'}}">${{d.max_ostriche}}${{isPeak ? ' *' : ''}}</td>
    <td><div class="bar-bg"><div class="bar-fill" style="width:${{pct}}%"></div></div></td>
    <td><span class="tag ${{tagT}}">${{d.transetto === 'N/A' ? 'N/A' : 'T' + d.transetto}}</span></td>
    <td style="font-size:10px;color:#64748b">${{d.latitudine || '-'}}</td>
    <td style="font-size:10px;color:#64748b">${{d.longitudine || '-'}}</td>
    <td style="font-size:9px;color:#94a3b8">${{d.fonte ?? ''}}</td>
  </tr>`;
}});

// Initialize chart
const ctx   = document.getElementById('mainChart').getContext('2d');
const chart = new Chart(ctx, {{
  type: 'line',
  data: chartData,
  options: {{
    responsive: true,
    maintainAspectRatio: false,
    animation: {{duration: 1200, easing: 'easeInOutQuart'}},
    plugins: {{
      legend: {{labels: {{color: '#374151', font: {{size: 11}}, boxWidth: 12, padding: 16}}}},
      tooltip: {{
        backgroundColor: '#1e293b', titleColor: '#94a3b8', bodyColor: '#f1f5f9',
        borderColor: '#334155', borderWidth: 1, padding: 11,
        callbacks: {{
          title:      items => `${{chartData.datasets[items[0].datasetIndex].label}} · ${{items[0].raw.time}}`,
          label:      item  => `  Max oysters: ${{item.raw.y}}`,
          afterLabel: item  => [
            `  Lat: ${{item.raw.lat?.toFixed(5)}} N`,
            `  Lon: ${{item.raw.x?.toFixed(5)}} E`,
            `  Duration: ${{item.raw.frames}} s`
          ]
        }}
      }}
    }},
    scales: {{
      x: {{
        type: 'linear',
        ticks: {{color: '#64748b', font: {{size: 10}}, callback: v => v.toFixed(3) + ' E', maxTicksLimit: 12}},
        grid: {{color: '#f1f5f9'}},
        border: {{color: '#e2e8f0'}},
        title: {{display: true, text: 'GPS longitude (transect direction)', color: '#94a3b8', font: {{size: 10}}, padding: {{top: 8}}}}
      }},
      y: {{
        min: 0,
        ticks: {{color: '#64748b', font: {{size: 10}}, stepSize: 50}},
        grid: {{color: '#f1f5f9'}},
        border: {{color: '#e2e8f0'}},
        title: {{display: true, text: 'Number of oysters', color: '#94a3b8', font: {{size: 10}}, padding: {{bottom: 8}}}}
      }}
    }}
  }}
}});

function downloadChartPNG() {{
  const btn = event.target;
  btn.textContent = 'Generating...';
  btn.disabled = true;
  html2canvas(document.getElementById('chartCard'), {{
    scale: 2.5, backgroundColor: '#ffffff', useCORS: true, logging: false
  }}).then(canvas => {{
    const a = document.createElement('a');
    a.download = 'oyster_presence_trans_lagoonal.png';
    a.href = canvas.toDataURL('image/png');
    a.click();
    btn.textContent = 'Download Chart PNG';
    btn.disabled = false;
  }});
}}

function downloadCSV() {{
  const headers = ['Day', 'Start time', 'Duration (s)', 'Max oysters', 'Transect', 'Latitude', 'Longitude', 'File', 'Source'];
  const rows = tableRows.map(d => [
    d.giorno, d.ora_inizio, d.durata_s ?? '', d.max_ostriche,
    d.transetto, d.latitudine || '', d.longitudine || '', d.file || '', d.fonte || ''
  ]);
  const csv = [headers, ...rows].map(r => r.map(v => `"${{v}}"`).join(',')).join('\\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {{type: 'text/csv;charset=utf-8;'}}));
  a.download = 'oyster_data_export.csv';
  a.click();
}}
</script>
</body>
</html>"""

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nChart saved: {output_file}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Oyster Detection — Transect Chart Generator. "
                    "Reads detection CSVs and GPS logs and produces a self-contained HTML report."
    )
    parser.add_argument("--master_csv", default=MASTER_CSV,
                        help=f"Path to pre-built master CSV (default: {MASTER_CSV}). "
                             "If present, raw file loading is skipped.")
    parser.add_argument("--gps_dir", default=GPS_DIR,
                        help=f"Directory containing transetto_*.csv GPS files (default: {GPS_DIR}).")
    parser.add_argument("--detection_dir", default=DETECTION_DIR,
                        help=f"Directory containing *_data.csv frame-by-frame detection files (default: {DETECTION_DIR}).")
    parser.add_argument("--detection_compact", default=DETECTION_COMPACT,
                        help=f"Directory containing compact detection CSVs (default: {DETECTION_COMPACT}).")
    parser.add_argument("--output", default=OUTPUT_FILE,
                        help=f"Output HTML file path (default: {OUTPUT_FILE}).")
    args = parser.parse_args()

    print("\nOyster Detection — Transect Chart Generator\n")

    # Ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Derive master CSV save path alongside the output file
    master_csv_path = args.master_csv
    if out_dir and not os.path.isabs(master_csv_path) and master_csv_path == MASTER_CSV:
        master_csv_path = os.path.join(out_dir, MASTER_CSV)

    if os.path.exists(args.master_csv):
        # Mode A: pre-built master CSV
        print(f"Loading master CSV: {args.master_csv}")
        df_all = pd.read_csv(args.master_csv)
        print(f"  {len(df_all)} rows loaded.")
    else:
        # Mode B: build from raw GPS and detection files
        print("Master CSV not found — loading raw files.")
        if not os.path.exists(args.gps_dir):
            print(f"ERROR: GPS directory '{args.gps_dir}/' not found.")
            sys.exit(1)

        transects = load_transects(args.gps_dir)
        rows = []

        if os.path.exists(args.detection_dir):
            print(f"\nFrame-by-frame detection files ({args.detection_dir}/)...")
            rows += rows_from_datafiles(args.detection_dir, transects)

        if os.path.exists(args.detection_compact):
            print(f"\nCompact detection files ({args.detection_compact}/)...")
            rows += rows_from_compact(args.detection_compact, transects)

        if not rows:
            print("ERROR: No clip data found.")
            sys.exit(1)

        df_all = (
            pd.DataFrame(rows)
            .sort_values(["data", "ts_inizio_ms"])
            .reset_index(drop=True)
        )
        df_all.to_csv(master_csv_path, index=False)
        print(f"\nMaster CSV saved: {master_csv_path}")

    df_all = df_all.sort_values(["data", "ts_inizio_ms"]).reset_index(drop=True)
    n_gps = int((df_all["transetto"] != "N/A").sum())
    print(f"\n{len(df_all)} clips · {n_gps} with GPS — generating chart...")

    build_html(df_all, args.output)
    print("Done.\n")
