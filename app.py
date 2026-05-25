import streamlit as st
import subprocess
import os
import time
import threading
import queue
import re
from pathlib import Path
from datetime import datetime

# --- CONFIGURAZIONE INIZIALE ---
st.set_page_config(page_title="Nautilus Oyster Detection", layout="wide")

WORKSPACE_DIR = Path("workspace")
INPUTS_DIR = WORKSPACE_DIR / "inputs"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"

for d in [INPUTS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- FUNZIONI DI SUPPORTO ---
def parse_glds_filename_to_timestamp(filename, year):
    """Estrae MMDD e HHMMSSms dal filename e lo converte in timestamp UNIX ms."""
    match = re.search(r'(?:GLDS)?(\d{4})_(\d{9})', filename)
    if match:
        mmdd = match.group(1)
        hhmmssms = match.group(2)
        
        month, day = int(mmdd[0:2]), int(mmdd[2:4])
        hour, minute, sec, ms = int(hhmmssms[0:2]), int(hhmmssms[2:4]), int(hhmmssms[4:6]), int(hhmmssms[6:9])
        
        try:
            dt = datetime(year, month, day, hour, minute, sec)
            return int(dt.timestamp() * 1000) + ms
        except ValueError:
            return 0
    return 0

# --- GESTIONE STATO E THREADING ---
def init_state():
    defaults = {
        "proc_gps": None,
        "proc_yolo": None,
        "queue_gps": queue.Queue(),
        "queue_yolo": queue.Queue(),
        "log_gps": [],
        "log_yolo": "",
        "yolo_progress": 0,
        "last_yolo_msg": ""
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

def stream_reader(stream, out_queue):
    try:
        for char in iter(lambda: stream.read(1), ''):
            if not char:
                break
            out_queue.put(char)
    except Exception:
        pass
    finally:
        stream.close()

def start_process(cmd, key_proc, key_queue):
    proc = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True, 
        bufsize=1
    )
    st.session_state[key_proc] = proc
    t = threading.Thread(target=stream_reader, args=(proc.stdout, st.session_state[key_queue]))
    t.daemon = True
    t.start()

def terminate_process(key_proc):
    proc = st.session_state.get(key_proc)
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        st.session_state[key_proc] = None

def drain_queue_gps():
    q = st.session_state.queue_gps
    buffer = ""
    while not q.empty():
        try:
            char = q.get_nowait()
            if char == '\n':
                st.session_state.log_gps.append(buffer)
                buffer = ""
                if len(st.session_state.log_gps) > 15:
                    st.session_state.log_gps.pop(0)
            else:
                buffer += char
        except queue.Empty:
            break

def drain_queue_yolo():
    q = st.session_state.queue_yolo
    while not q.empty():
        try:
            char = q.get_nowait()
            if char in ('\r', '\n'):
                line = st.session_state.log_yolo
                if "Progress:" in line:
                    try:
                        pct_str = line.split("Progress:")[1].split("%")[0].strip()
                        st.session_state.yolo_progress = int(pct_str)
                    except ValueError:
                        pass
                if line.strip():
                    st.session_state.last_yolo_msg = line.strip()
                st.session_state.log_yolo = ""
            else:
                st.session_state.log_yolo += char
        except queue.Empty:
            break

# --- INTERFACCIA UTENTE ---
st.title("NAUTILUS - Sistema Rilevamento Ostriche")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Acquisizione Live GPS", 
    "Rilevamento Video", 
    "Sincronizzazione Dati", 
    "Visualizzazione Risultati",
    "Analisi Training",
    "Grafico Transetti",
])

# -- TAB 1: MAVLINK GPS --
with tab1:
    st.header("Modulo di Registrazione MAVLink")
    
    col_g1, col_g2 = st.columns([2, 1])
    with col_g1:
        conn_string = st.text_input("Stringa di Connessione", value="http://192.168.2.2:6040")
        gps_filename = st.text_input("Nome File Output (CSV)", value="gps_log.csv")
        
        # Pulsanti raggruppati orizzontalmente
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Verifica Connessione", use_container_width=True):
                with st.spinner("Controllo connessione in corso (5 sec)..."):
                    test_proc = subprocess.Popen(
                        ["python", "gps_mavlink.py", "--connection", conn_string, "--output", "test_conn.csv"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE
                    )
                    time.sleep(5)
                    test_proc.terminate()
                    if Path("test_conn.csv").exists() and Path("test_conn.csv").stat().st_size > 0:
                        st.success("Connessione riuscita. Ricezione pacchetti confermata.")
                        Path("test_conn.csv").unlink()
                    else:
                        st.error("Connessione fallita. Nessun pacchetto MAVLink rilevato.")
        
        with b2:
            if st.session_state.proc_gps is None:
                if st.button("Avvia Registrazione", type="primary", use_container_width=True):
                    out_path = WORKSPACE_DIR / gps_filename
                    cmd = ["python", "gps_mavlink.py", "--connection", conn_string, "--output", str(out_path)]
                    start_process(cmd, "proc_gps", "queue_gps")
                    st.session_state.log_gps = []
                    st.rerun()
            else:
                if st.button("Ferma Registrazione", type="primary", use_container_width=True):
                    terminate_process("proc_gps")
                    st.success("Registrazione interrotta.")
                    st.rerun()

    if st.session_state.proc_gps is not None:
        st.subheader("Console Output GPS")
        drain_queue_gps()
        log_text = "\n".join(st.session_state.log_gps)
        st.code(log_text if log_text else "In attesa di dati...", language="text")

# -- TAB 2: YOLO PROCESSOR --
with tab2:
    st.header("Elaborazione Visione Artificiale (YOLO)")
    
    upload_file = st.file_uploader("Sorgente (Video o Immagine)", type=["mp4", "avi", "jpg", "jpeg", "png"])
    
    col_y1, col_y2, col_y3 = st.columns(3)
    
    with col_y1:
        model_type = st.radio("Tipologia Modello", ["Locale", "Roboflow"])
        if model_type == "Locale":
            local_model = st.text_input("Percorso Modello", value="models/best.pt")
            rf_model, rf_key = "", ""
        else:
            local_model = ""
            rf_model = st.text_input("ID Modello Roboflow", value="oyster-project/2")
            rf_key = st.text_input("API Key Roboflow", type="password")
            
    with col_y2:
        st.write("Parametri Temporali")
        current_year = datetime.now().year
        year_input = st.number_input("Anno di Registrazione", value=current_year, step=1, help="Usato per calcolare il timestamp se estratto dal nome file.")
        
        # Calcolo automatico del timestamp dal nome file
        auto_ts = 0
        if upload_file is not None:
            auto_ts = parse_glds_filename_to_timestamp(upload_file.name, year_input)
            if auto_ts > 0:
                st.info(f"Timestamp rilevato dal file: {auto_ts}")
                
        start_ts = st.number_input("Timestamp Avvio (ms)", value=auto_ts, step=1000, format="%d", help="0 per disabilitare o sovrascrivi manualmente.")

    with col_y3:
        st.write("Esecuzione")
        session_name = st.text_input("Nome Cartella Sessione", value=f"analisi_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        st.write("") # Spaziatura
        
        if upload_file is not None:
            if st.session_state.proc_yolo is None:
                if st.button("Avvia Rilevamento", type="primary", use_container_width=True):
                    source_path = INPUTS_DIR / upload_file.name
                    with open(source_path, "wb") as f:
                        f.write(upload_file.getbuffer())
                    
                    cmd = ["python", "yolo_processor.py", "--source", str(source_path), "--output", str(OUTPUTS_DIR / session_name), "--timestamp", str(start_ts)]
                    if model_type == "Locale":
                        cmd.extend(["--model", local_model])
                    else:
                        cmd.extend(["--rf_model", rf_model, "--api_key", rf_key])
                    
                    st.session_state.yolo_progress = 0
                    st.session_state.last_yolo_msg = "Inizializzazione motore di inferenza..."
                    start_process(cmd, "proc_yolo", "queue_yolo")
                    st.rerun()
            else:
                if st.button("Ferma Rilevamento", type="primary", use_container_width=True):
                    terminate_process("proc_yolo")
                    st.warning("Processo YOLO interrotto dall'utente.")
                    st.rerun()

    if st.session_state.proc_yolo is not None:
        st.subheader("Stato Elaborazione")
        drain_queue_yolo()
        st.progress(st.session_state.yolo_progress / 100.0)
        st.text(st.session_state.get("last_yolo_msg", ""))
        
        if st.session_state.proc_yolo.poll() is not None:
            st.success("Elaborazione YOLO completata.")
            terminate_process("proc_yolo")

# -- TAB 3: SINCRONIZZAZIONE DATI --
with tab3:
    st.header("Fusione Dati (Merge GPS-Detections)")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("Dati Rilevamento (Video/Immagini)")
        use_manual_det = st.toggle("Usa file Detection personalizzato")
        if use_manual_det:
            det_file = st.file_uploader("Carica CSV Detection", type=["csv"], key="up_det")
            det_path = INPUTS_DIR / det_file.name if det_file else None
            if det_file:
                with open(det_path, "wb") as f: f.write(det_file.getbuffer())
        else:
            det_options = list(OUTPUTS_DIR.glob("**/*_data.csv"))
            det_path = st.selectbox("Seleziona CSV Detection da Sessioni precedenti", det_options, format_func=lambda x: str(x.relative_to(OUTPUTS_DIR)) if x else "Nessun file")

    with col_s2:
        st.subheader("Dati Telemetria (GPS)")
        use_manual_gps = st.toggle("Usa file GPS personalizzato")
        if use_manual_gps:
            gps_file = st.file_uploader("Carica CSV GPS", type=["csv"], key="up_gps")
            gps_path = INPUTS_DIR / gps_file.name if gps_file else None
            if gps_file:
                with open(gps_path, "wb") as f: f.write(gps_file.getbuffer())
        else:
            gps_options = list(WORKSPACE_DIR.glob("*.csv")) + list(INPUTS_DIR.glob("*.csv"))
            gps_path = st.selectbox("Seleziona Log GPS", gps_options, format_func=lambda x: str(x.relative_to(WORKSPACE_DIR)) if x else "Nessun file")

    sync_output_folder = st.text_input("Cartella di Destinazione", value=f"merge_{datetime.now().strftime('%Y%m%d_%H%M')}")

    if st.button("Esegui Sincronizzazione", type="primary"):
        if det_path and gps_path:
            out_target = OUTPUTS_DIR / sync_output_folder
            out_target.mkdir(exist_ok=True)
            
            with st.spinner("Sincronizzazione basata su timestamp in corso..."):
                cmd = ["python", "gps_utils.py", "--detections", str(det_path), "--gps", str(gps_path), "--output", str(out_target)]
                res = subprocess.run(cmd, capture_output=True, text=True)
                
                if res.returncode == 0:
                    st.success(f"Operazione completata con successo nella cartella: {out_target.name}")
                else:
                    st.error("Si e verificato un errore durante la sincronizzazione.")
                    st.code(res.stderr)
        else:
            st.error("Selezionare entrambi i file (Detection e GPS) prima di procedere.")

# -- TAB 4: VISUALIZZAZIONE --
with tab4:
    st.header("Archivio Risultati Generati")
    
    if st.button("Aggiorna Indice"):
        st.rerun()
        
    session_folders = [d for d in OUTPUTS_DIR.iterdir() if d.is_dir()]
    session_folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    if not session_folders:
        st.info("Nessuna sessione trovata nella cartella outputs.")
        
    for sess in session_folders:
        with st.expander(f"Cartella: {sess.name}", expanded=False):
            # Identificazione specifica delle mappe generate
            map_plot = list(sess.glob("*_plot_map.png"))
            time_plot = list(sess.glob("*_plot_time.png"))
            other_imgs = [p for p in sess.glob("*.png") if p not in map_plot and p not in time_plot] + list(sess.glob("*.jpg"))
            
            # Visualizzazione Layout Mappe
            if map_plot or time_plot:
                img_cols = st.columns(2)
                if map_plot:
                    img_cols[0].markdown("**Mappa Distribuzione Spaziale (Lat/Lon)**")
                    img_cols[0].image(str(map_plot[0]), use_container_width=True)
                if time_plot:
                    img_cols[1].markdown("**Grafico Densita Ostriche nel Tempo**")
                    img_cols[1].image(str(time_plot[0]), use_container_width=True)
            
            if other_imgs:
                st.markdown("**Altre immagini generate (Frame/Annotazioni):**")
                cols = st.columns(4)
                for idx, img in enumerate(other_imgs):
                    cols[idx % 4].image(str(img), caption=img.name, use_container_width=True)

            st.divider()
            
            # File scaricabili (Esclusi PNG generici per pulizia UI, inclusi dati utili)
            downloadable_files = list(sess.glob("*.csv")) + list(sess.glob("*.kml")) + list(sess.glob("*.geojson")) + list(sess.glob("*.mp4"))
            
            if downloadable_files:
                st.markdown("**File Analisi Disponibili per il Download:**")
                dl_cols = st.columns(4)
                for idx, fpath in enumerate(downloadable_files):
                    with open(fpath, "rb") as fp:
                        dl_cols[idx % 4].download_button(
                            label=f"⬇ {fpath.suffix[1:].upper()} - {fpath.name}",
                            data=fp,
                            file_name=fpath.name,
                            key=f"dl_{sess.name}_{fpath.name}"
                        )
            else:
                st.write("Nessun dato geospaziale o video elaborato disponibile.")


# -- TAB 5: ANALISI TRAINING --
with tab5:
    st.header("Analisi Risultati di Training YOLO")
    st.markdown("Carica il file `results.csv` prodotto da Ultralytics durante il training per generare i grafici di loss e metriche.")

    results_file = st.file_uploader("File results.csv (output Ultralytics)", type=["csv"], key="up_results")
    training_session = st.text_input("Nome Cartella Output", value=f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    if results_file is not None:
        if st.button("Genera Grafici", type="primary"):
            results_path = INPUTS_DIR / results_file.name
            with open(results_path, "wb") as f:
                f.write(results_file.getbuffer())

            out_target = OUTPUTS_DIR / training_session
            out_target.mkdir(exist_ok=True)

            with st.spinner("Analisi in corso..."):
                cmd = ["python", "analizza_result.py", "--input", str(results_path), "--output", str(out_target)]
                res = subprocess.run(cmd, capture_output=True, text=True)

            if res.returncode == 0:
                st.success(f"Grafici salvati in: {out_target.name}")
                st.code(res.stdout, language="text")

                loss_img   = list(out_target.glob("graph_loss.png"))
                metric_img = list(out_target.glob("graph_metrics.png"))
                if loss_img or metric_img:
                    img_cols = st.columns(2)
                    if loss_img:
                        img_cols[0].markdown("**Training & Validation Loss**")
                        img_cols[0].image(str(loss_img[0]), use_container_width=True)
                    if metric_img:
                        img_cols[1].markdown("**Accuracy Metrics (mAP & Recall)**")
                        img_cols[1].image(str(metric_img[0]), use_container_width=True)
            else:
                st.error("Errore durante l'analisi.")
                st.code(res.stderr)

# -- TAB 6: GRAFICO TRANSETTI --
with tab6:
    st.header("Grafico Interattivo Transetti (Ostriche per Clip)")
    st.markdown(
        "Genera un report HTML interattivo con scatter plot e tabella dati per tutti i transetti. "
        "Richiede file GPS per transetto (`transetto_*.csv`) e i CSV di rilevamento (`*_data.csv`)."
    )

    col_c1, col_c2 = st.columns(2)

    with col_c1:
        use_master = st.toggle("Usa Master CSV pre-costruito")
        if use_master:
            master_file = st.file_uploader("Carica master_ostriche.csv", type=["csv"], key="up_master")
            master_path = str(INPUTS_DIR / master_file.name) if master_file else None
            if master_file:
                with open(master_path, "wb") as f:
                    f.write(master_file.getbuffer())
            det_dir_val  = ""
            gps_dir_val  = ""
        else:
            master_path  = None
            det_options  = sorted({str(p.parent) for p in OUTPUTS_DIR.glob("**/*_data.csv")})
            det_dir_val  = st.selectbox(
                "Cartella Detection CSVs (*_data.csv)",
                det_options,
                format_func=lambda x: str(Path(x).relative_to(OUTPUTS_DIR)) if x else "—",
            ) if det_options else st.text_input("Percorso cartella Detection CSVs", value="")
            gps_dir_val  = st.text_input("Cartella GPS transetti (transetto_*.csv)", value="gps")

    with col_c2:
        chart_session = st.text_input("Nome Cartella Output", value=f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        st.markdown("**Prefissi MMDD → timestamp mezzanotte UTC (ms)**")
        st.markdown("Modifica `MIDNIGHT_BY_PREFIX` in `genera_grafico_ostriche.py` per la tua campagna.")
        st.caption("Esempio: `'0114': 1768348800000` per il 14 gennaio 2026.")

    if st.button("Genera Report HTML", type="primary"):
        out_target = OUTPUTS_DIR / chart_session
        out_target.mkdir(exist_ok=True)
        output_html = str(out_target / "oyster_chart.html")

        cmd = ["python", "genera_grafico_ostriche.py", "--output", output_html]
        if use_master and master_path:
            cmd += ["--master_csv", master_path]
        elif not use_master:
            if det_dir_val:
                cmd += ["--detection_dir", det_dir_val]
            if gps_dir_val:
                cmd += ["--gps_dir", gps_dir_val]

        with st.spinner("Generazione report in corso..."):
            res = subprocess.run(cmd, capture_output=True, text=True)

        if res.returncode == 0:
            st.success(f"Report salvato in: {out_target.name}")
            st.code(res.stdout, language="text")
            html_file = out_target / "oyster_chart.html"
            if html_file.exists():
                with open(html_file, "rb") as fp:
                    st.download_button(
                        label="⬇ Scarica oyster_chart.html",
                        data=fp,
                        file_name="oyster_chart.html",
                        mime="text/html",
                        key="dl_chart_html",
                    )
        else:
            st.error("Errore durante la generazione del report.")
            st.code(res.stderr)

# --- AUTO-AGGIORNAMENTO UI ---
is_running = (st.session_state.proc_gps is not None) or (st.session_state.proc_yolo is not None)

st.sidebar.title("Sistema di Controllo")
auto_refresh = st.sidebar.checkbox("Aggiornamento Automatico UI (Live)", value=True)

if is_running:
    st.sidebar.warning("Processi in esecuzione in background.")
    if auto_refresh:
        time.sleep(1)
        st.rerun()
else:
    st.sidebar.success("Sistema in stato di attesa.")
