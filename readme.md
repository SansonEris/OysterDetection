OYSTER DETECTION SYSTEM - GUIDA RAPIDA

Sistema modulare per il rilevamento di ostriche da video/immagini e georeferenziazione tramite log MAVLink.

1. RILEVAMENTO (yolo_processor.py)
Analizza video o immagini usando modelli YOLO (locali o Roboflow).

Sintassi Base:
python yolo_processor.py --source [PATH_FILE] --output [NOME_CARTELLA]

Opzioni Principali:
--source     : Percorso del video (.mp4) o immagine (.jpg).
--output     : Nome della cartella dove salvare i risultati (creata in outputs/).
--model      : Percorso del modello locale (default: models/best.pt).
--rf_model   : ID modello Roboflow (es. oyster-project/2). Richiede --api_key.
--timestamp  : Tempo di inizio in millisecondi (UNIX timestamp). Fondamentale per la sincronizzazione GPS successiva. Se non impostato usa 0.

Esempi:
- Video con modello locale:
  python yolo_processor.py --source videos/missione_1.mp4 --output analisi_1 --timestamp 1708500000000

- Immagine con modello Roboflow:
  python yolo_processor.py --source immagini/foto.jpg --output analisi_foto --rf_model oyster-v2/3 --api_key TUA_CHIAVE


2. REGISTRAZIONE GPS (gps_mavlink.py)
Cattura la posizione in tempo reale da un dispositivo MAVLink (ROV, Drone, Pixhawk) e salva un CSV.

Sintassi Base:
python gps_mavlink.py --connection [STRINGA_CONNESSIONE] --output [NOME_FILE.csv]

Opzioni Principali:
--connection : Stringa di connessione MAVLink.
               Esempi:
               udp:127.0.0.1:14550 (Simulazioni o proxy locali)
               /dev/ttyACM0        (USB diretto su Linux)
               com4                (USB su Windows)
--output     : Percorso del file CSV da generare.

Esempio:
python gps_mavlink.py --connection udp:127.0.0.1:14550 --output gps_missione.csv

Output Generato (Colonne):
timestamp, latitude, longitude, relative_alt, heading


3. SINCRONIZZAZIONE DATI (gps_utils.py)
Unisce i dati del rilevamento video con il log GPS basandosi sul timestamp. Genera mappe (KML, GeoJSON) e grafici.

Sintassi Base:
python gps_utils.py --detections [CSV_DETECTION] --gps [CSV_GPS] --output [CARTELLA_OUT]

Opzioni Principali:
--detections : Il file CSV generato da yolo_processor.py (es. outputs/analisi_1/video_data.csv).
--gps        : Il file CSV generato da gps_mavlink.py.
--output     : Cartella dove salvare i file uniti e i grafici.

Esempio:
python gps_utils.py --detections outputs/analisi_1/video_data.csv --gps gps_missione.csv --output outputs/analisi_1

File Generati in Output:
- _geotagged.csv : File unico con conteggio Ostriche e Coordinate per ogni frame.
- _map.kml       : Mappa 3D per Google Earth.
- _map.geojson   : Mappa per software GIS (QGIS, ArcGIS).
- _plot_map.png  : Grafico immagine della distribuzione spaziale.
- _plot_time.png : Grafico dell'andamento del conteggio nel tempo.
