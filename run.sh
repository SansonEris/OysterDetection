#!/bin/bash
# run.sh — Nautilus Oyster Detection
# Avvia il sistema in modalita Web App o CLI.

set -e

CONTAINER_NAME="oyster-app"

# --- Rilevamento GPU -------------------------------------------------------
if command -v nvidia-smi &> /dev/null; then
    DOCKERFILE="Dockerfile.gpu"
    IMAGE_NAME="oyster-detector-gpu"
    GPU_FLAGS="--gpus all"
    echo "[INFO] GPU NVIDIA rilevata — modalita GPU attiva."
else
    DOCKERFILE="Dockerfile.cpu"
    IMAGE_NAME="oyster-detector-cpu"
    GPU_FLAGS=""
    echo "[INFO] Nessuna GPU rilevata — modalita CPU attiva."
fi

# --- Creazione cartelle necessarie -----------------------------------------
mkdir -p models videos outputs gps workspace

# --- Build immagine (solo se non esiste o se viene passato --build) ---------
if [[ "$(docker images -q $IMAGE_NAME 2>/dev/null)" == "" || "$1" == "--build" ]]; then
    echo "[INFO] Build immagine Docker ($DOCKERFILE)..."
    docker build -f "$DOCKERFILE" -t "$IMAGE_NAME" .
    echo "[INFO] Build completata: $IMAGE_NAME"
fi

# --- Rimozione container precedente ----------------------------------------
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

# --- Menu di selezione modalita --------------------------------------------
echo ""
echo "========================================================"
echo "  NAUTILUS — Oyster Detection System"
echo "========================================================"
echo ""
echo "  [1]  Web App   (browser — http://localhost:8501)"
echo "  [2]  CLI       (shell interattiva)"
echo ""
read -rp "  Seleziona modalita [1/2]: " CHOICE
echo ""

case "$CHOICE" in

    1)
        echo "[INFO] Avvio Web App..."
        docker run -d \
            --name "$CONTAINER_NAME" \
            --restart unless-stopped \
            $GPU_FLAGS \
            -p 8501:8501 \
            -v "$(pwd)":/app \
            --ipc=host \
            "$IMAGE_NAME" \
            streamlit run app.py

        echo ""
        echo "========================================================"
        echo "  Web App in esecuzione."
        echo "  Apri il browser su: http://localhost:8501"
        echo ""
        echo "  Log in tempo reale:  docker logs -f $CONTAINER_NAME"
        echo "  Ferma il container:  docker stop $CONTAINER_NAME"
        echo "========================================================"
        ;;

    2)
        echo "[INFO] Avvio shell CLI..."
        echo ""
        echo "========================================================"
        echo "  Comandi principali:"
        echo ""
        echo "  Rilevamento video:"
        echo "    python yolo_processor.py --source videos/file.mp4 --output nome_sessione"
        echo ""
        echo "  Rilevamento con timestamp GPS:"
        echo "    python yolo_processor.py --source videos/file.mp4 --output nome_sessione --timestamp 1708500000000"
        echo ""
        echo "  Registrazione GPS:"
        echo "    python gps_mavlink.py"
        echo ""
        echo "  Sincronizzazione GPS e generazione mappe:"
        echo "    python gps_utils.py --detections outputs/nome/nome_data.csv --gps gps/log.csv --output outputs/nome"
        echo ""
        echo "  Per la Web App: esci e avvia ./run.sh, poi scegli [1]."
        echo "========================================================"
        echo ""
        docker run -it \
            --name "$CONTAINER_NAME" \
            --restart unless-stopped \
            $GPU_FLAGS \
            -p 8501:8501 \
            -v "$(pwd)":/app \
            --ipc=host \
            "$IMAGE_NAME" /bin/bash
        ;;

    *)
        echo "[ERRORE] Scelta non valida. Rilancia ./run.sh e seleziona 1 o 2."
        exit 1
        ;;
esac
