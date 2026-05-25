import time
import cv2
import numpy as np
from ultralytics import YOLO
import torch

# --- CONFIGURAZIONE ---
MODEL_PATH = 'models/best.pt'  # Assicurati che il percorso sia giusto!
IMG_SIZE = 640                 # Dimensione standard di YOLOv8/11
NUM_TESTS = 50                 # Su quante immagini facciamo la media

def benchmark():
    print(f"--- BENCHMARK PRESTAZIONI SU DELL INSPIRON 3480 ---")
    
    # 1. Verifica Hardware
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Dispositivo in uso: {device.upper()}")
    if device == 'cpu':
        print("(Nota: L'inferenza su CPU è molto più lenta della GPU)")

    # 2. Caricamento Modello
    try:
        print(f"Caricamento modello: {MODEL_PATH}...")
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"ERRORE: Non trovo il file del modello in '{MODEL_PATH}'")
        print("Modifica la variabile MODEL_PATH nel file python!")
        return

    # 3. Creazione Immagine Finta (Dummy Image)
    # Usiamo un'immagine nera vuota per non dipendere da file esterni
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    # 4. Riscaldamento (Warmup)
    # Le prime inferenze sono sempre lente perché caricano le librerie in memoria.
    print("Riscaldamento motore (Warmup)...")
    for _ in range(5):
        model.predict(img, verbose=False, device=device)

    # 5. Test di Velocità
    print(f"Esecuzione di {NUM_TESTS} test di inferenza...")
    
    start_time = time.time()
    
    for i in range(NUM_TESTS):
        # Eseguiamo la predict
        results = model.predict(img, verbose=False, device=device)
        
        # Opzionale: stampa avanzamento ogni 10
        if (i+1) % 10 == 0:
            print(f" - Completati {i+1}/{NUM_TESTS}...")

    end_time = time.time()

    # 6. Calcoli Finali
    total_time = end_time - start_time
    avg_time_per_image = total_time / NUM_TESTS
    fps = 1 / avg_time_per_image

    print("\n" + "="*40)
    print(f" RISULTATI BENCHMARK")
    print("="*40)
    print(f" Tempo Totale:      {total_time:.2f} s")
    print(f" Tempo per Immagine: {avg_time_per_image*1000:.2f} ms")
    print(f" VELOCITÀ MEDIA:     {fps:.2f} FPS")
    print("="*40)

    # Consiglio per la tesi
    if fps < 5:
        print("\nCONSIGLIO PER LA TESI:")
        print("Il valore è basso (< 5 FPS). Nella presentazione specifica che")
        print("questo è un 'prototipo' e che in produzione si userebbe")
        print("hardware dedicato (come NVIDIA Jetson o PC con GPU).")

if __name__ == "__main__":
    benchmark()
