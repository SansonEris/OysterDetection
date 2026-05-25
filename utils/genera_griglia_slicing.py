import cv2
import numpy as np
import os

# --- CONFIGURAZIONE ---
INPUT_IMAGE = "images/GLDS0114_093526588_mp4-0167.jpg"  # Metti qui il nome del tuo file!
OUTPUT_FILENAME = "slicing_grid.jpg"

# Parametri SAHI (Simulati per la visualizzazione)
SLICE_H, SLICE_W = 640, 640  # Dimensione del taglio
OVERLAP_RATIO = 0.2          # 20% di sovrapposizione

def generate_grid_viz():
    # 1. Caricamento o Creazione Immagine
    if os.path.exists(INPUT_IMAGE):
        print(f"Carico immagine: {INPUT_IMAGE}")
        image = cv2.imread(INPUT_IMAGE)
    else:
        print("Nessuna immagine trovata. Genero un fondale sintetico...")
        # Crea un'immagine 4K finta (blu scuro)
        image = np.zeros((2160, 3840, 3), dtype=np.uint8)
        # Sfumatura blu/verde per simulare l'acqua
        for y in range(image.shape[0]):
            image[y, :, 0] = 100 + (y // 30)  # Canale Blu
            image[y, :, 1] = 50 + (y // 50)   # Canale Verde
    
    img_h, img_w, _ = image.shape
    
    # Crea una copia per disegnare la sovrapposizione (Overlay trasparente)
    overlay = image.copy()
    
    # Calcolo step (passo) in base all'overlap
    step_h = int(SLICE_H * (1 - OVERLAP_RATIO))
    step_w = int(SLICE_W * (1 - OVERLAP_RATIO))
    
    tile_count = 0
    
    # 2. Disegno della Griglia
    # Usiamo colori alternati per far capire che sono tiles diversi
    colors = [(0, 255, 255), (0, 165, 255)] # Giallo e Arancio (BGR)
    
    for y in range(0, img_h, step_h):
        for x in range(0, img_w, step_w):
            # Calcola coordinate del box
            x1, y1 = x, y
            x2, y2 = x + SLICE_W, y + SLICE_H
            
            # Correzione bordi (Shift-back se usciamo dall'immagine)
            if x2 > img_w:
                x2 = img_w
                x1 = img_w - SLICE_W
            if y2 > img_h:
                y2 = img_h
                y1 = img_h - SLICE_H
            
            # Scegli colore alternato
            color = colors[tile_count % 2]
            
            # Disegna il rettangolo pieno (trasparente)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            # Disegna il bordo solido
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 4)
            
            # Aggiungi un piccolo testo (opzionale, fa scena)
            if tile_count < 5 or tile_count > 15: # Non scriviamo su tutti per non sporcare
                label = f"Tile {tile_count}"
                cv2.putText(image, label, (x1+20, y1+50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

            tile_count += 1

    # 3. Fondere Immagine e Overlay
    # alpha=0.7 (immagine originale), beta=0.3 (rettangoli colorati)
    final_image = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)
    
    # 4. Salvataggio
    cv2.imwrite(OUTPUT_FILENAME, final_image)
    print(f"FATTO! Immagine salvata come: {OUTPUT_FILENAME}")
    print(f"Totale Tiles generati: {tile_count}")

if __name__ == "__main__":
    generate_grid_viz()
