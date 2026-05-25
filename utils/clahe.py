import cv2
import numpy as np
import sys
import os

# --- LA TUA FUNZIONE CLAHE (presa dal tuo file) ---
def apply_clahe(image):
    try:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    except:
        return image

# --- SCRIPT DI GENERAZIONE ---
if __name__ == "__main__":
    # Cambia 'tua_foto.jpg' con il nome di una foto vera del tuo dataset!
    input_filename = "images/T1_GLDS1106_085844128_MP4-0313.jpg" 
    
    if not os.path.exists(input_filename):
        print(f"Errore: Non trovo il file {input_filename}")
        sys.exit()

    # 1. Carica l'originale
    original = cv2.imread(input_filename)
    
    # 2. Applica il filtro
    processed = apply_clahe(original)

    # 3. Aggiungi delle etichette (Opzionale, fa scena)
    cv2.putText(original, "ORIGINALE", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(processed, "CLAHE", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # 4. Unisci le immagini
    # Usa np.hstack per affiancarle (sinistra-destra) -> Consigliato per Beamer
    # Usa np.vstack per impilarle (sopra-sotto)
    confronto = np.hstack((original, processed)) 
    
    # 5. Salva
    cv2.imwrite("confronto_clahe.jpg", confronto)
    print("Immagine salvata come 'confronto_clahe.jpg'")
