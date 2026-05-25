import sys
from datetime import datetime, timezone

def convert_filename(filename, year):
    # Rimuove estensione e percorso
    clean_name = filename.split('/')[-1].replace('.MP4', '').replace('.mp4', '')
    
    try:
        # Formato atteso: GLDSmmdd_HHMMSSmmm
        # Esempio: GLDS1106_085844128
        
        # Saltiamo "GLDS" (primi 4 caratteri)
        # Data part: caratteri 4-8 (1106)
        month = int(clean_name[4:6])
        day = int(clean_name[6:8])
        
        # Time part: dopo l'underscore
        # Cerca l'underscore
        parts = clean_name.split('_')
        if len(parts) < 2:
            print("Errore formato: Manca l'underscore _")
            return

        time_part = parts[1] # 085844128
        hour = int(time_part[0:2])
        minute = int(time_part[2:4])
        second = int(time_part[4:6])
        millisecond = int(time_part[6:9])

        # Creazione oggetto data (Assumiamo orario UTC/Locale come da telecamera)
        dt = datetime(year, month, day, hour, minute, second, millisecond * 1000)
        
        # Calcolo timestamp UNIX in millisecondi
        timestamp = int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
        
        print(f"\n--- RISULTATO ---")
        print(f"File: {filename}")
        print(f"Data rilevata: {day}/{month}/{year} alle {hour}:{minute}:{second}.{millisecond}")
        print(f"TIMESTAMP DA USARE: {timestamp}")
        print(f"-----------------")
        print(f"Comando suggerito:")
        print(f"python yolo_processor.py --source {filename} --output output_folder --timestamp {timestamp}")

    except Exception as e:
        print(f"Errore nella lettura del file: {e}")
        print("Assicurati che il formato sia GLDSmmdd_HHMMSSmmm")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Uso: python get_timestamp.py [NOME_FILE] [ANNO]")
        print("Esempio: python get_timestamp.py GLDS1106_085844128.MP4 2024")
    else:
        convert_filename(sys.argv[1], int(sys.argv[2]))
