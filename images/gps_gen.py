import argparse
import pandas as pd
import numpy as np
import os

def generate_linear_path(start_pos, end_pos, start_time, end_time, output_file, freq=1.0):
    """
    Genera un percorso GPS lineare interpolato.
    start_pos: (lat, lon)
    end_pos: (lat, lon)
    start_time: timestamp ms
    end_time: timestamp ms
    freq: Hz (punti al secondo)
    """
    
    # Calcola durata e numero di punti necessari
    duration_ms = end_time - start_time
    if duration_ms <= 0:
        raise ValueError("Il tempo finale deve essere maggiore di quello iniziale.")
        
    duration_sec = duration_ms / 1000.0
    num_points = int(duration_sec * freq)
    
    if num_points < 2:
        num_points = 2 # Almeno inizio e fine
        
    print(f"Generazione percorso...")
    print(f"Durata: {duration_sec} secondi")
    print(f"Punti totali: {num_points}")
    
    # Interpolazione Lineare (crea valori equidistanti)
    lats = np.linspace(start_pos[0], end_pos[0], num_points)
    lons = np.linspace(start_pos[1], end_pos[1], num_points)
    times = np.linspace(start_time, end_time, num_points)
    
    # Creazione DataFrame
    df = pd.DataFrame({
        'timestamp': times.astype(int), # Importante: cast a intero per i ms
        'latitude': lats,
        'longitude': lons
    })
    
    # Salvataggio
    df.to_csv(output_file, index=False)
    print(f"File salvato in: {output_file}")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPS Track Generator")
    
    # Coordinate: accetta input tipo "45.123,12.456"
    parser.add_argument("--start_pos", required=True, help="Lat,Lon iniziale (es. 45.40,12.30)")
    parser.add_argument("--end_pos", required=True, help="Lat,Lon finale (es. 45.41,12.31)")
    
    # Tempi in millisecondi (o UNIX standard)
    parser.add_argument("--start_time", required=True, type=int, help="Timestamp inizio (ms)")
    parser.add_argument("--end_time", required=True, type=int, help="Timestamp fine (ms)")
    
    parser.add_argument("--output", default="generated_gps.csv", help="Nome file output")
    
    args = parser.parse_args()
    
    try:
        # Parsing stringhe coordinate "lat,lon"
        lat1, lon1 = map(float, args.start_pos.split(','))
        lat2, lon2 = map(float, args.end_pos.split(','))
        
        generate_linear_path(
            (lat1, lon1),
            (lat2, lon2),
            args.start_time,
            args.end_time,
            args.output
        )
        
    except ValueError as e:
        print(f"Errore formato: Assicurati di usare virgola tra lat e lon (es: 45.12,12.34). Dettagli: {e}")
