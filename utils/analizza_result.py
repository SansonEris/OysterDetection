"""
analizza_result.py — YOLO Training Results Analyzer

Reads a YOLO training results CSV (results.csv produced by ultralytics),
prints the best epoch metrics in LaTeX-ready format, and saves two PNG
charts: training/validation loss and accuracy metrics over epochs.

Usage:
    python analizza_result.py --input results.csv --output outputs/training
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def analyze_training(csv_file: str, output_dir: str) -> None:
    """
    Parse a YOLO results CSV and generate loss and metrics plots.

    Finds the epoch with the highest mAP50-95 and prints its metrics in
    LaTeX table format. Saves two PNG files to output_dir:
        graph_loss.png    — train/val box loss over epochs
        graph_metrics.png — mAP@50 and recall over epochs

    Args:
        csv_file:   Path to the YOLO results.csv file.
        output_dir: Directory where PNG files are saved (created if needed).
    """
    if not os.path.exists(csv_file):
        print(f"ERRORE: Non trovo il file {csv_file}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Leggi il CSV (rimuove spazi vuoti dai nomi delle colonne)
    df = pd.read_csv(csv_file)
    df.columns = [c.strip() for c in df.columns]

    # --- CALCOLO STATISTICHE (BEST EPOCH) ---
    best_idx = df['metrics/mAP50-95(B)'].idxmax()
    best_epoch = df.iloc[best_idx]

    epoch_num = int(best_epoch['epoch'])
    precision = best_epoch['metrics/precision(B)']
    recall    = best_epoch['metrics/recall(B)']
    map50     = best_epoch['metrics/mAP50(B)']
    map5095   = best_epoch['metrics/mAP50-95(B)']

    print("\n" + "="*40)
    print(f" MIGLIORE EPOCA TROVATA: {epoch_num} ")
    print("="*40)
    print("Copia questi valori nella tua tabella LaTeX:\n")
    print(f" mAP@50      & {map50:.3f} \\\\")
    print(f" mAP@50-95   & {map5095:.3f} \\\\")
    print(f" Precision   & {precision:.3f} \\\\")
    print(f" Recall      & {recall:.3f} \\\\")
    print("="*40 + "\n")

    # --- GRAFICO 1: LOSS ---
    plt.figure(figsize=(8, 6))
    plt.plot(df['epoch'], df['train/box_loss'], label='Train Box Loss', linestyle='--', color='blue')
    plt.plot(df['epoch'], df['val/box_loss'],   label='Val Box Loss',   color='red')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    loss_path = os.path.join(output_dir, 'graph_loss.png')
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"-> Salvato: '{loss_path}'")

    # --- GRAFICO 2: METRICS ---
    plt.figure(figsize=(8, 6))
    plt.plot(df['epoch'], df['metrics/mAP50(B)'],   label='mAP@50',  color='green')
    plt.plot(df['epoch'], df['metrics/recall(B)'],  label='Recall',  color='orange')
    plt.title('Accuracy Metrics (mAP & Recall)')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    metrics_path = os.path.join(output_dir, 'graph_metrics.png')
    plt.savefig(metrics_path, dpi=300)
    plt.close()
    print(f"-> Salvato: '{metrics_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze YOLO training results.csv and generate loss/metrics plots."
    )
    parser.add_argument("--input",  default="results.csv",
                        help="Path to the YOLO results CSV (default: results.csv).")
    parser.add_argument("--output", default="outputs/training_analysis",
                        help="Output folder for PNG charts (default: outputs/training_analysis).")
    args = parser.parse_args()

    analyze_training(args.input, args.output)
